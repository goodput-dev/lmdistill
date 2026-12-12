use crate::cli::WorkerType;
use crate::config::Config;
use anyhow::Result;
use lmdistill_core::TenantId;
use lmdistill_router::SemanticRouter;
use lmdistill_storage::{MetadataStore, ObservationStore, SledBackend};
use lmdistill_worker::{ClusteringWorker, FineTuningWorker, JudgeJob, JudgeWorker};
use std::env;
use std::sync::Arc;
use std::time::Duration;

/// Run in worker mode - background processing only.
///
/// The worker opens the sled database itself, and sled allows one process per database,
/// so a standalone worker must not share `storage.metadata_path` with a running proxy.
/// Use `all-in-one` to run workers next to a live proxy.
pub async fn run_worker_mode(
    worker_type: WorkerType,
    proxy_addr: &str,
    config: Config,
    cluster_interval: Duration,
) -> Result<()> {
    tracing::info!("Starting LMDistill in WORKER mode...");
    tracing::info!("Worker type: {:?}", worker_type);
    tracing::info!("Proxy address: {}", proxy_addr);
    tracing::info!("Storage path: {}", config.storage.metadata_path);

    // Initialize storage
    let backend = Arc::new(SledBackend::new(&config.storage.metadata_path)?);
    let metadata_store = Arc::new(MetadataStore::new(
        Arc::clone(&backend) as Arc<dyn lmdistill_storage::backend::StorageBackend>
    ));
    let observation_store = Arc::new(ObservationStore::new(
        Arc::clone(&backend) as Arc<dyn lmdistill_storage::backend::StorageBackend>
    ));

    // Initialize embedding service for clustering
    let embeddings = Arc::new(lmdistill_router::EmbeddingService::new(
        config.routing.embedding_cache_size,
    )?);

    run_workers(
        worker_type,
        metadata_store,
        observation_store,
        embeddings,
        None,
        cluster_interval,
    )
    .await
}

/// Run one worker type (or all of them) on already-open stores.
pub async fn run_workers(
    worker_type: WorkerType,
    metadata_store: Arc<MetadataStore>,
    observation_store: Arc<ObservationStore>,
    embeddings: Arc<lmdistill_router::EmbeddingService>,
    router: Option<Arc<SemanticRouter>>,
    cluster_interval: Duration,
) -> Result<()> {
    match worker_type {
        WorkerType::Cluster => {
            run_clustering_worker(
                metadata_store,
                observation_store,
                embeddings,
                router,
                cluster_interval,
            )
            .await?;
        }

        WorkerType::Judge => {
            run_judge_worker(metadata_store, observation_store).await?;
        }

        WorkerType::Finetune => {
            run_finetuning_worker(metadata_store, observation_store).await?;
        }

        WorkerType::Snapshot => {
            run_snapshot_worker(observation_store).await?;
        }

        WorkerType::All => {
            run_all_workers(
                metadata_store,
                observation_store,
                embeddings,
                router,
                cluster_interval,
            )
            .await?;
        }
    }

    Ok(())
}

/// Run the clustering worker
async fn run_clustering_worker(
    metadata_store: Arc<MetadataStore>,
    observation_store: Arc<ObservationStore>,
    embeddings: Arc<lmdistill_router::EmbeddingService>,
    router: Option<Arc<SemanticRouter>>,
    cluster_interval: Duration,
) -> Result<()> {
    tracing::info!(
        "Initializing clustering worker (every {}s)...",
        cluster_interval.as_secs()
    );
    let worker = ClusteringWorker::new(
        Arc::clone(&metadata_store),
        Arc::clone(&observation_store),
        Arc::clone(&embeddings),
    );

    // Run clustering periodically; the first run starts immediately
    let mut interval = tokio::time::interval(cluster_interval);

    loop {
        tokio::select! {
            _ = interval.tick() => {
                tracing::info!("Running scheduled clustering analysis...");

                // Get all tenants
                match metadata_store.list_tenants() {
                    Ok(tenants) => {
                        for tenant in tenants {
                            if let Err(e) = worker.process_job(tenant.id.clone()).await {
                                tracing::error!("Clustering failed for {}: {}", tenant.id.0, e);
                                continue;
                            }
                            // In-process with a proxy: refresh its routing index too
                            if let Some(router) = &router {
                                match metadata_store.list_clusters(&tenant.id) {
                                    Ok(clusters) => {
                                        if let Err(e) = router.update_cluster_index(&tenant.id, clusters) {
                                            tracing::error!("Failed to update cluster index: {}", e);
                                        }
                                    }
                                    Err(e) => tracing::error!("Failed to list clusters: {}", e),
                                }
                            }
                        }
                    }
                    Err(e) => {
                        tracing::error!("Failed to list tenants: {}", e);
                    }
                }
            }
            _ = tokio::signal::ctrl_c() => {
                tracing::info!("Clustering worker shutting down...");
                break;
            }
        }
    }

    Ok(())
}

/// Run the judge worker
async fn run_judge_worker(
    metadata_store: Arc<MetadataStore>,
    observation_store: Arc<ObservationStore>,
) -> Result<()> {
    tracing::info!("Initializing judge worker...");
    let worker = JudgeWorker::new("gpt-4o-mini".to_string());

    // Run judge periodically (or subscribe to message bus in production)
    let mut interval = tokio::time::interval(tokio::time::Duration::from_secs(60)); // 1 minute

    loop {
        tokio::select! {
            _ = interval.tick() => {
                tracing::debug!("Checking for observations to judge...");

                // Get all tenants
                match metadata_store.list_tenants() {
                    Ok(tenants) => {
                        for tenant in tenants {
                            // Get recent observations that might need judging
                            match observation_store.get_recent(&tenant.id, 100) {
                                Ok(observations) => {
                                    // Create judge jobs from observations
                                    // (In production, you'd filter for paired A/B test responses)
                                    let jobs: Vec<JudgeJob> = observations.iter()
                                        .filter_map(|obs| {
                                            let prompt: String = obs.request.messages.iter()
                                                .filter(|m| m.role == "user")
                                                .map(|m| m.content_text())
                                                .collect::<Vec<_>>()
                                                .join("\n");

                                            let response = obs.response.choices.first()
                                                .map(|c| c.message.content_text())
                                                .unwrap_or_default();

                                            // Skip if empty
                                            if prompt.is_empty() || response.is_empty() {
                                                return None;
                                            }

                                            Some(JudgeJob {
                                                request_id: obs.metadata.request_id.clone(),
                                                teacher_output: response.clone(),
                                                student_output: response,
                                                prompt,
                                            })
                                        })
                                        .take(10)
                                        .collect();

                                    if !jobs.is_empty() {
                                        match worker.process_batch(jobs).await {
                                            Ok(verdicts) => {
                                                tracing::info!(
                                                    "Completed {} judge evaluations for tenant {}",
                                                    verdicts.len(),
                                                    tenant.id.0
                                                );
                                            }
                                            Err(e) => {
                                                tracing::error!("Judge evaluation failed: {}", e);
                                            }
                                        }
                                    }
                                }
                                Err(e) => {
                                    tracing::error!("Failed to get observations: {}", e);
                                }
                            }
                        }
                    }
                    Err(e) => {
                        tracing::error!("Failed to list tenants: {}", e);
                    }
                }
            }
            _ = tokio::signal::ctrl_c() => {
                tracing::info!("Judge worker shutting down...");
                break;
            }
        }
    }

    Ok(())
}

/// Run the fine-tuning worker
async fn run_finetuning_worker(
    metadata_store: Arc<MetadataStore>,
    observation_store: Arc<ObservationStore>,
) -> Result<()> {
    tracing::info!("Starting fine-tuning orchestrator...");

    // Check for OpenAI API key
    let api_key = env::var("OPENAI_API_KEY")
        .map_err(|_| anyhow::anyhow!("OPENAI_API_KEY environment variable not set"))?;

    let worker = FineTuningWorker::new(
        Arc::clone(&metadata_store),
        Arc::clone(&observation_store),
        api_key,
    );

    // Check for pending fine-tuning jobs periodically
    let mut interval = tokio::time::interval(tokio::time::Duration::from_secs(300)); // 5 minutes

    loop {
        tokio::select! {
            _ = interval.tick() => {
                tracing::info!("Checking for fine-tuning opportunities...");

                // Get all tenants
                match metadata_store.list_tenants() {
                    Ok(tenants) => {
                        for tenant in tenants {
                            // Get clusters that might need fine-tuning
                            match metadata_store.list_clusters(&tenant.id) {
                                Ok(clusters) => {
                                    for cluster in clusters {
                                        // Check if cluster meets fine-tuning threshold
                                        if cluster.size >= 100 && cluster.priority_score >= 0.7 {
                                            tracing::info!(
                                                "Cluster {} (size={}, priority={:.2}) is a candidate for fine-tuning",
                                                cluster.id, cluster.size, cluster.priority_score
                                            );

                                            // Check if we already have a fine-tuning job for this cluster
                                            match worker.list_jobs(&tenant.id) {
                                                Ok(jobs) => {
                                                    let has_active_job = jobs.iter()
                                                        .any(|j| j.cluster_id == cluster.id);

                                                    if !has_active_job {
                                                        // Create fine-tuning job
                                                        match worker.process_job(tenant.id.clone(), cluster.id.clone()).await {
                                                            Ok(job) => {
                                                                tracing::info!(
                                                                    "Created fine-tuning job {} for cluster {}",
                                                                    job.id, cluster.id
                                                                );
                                                            }
                                                            Err(e) => {
                                                                tracing::error!("Failed to create fine-tuning job: {}", e);
                                                            }
                                                        }
                                                    }
                                                }
                                                Err(e) => {
                                                    tracing::error!("Failed to list jobs: {}", e);
                                                }
                                            }
                                        }
                                    }
                                }
                                Err(e) => {
                                    tracing::error!("Failed to list clusters: {}", e);
                                }
                            }
                        }
                    }
                    Err(e) => {
                        tracing::error!("Failed to list tenants: {}", e);
                    }
                }
            }
            _ = tokio::signal::ctrl_c() => {
                tracing::info!("Fine-tuning worker shutting down...");
                break;
            }
        }
    }

    Ok(())
}

/// Run the snapshot worker
async fn run_snapshot_worker(observation_store: Arc<ObservationStore>) -> Result<()> {
    tracing::info!("Starting snapshot exporter...");

    // Run snapshot export periodically
    let mut interval = tokio::time::interval(tokio::time::Duration::from_secs(3600)); // 1 hour

    loop {
        tokio::select! {
            _ = interval.tick() => {
                tracing::info!("Running snapshot export...");

                // In a full implementation, this would:
                // 1. Export observations to rkyv segments
                // 2. Generate Parquet files for analytics
                // 3. Upload to object storage (S3, GCS, etc.)
                // 4. Cleanup old segments

                // For now, we log current observation counts per tenant
                // This would typically iterate over all tenants
                let default_tenant = TenantId::new("default");
                match observation_store.get_stats(&default_tenant) {
                    Ok(stats) => {
                        tracing::info!(
                            "Observation store stats for default tenant: {} total observations, {} bytes",
                            stats.count,
                            stats.total_size_bytes
                        );
                    }
                    Err(e) => {
                        tracing::debug!("No stats available for default tenant: {}", e);
                    }
                }
            }
            _ = tokio::signal::ctrl_c() => {
                tracing::info!("Snapshot worker shutting down...");
                break;
            }
        }
    }

    Ok(())
}

/// Run all worker types in parallel
async fn run_all_workers(
    metadata_store: Arc<MetadataStore>,
    observation_store: Arc<ObservationStore>,
    embeddings: Arc<lmdistill_router::EmbeddingService>,
    router: Option<Arc<SemanticRouter>>,
    cluster_interval: Duration,
) -> Result<()> {
    tracing::info!("Starting all worker types in parallel...");

    // Spawn each worker as a separate task
    let clustering_handle = {
        let metadata_store = Arc::clone(&metadata_store);
        let observation_store = Arc::clone(&observation_store);
        let embeddings = Arc::clone(&embeddings);
        tokio::spawn(async move {
            if let Err(e) = run_clustering_worker(
                metadata_store,
                observation_store,
                embeddings,
                router,
                cluster_interval,
            )
            .await
            {
                tracing::error!("Clustering worker failed: {}", e);
            }
        })
    };

    let judge_handle = {
        let metadata_store = Arc::clone(&metadata_store);
        let observation_store = Arc::clone(&observation_store);
        tokio::spawn(async move {
            if let Err(e) = run_judge_worker(metadata_store, observation_store).await {
                tracing::error!("Judge worker failed: {}", e);
            }
        })
    };

    let finetuning_handle = {
        let metadata_store = Arc::clone(&metadata_store);
        let observation_store = Arc::clone(&observation_store);
        tokio::spawn(async move {
            if let Err(e) = run_finetuning_worker(metadata_store, observation_store).await {
                tracing::error!("Fine-tuning worker failed: {}", e);
            }
        })
    };

    let snapshot_handle = {
        let observation_store = Arc::clone(&observation_store);
        tokio::spawn(async move {
            if let Err(e) = run_snapshot_worker(observation_store).await {
                tracing::error!("Snapshot worker failed: {}", e);
            }
        })
    };

    // Keep running until every worker has stopped: one worker failing (for example the
    // fine-tuning worker without OPENAI_API_KEY) must not take the others down.
    let _ = tokio::join!(
        clustering_handle,
        judge_handle,
        finetuning_handle,
        snapshot_handle
    );
    tracing::info!("All workers exited");

    Ok(())
}
