use anyhow::Result;
use crate::cli::WorkerType;
use crate::config::Config;
use lmdistill_storage::{SledBackend, MetadataStore, ObservationStore};
use lmdistill_worker::{ClusteringWorker, JudgeWorker};
use lmdistill_core::TenantId;
use std::sync::Arc;

/// Run in worker mode - background processing only
pub async fn run_worker_mode(worker_type: WorkerType, proxy_addr: &str, config: Config) -> Result<()> {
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
    let embeddings = Arc::new(lmdistill_router::EmbeddingService::new(10000)?);

    match worker_type {
        WorkerType::Cluster => {
            tracing::info!("Initializing clustering worker...");
            let worker = ClusteringWorker::new(
                Arc::clone(&metadata_store),
                Arc::clone(&observation_store),
                Arc::clone(&embeddings),
            );

            // Run clustering periodically
            let mut interval = tokio::time::interval(tokio::time::Duration::from_secs(300)); // 5 minutes

            loop {
                interval.tick().await;

                tracing::info!("Running scheduled clustering analysis...");

                // Get all tenants
                match metadata_store.list_tenants() {
                    Ok(tenants) => {
                        for tenant in tenants {
                            if let Err(e) = worker.process_job(tenant.id.clone()).await {
                                tracing::error!("Clustering failed for {}: {}", tenant.id.0, e);
                            }
                        }
                    }
                    Err(e) => {
                        tracing::error!("Failed to list tenants: {}", e);
                    }
                }
            }
        }

        WorkerType::Judge => {
            tracing::info!("Initializing judge worker...");
            let worker = JudgeWorker::new("gpt-4o-mini".to_string());

            // TODO: Subscribe to judge jobs via NNG
            tracing::info!("Judge worker ready, waiting for evaluation jobs...");

            // Keep worker alive
            tokio::signal::ctrl_c().await?;
        }
        WorkerType::Finetune => {
            tracing::info!("Starting fine-tuning orchestrator...");
            // TODO: Implement fine-tuning worker
            // - Connect to NNG message bus
            // - Generate training datasets
            // - Submit fine-tuning jobs to providers
            // - Monitor job status
        }
        WorkerType::Snapshot => {
            tracing::info!("Starting snapshot exporter...");
            // TODO: Implement snapshot worker
            // - Export rkyv segments to object storage
            // - Generate Parquet files
            // - Cleanup old segments
        }
        WorkerType::All => {
            tracing::info!("Starting all worker types...");
            // TODO: Run all workers in parallel
        }
    }

    // Keep worker running
    tracing::info!("Worker initialized and running");
    tokio::signal::ctrl_c().await?;
    tracing::info!("Worker shutting down...");

    Ok(())
}
