use crate::{ClusteringWorker, FineTuningWorker, JudgeWorker, MessageBus, WorkerJobMessage};
use anyhow::Result;
use lmdistill_core::TenantId;
use lmdistill_router::EmbeddingService;
use lmdistill_storage::{MetadataStore, ObservationStore};
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

/// Message types for worker communication
#[derive(Debug, Clone)]
pub enum WorkerMessage {
    /// Shutdown signal
    Shutdown,
    /// Run clustering for a tenant
    RunClustering(TenantId),
    /// Run judge evaluation
    RunJudge(TenantId),
    /// Run fine-tuning for a cluster
    RunFineTuning {
        tenant_id: TenantId,
        cluster_id: String,
    },
    /// Health check ping
    Ping,
}

/// Worker orchestrator for coordinating background tasks
/// Runs workers as tokio tasks and coordinates their execution
/// Supports both local (tokio channels) and distributed (NNG) communication
pub struct WorkerOrchestrator {
    metadata_store: Arc<MetadataStore>,
    observation_store: Arc<ObservationStore>,
    embedding_service: Arc<EmbeddingService>,
    clustering_tx: Option<mpsc::Sender<WorkerMessage>>,
    judge_tx: Option<mpsc::Sender<WorkerMessage>>,
    finetuning_tx: Option<mpsc::Sender<WorkerMessage>>,
    worker_handles: Vec<JoinHandle<()>>,
    message_bus: Option<Arc<MessageBus>>,
    use_distributed: bool,
    openai_api_key: Option<String>,
}

impl WorkerOrchestrator {
    /// Create a new orchestrator (local mode with tokio channels)
    pub fn new(
        metadata_store: Arc<MetadataStore>,
        observation_store: Arc<ObservationStore>,
        embedding_service: Arc<EmbeddingService>,
    ) -> Self {
        Self {
            metadata_store,
            observation_store,
            embedding_service,
            clustering_tx: None,
            judge_tx: None,
            finetuning_tx: None,
            worker_handles: Vec::new(),
            message_bus: None,
            use_distributed: false,
            openai_api_key: None,
        }
    }

    /// Set OpenAI API key for fine-tuning
    pub fn with_openai_key(mut self, api_key: String) -> Self {
        self.openai_api_key = Some(api_key);
        self
    }

    /// Create a new orchestrator with NNG message bus (distributed mode)
    pub fn new_distributed(
        metadata_store: Arc<MetadataStore>,
        observation_store: Arc<ObservationStore>,
        embedding_service: Arc<EmbeddingService>,
        message_bus: Arc<MessageBus>,
    ) -> Self {
        Self {
            metadata_store,
            observation_store,
            embedding_service,
            clustering_tx: None,
            judge_tx: None,
            finetuning_tx: None,
            worker_handles: Vec::new(),
            message_bus: Some(message_bus),
            use_distributed: true,
            openai_api_key: None,
        }
    }

    /// Start the clustering worker
    pub async fn start_clustering_worker(&mut self) -> Result<()> {
        tracing::info!("Starting clustering worker...");

        let (tx, mut rx) = mpsc::channel::<WorkerMessage>(100);
        self.clustering_tx = Some(tx);

        let metadata_store = Arc::clone(&self.metadata_store);
        let observation_store = Arc::clone(&self.observation_store);
        let embedding_service = Arc::clone(&self.embedding_service);

        let handle = tokio::spawn(async move {
            let worker =
                ClusteringWorker::new(metadata_store.clone(), observation_store, embedding_service);
            let mut interval = tokio::time::interval(tokio::time::Duration::from_secs(300)); // 5 minutes

            loop {
                tokio::select! {
                    _ = interval.tick() => {
                        // Periodic clustering
                        tracing::info!("Running scheduled clustering analysis...");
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
                    Some(msg) = rx.recv() => {
                        match msg {
                            WorkerMessage::Shutdown => {
                                tracing::info!("Clustering worker shutting down...");
                                break;
                            }
                            WorkerMessage::RunClustering(tenant_id) => {
                                tracing::info!("Running on-demand clustering for tenant: {}", tenant_id.0);
                                if let Err(e) = worker.process_job(tenant_id).await {
                                    tracing::error!("On-demand clustering failed: {}", e);
                                }
                            }
                            WorkerMessage::Ping => {
                                tracing::debug!("Clustering worker health check: OK");
                            }
                            _ => {}
                        }
                    }
                }
            }

            tracing::info!("Clustering worker stopped");
        });

        self.worker_handles.push(handle);
        tracing::info!("Clustering worker started");
        Ok(())
    }

    /// Start the judge worker
    pub async fn start_judge_worker(&mut self) -> Result<()> {
        tracing::info!("Starting judge worker...");

        let (tx, mut rx) = mpsc::channel::<WorkerMessage>(100);
        self.judge_tx = Some(tx);

        let observation_store = Arc::clone(&self.observation_store);

        let handle = tokio::spawn(async move {
            let worker = JudgeWorker::new("gpt-4o-mini".to_string());

            loop {
                tokio::select! {
                    Some(msg) = rx.recv() => {
                        match msg {
                            WorkerMessage::Shutdown => {
                                tracing::info!("Judge worker shutting down...");
                                break;
                            }
                            WorkerMessage::RunJudge(tenant_id) => {
                                tracing::info!("Running judge evaluation for tenant: {}", tenant_id.0);

                                // Get recent observations that need judging
                                match observation_store.get_recent(&tenant_id, 100) {
                                    Ok(observations) => {
                                        // Create judge jobs from observations
                                        let jobs: Vec<crate::JudgeJob> = observations.iter()
                                            .filter_map(|obs| {
                                                // Only judge if we have both teacher and student outputs
                                                // (In A/B testing, metadata would indicate the model type)
                                                let prompt: String = obs.request.messages.iter()
                                                    .filter(|m| m.role == "user")
                                                    .map(|m| m.content_text())
                                                    .collect::<Vec<_>>()
                                                    .join("\n");

                                                let response = obs.response.choices.first()
                                                    .map(|c| c.message.content_text())
                                                    .unwrap_or_default();

                                                // For now, use same response as both teacher and student
                                                // In production, you'd have paired A/B test responses
                                                Some(crate::JudgeJob {
                                                    request_id: obs.metadata.request_id.clone(),
                                                    teacher_output: response.clone(),
                                                    student_output: response,
                                                    prompt,
                                                })
                                            })
                                            .take(10) // Limit to 10 jobs per batch
                                            .collect();

                                        if !jobs.is_empty() {
                                            match worker.process_batch(jobs).await {
                                                Ok(verdicts) => {
                                                    tracing::info!(
                                                        "Completed {} judge evaluations for tenant {}",
                                                        verdicts.len(),
                                                        tenant_id.0
                                                    );
                                                }
                                                Err(e) => {
                                                    tracing::error!("Judge evaluation failed: {}", e);
                                                }
                                            }
                                        } else {
                                            tracing::debug!("No observations to judge for tenant {}", tenant_id.0);
                                        }
                                    }
                                    Err(e) => {
                                        tracing::error!("Failed to get observations for judging: {}", e);
                                    }
                                }
                            }
                            WorkerMessage::Ping => {
                                tracing::debug!("Judge worker health check: OK");
                            }
                            _ => {}
                        }
                    }
                }
            }

            tracing::info!("Judge worker stopped");
        });

        self.worker_handles.push(handle);
        tracing::info!("Judge worker started");
        Ok(())
    }

    /// Start the fine-tuning worker
    pub async fn start_finetuning_worker(&mut self) -> Result<()> {
        tracing::info!("Starting fine-tuning worker...");

        let api_key = self
            .openai_api_key
            .clone()
            .ok_or_else(|| anyhow::anyhow!("OpenAI API key not set. Use with_openai_key()"))?;

        let (tx, mut rx) = mpsc::channel::<WorkerMessage>(100);
        self.finetuning_tx = Some(tx);

        let metadata_store = Arc::clone(&self.metadata_store);
        let observation_store = Arc::clone(&self.observation_store);

        let handle = tokio::spawn(async move {
            let worker = FineTuningWorker::new(metadata_store, observation_store, api_key);

            loop {
                tokio::select! {
                    Some(msg) = rx.recv() => {
                        match msg {
                            WorkerMessage::Shutdown => {
                                tracing::info!("Fine-tuning worker shutting down...");
                                break;
                            }
                            WorkerMessage::RunFineTuning { tenant_id, cluster_id } => {
                                tracing::info!(
                                    "Running fine-tuning for tenant {} cluster {}",
                                    tenant_id.0,
                                    cluster_id
                                );
                                match worker.process_job(tenant_id, cluster_id).await {
                                    Ok(job) => {
                                        tracing::info!(
                                            "Fine-tuning job {} completed: {:?}",
                                            job.id,
                                            job.status
                                        );
                                    }
                                    Err(e) => {
                                        tracing::error!("Fine-tuning failed: {}", e);
                                    }
                                }
                            }
                            WorkerMessage::Ping => {
                                tracing::debug!("Fine-tuning worker health check: OK");
                            }
                            _ => {}
                        }
                    }
                }
            }

            tracing::info!("Fine-tuning worker stopped");
        });

        self.worker_handles.push(handle);
        tracing::info!("Fine-tuning worker started");
        Ok(())
    }

    /// Trigger on-demand clustering for a tenant
    pub async fn trigger_clustering(&self, tenant_id: TenantId) -> Result<()> {
        if self.use_distributed {
            // Use NNG message bus for distributed mode
            if let Some(bus) = &self.message_bus {
                bus.publish(&WorkerJobMessage::ClusteringJob {
                    tenant_id,
                    priority: 5,
                })
                .await?;
            }
        } else {
            // Use local channel
            if let Some(tx) = &self.clustering_tx {
                tx.send(WorkerMessage::RunClustering(tenant_id)).await?;
            }
        }
        Ok(())
    }

    /// Trigger on-demand fine-tuning for a cluster
    pub async fn trigger_finetuning(&self, tenant_id: TenantId, cluster_id: String) -> Result<()> {
        if self.use_distributed {
            // Use NNG message bus for distributed mode
            if let Some(bus) = &self.message_bus {
                bus.publish(&WorkerJobMessage::FineTuningJob {
                    tenant_id,
                    cluster_id,
                })
                .await?;
            }
        } else {
            // Use local channel
            if let Some(tx) = &self.finetuning_tx {
                tx.send(WorkerMessage::RunFineTuning {
                    tenant_id,
                    cluster_id,
                })
                .await?;
            }
        }
        Ok(())
    }

    /// Send health check ping to all workers
    pub async fn health_check(&self) -> Result<()> {
        if let Some(tx) = &self.clustering_tx {
            let _ = tx.send(WorkerMessage::Ping).await;
        }
        if let Some(tx) = &self.judge_tx {
            let _ = tx.send(WorkerMessage::Ping).await;
        }
        if let Some(tx) = &self.finetuning_tx {
            let _ = tx.send(WorkerMessage::Ping).await;
        }
        Ok(())
    }

    /// Shutdown all workers gracefully
    pub async fn shutdown(self) -> Result<()> {
        tracing::info!("Orchestrator shutting down all workers...");

        // Send shutdown signal to all workers
        if let Some(tx) = &self.clustering_tx {
            let _ = tx.send(WorkerMessage::Shutdown).await;
        }
        if let Some(tx) = &self.judge_tx {
            let _ = tx.send(WorkerMessage::Shutdown).await;
        }
        if let Some(tx) = &self.finetuning_tx {
            let _ = tx.send(WorkerMessage::Shutdown).await;
        }

        // Wait for all workers to finish
        for handle in self.worker_handles {
            if let Err(e) = handle.await {
                tracing::error!("Worker task panicked: {}", e);
            }
        }

        tracing::info!("All workers shut down successfully");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use super::*;

    #[test]
    fn test_orchestrator_creation() {
        // Basic test to ensure orchestrator can be created
        // More integration tests will be added
    }
}
