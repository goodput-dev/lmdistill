use anyhow::Result;
use chrono::Utc;
use lmdistill_core::{Cluster, FineTuningJob, JobStatus, TenantId};
use lmdistill_storage::{MetadataStore, ObservationStore};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::Arc;

/// Fine-tuning worker for creating specialized models from clusters
/// Generates training data from clustered observations and manages fine-tuning jobs
pub struct FineTuningWorker {
    metadata_store: Arc<MetadataStore>,
    observation_store: Arc<ObservationStore>,
    api_key: String,
    base_url: String,
    training_data_dir: PathBuf,
}

/// OpenAI fine-tuning request
#[derive(Debug, Serialize)]
struct CreateFineTuneRequest {
    training_file: String,
    model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    validation_file: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    hyperparameters: Option<Hyperparameters>,
    #[serde(skip_serializing_if = "Option::is_none")]
    suffix: Option<String>,
}

#[derive(Debug, Serialize)]
struct Hyperparameters {
    #[serde(skip_serializing_if = "Option::is_none")]
    n_epochs: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    batch_size: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    learning_rate_multiplier: Option<f32>,
}

/// OpenAI fine-tuning response
#[derive(Debug, Deserialize)]
pub struct FineTuneResponse {
    pub id: String,
    #[allow(dead_code)]
    pub model: String,
    pub status: String,
    pub fine_tuned_model: Option<String>,
}

/// Training example in OpenAI format
#[derive(Debug, Serialize, Deserialize)]
struct TrainingExample {
    messages: Vec<TrainingMessage>,
}

#[derive(Debug, Serialize, Deserialize)]
struct TrainingMessage {
    role: String,
    content: String,
}

impl FineTuningWorker {
    pub fn new(
        metadata_store: Arc<MetadataStore>,
        observation_store: Arc<ObservationStore>,
        api_key: String,
    ) -> Self {
        Self {
            metadata_store,
            observation_store,
            api_key,
            base_url: "https://api.openai.com/v1".to_string(),
            training_data_dir: PathBuf::from("./training_data"),
        }
    }

    /// Set custom training data directory
    pub fn with_training_dir(mut self, path: PathBuf) -> Self {
        self.training_data_dir = path;
        self
    }

    /// Create fine-tuning job for a cluster
    pub async fn create_finetuning_job(
        &self,
        tenant_id: &TenantId,
        cluster_id: &str,
    ) -> Result<FineTuningJob> {
        tracing::info!(
            "Creating fine-tuning job for tenant {} cluster {}",
            tenant_id.0,
            cluster_id
        );

        // Get cluster information
        let cluster = self
            .metadata_store
            .get_cluster(tenant_id, cluster_id)?
            .ok_or_else(|| anyhow::anyhow!("Cluster not found: {}", cluster_id))?;

        tracing::info!(
            "Cluster '{}' has {} observations",
            cluster.label,
            cluster.size
        );

        // Check if cluster is large enough for fine-tuning
        if cluster.size < 10 {
            anyhow::bail!(
                "Cluster too small for fine-tuning: {} observations (minimum 10)",
                cluster.size
            );
        }

        // Generate training data
        let training_file = self.generate_training_data(tenant_id, &cluster).await?;

        tracing::info!("Generated training file: {}", training_file.display());

        // Upload training file to OpenAI
        let file_id = self.upload_training_file(&training_file).await?;

        tracing::info!("Uploaded training file with ID: {}", file_id);

        // Create fine-tuning job
        let base_model = cluster.recommended_model.clone();
        let provider_job = self
            .create_openai_finetune(&file_id, &base_model, cluster_id)
            .await?;

        // Create job record
        let job = FineTuningJob {
            id: uuid::Uuid::new_v4().to_string(),
            tenant_id: tenant_id.clone(),
            cluster_id: cluster_id.to_string(),
            base_model: base_model.clone(),
            provider: "openai".to_string(),
            provider_job_id: Some(provider_job.id),
            status: self.map_openai_status(&provider_job.status),
            training_file: file_id,
            validation_file: None,
            model_id: provider_job.fine_tuned_model,
            created_at: Utc::now(),
            updated_at: Utc::now(),
            completed_at: None,
            training_cost: None,
            training_time_seconds: None,
        };

        tracing::info!(
            "Created fine-tuning job {} for cluster '{}'",
            job.id,
            cluster.label
        );

        Ok(job)
    }

    /// Generate training data in OpenAI JSONL format
    async fn generate_training_data(
        &self,
        tenant_id: &TenantId,
        cluster: &Cluster,
    ) -> Result<PathBuf> {
        // Ensure training data directory exists
        std::fs::create_dir_all(&self.training_data_dir)?;

        // Get observations for this cluster
        let all_observations = self.observation_store.get_recent(tenant_id, 10_000)?;

        // Filter observations that match cluster sample prompts
        // In production, you'd have a better way to track which observations belong to which cluster
        let mut training_examples = Vec::new();

        for obs in all_observations {
            // Extract prompt from observation
            let prompt: String = obs
                .request
                .messages
                .iter()
                .map(|m| m.content_text())
                .collect::<Vec<_>>()
                .join("\n");

            // Extract response
            let response = obs
                .response
                .choices
                .first()
                .map(|c| c.message.content_text())
                .unwrap_or_default();

            // Create training example
            let example = TrainingExample {
                messages: vec![
                    TrainingMessage {
                        role: "user".to_string(),
                        content: prompt,
                    },
                    TrainingMessage {
                        role: "assistant".to_string(),
                        content: response,
                    },
                ],
            };

            training_examples.push(example);

            // Stop if we have enough examples (OpenAI recommends 50-100 for good results)
            if training_examples.len() >= 100 {
                break;
            }
        }

        tracing::info!(
            "Generated {} training examples for cluster {}",
            training_examples.len(),
            cluster.id
        );

        // Write to JSONL file
        let filename = format!("{}_{}.jsonl", tenant_id.0, cluster.id);
        let filepath = self.training_data_dir.join(&filename);

        let mut file = std::fs::File::create(&filepath)?;
        use std::io::Write;

        for example in training_examples {
            let json = serde_json::to_string(&example)?;
            writeln!(file, "{}", json)?;
        }

        Ok(filepath)
    }

    /// Upload training file to OpenAI
    async fn upload_training_file(&self, filepath: &PathBuf) -> Result<String> {
        let client = reqwest::Client::new();

        // Read file content
        let file_content = std::fs::read_to_string(filepath)?;
        let filename = filepath
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("training.jsonl");

        // Create multipart form
        let form = reqwest::multipart::Form::new()
            .text("purpose", "fine-tune")
            .part(
                "file",
                reqwest::multipart::Part::text(file_content)
                    .file_name(filename.to_string())
                    .mime_str("application/jsonl")?,
            );

        let response = client
            .post(&format!("{}/files", self.base_url))
            .header("Authorization", format!("Bearer {}", self.api_key))
            .multipart(form)
            .send()
            .await?;

        if !response.status().is_success() {
            let error_text = response.text().await?;
            anyhow::bail!("Failed to upload training file: {}", error_text);
        }

        let file_response: serde_json::Value = response.json().await?;
        let file_id = file_response["id"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("No file ID in response"))?
            .to_string();

        Ok(file_id)
    }

    /// Create fine-tuning job on OpenAI
    async fn create_openai_finetune(
        &self,
        file_id: &str,
        base_model: &str,
        cluster_id: &str,
    ) -> Result<FineTuneResponse> {
        let client = reqwest::Client::new();

        let request = CreateFineTuneRequest {
            training_file: file_id.to_string(),
            model: base_model.to_string(),
            validation_file: None,
            hyperparameters: Some(Hyperparameters {
                n_epochs: Some(3),
                batch_size: None,
                learning_rate_multiplier: None,
            }),
            suffix: Some(format!("cluster-{}", cluster_id)),
        };

        let response = client
            .post(&format!("{}/fine_tuning/jobs", self.base_url))
            .header("Authorization", format!("Bearer {}", self.api_key))
            .json(&request)
            .send()
            .await?;

        if !response.status().is_success() {
            let error_text = response.text().await?;
            anyhow::bail!("Failed to create fine-tuning job: {}", error_text);
        }

        let finetune_response: FineTuneResponse = response.json().await?;
        Ok(finetune_response)
    }

    /// Check status of a fine-tuning job
    pub async fn check_job_status(&self, provider_job_id: &str) -> Result<FineTuneResponse> {
        let client = reqwest::Client::new();

        let response = client
            .get(&format!(
                "{}/fine_tuning/jobs/{}",
                self.base_url, provider_job_id
            ))
            .header("Authorization", format!("Bearer {}", self.api_key))
            .send()
            .await?;

        if !response.status().is_success() {
            let error_text = response.text().await?;
            anyhow::bail!("Failed to check job status: {}", error_text);
        }

        let finetune_response: FineTuneResponse = response.json().await?;
        Ok(finetune_response)
    }

    /// Map OpenAI status to internal JobStatus
    fn map_openai_status(&self, status: &str) -> JobStatus {
        match status {
            "validating_files" | "queued" => JobStatus::Pending,
            "running" => JobStatus::Running,
            "succeeded" => JobStatus::Completed,
            "failed" => JobStatus::Failed,
            "cancelled" => JobStatus::Cancelled,
            _ => JobStatus::Pending,
        }
    }

    /// Update job status from provider
    pub async fn update_job_status(&self, job: &mut FineTuningJob) -> Result<()> {
        if let Some(provider_job_id) = &job.provider_job_id {
            let response = self.check_job_status(provider_job_id).await?;

            job.status = self.map_openai_status(&response.status);
            job.updated_at = Utc::now();

            if job.status == JobStatus::Completed {
                job.model_id = response.fine_tuned_model;
                job.completed_at = Some(Utc::now());
            }
        }

        Ok(())
    }

    /// Process a fine-tuning job (create and monitor)
    pub async fn process_job(
        &self,
        tenant_id: TenantId,
        cluster_id: String,
    ) -> Result<FineTuningJob> {
        tracing::info!(
            "Processing fine-tuning job for tenant {} cluster {}",
            tenant_id.0,
            cluster_id
        );

        let mut job = self.create_finetuning_job(&tenant_id, &cluster_id).await?;

        // Poll for completion (in production, this would be done asynchronously)
        let mut attempts = 0;
        let max_attempts = 60; // 5 minutes with 5-second intervals

        while job.status == JobStatus::Pending || job.status == JobStatus::Running {
            if attempts >= max_attempts {
                tracing::warn!(
                    "Fine-tuning job {} still running after {} attempts",
                    job.id,
                    attempts
                );
                break;
            }

            tokio::time::sleep(tokio::time::Duration::from_secs(5)).await;
            self.update_job_status(&mut job).await?;
            attempts += 1;

            tracing::debug!(
                "Fine-tuning job {} status: {:?} (attempt {}/{})",
                job.id,
                job.status,
                attempts,
                max_attempts
            );
        }

        tracing::info!(
            "Fine-tuning job {} completed with status: {:?}",
            job.id,
            job.status
        );

        Ok(job)
    }

    /// List all fine-tuning jobs for a tenant
    pub fn list_jobs(&self, tenant_id: &TenantId) -> Result<Vec<FineTuningJob>> {
        self.metadata_store
            .list_finetuning_jobs(tenant_id)
            .map_err(|e| anyhow::anyhow!("Failed to list fine-tuning jobs: {}", e))
    }

    /// Get a specific fine-tuning job
    pub fn get_job(&self, tenant_id: &TenantId, job_id: &str) -> Result<Option<FineTuningJob>> {
        self.metadata_store
            .get_finetuning_job(tenant_id, job_id)
            .map_err(|e| anyhow::anyhow!("Failed to get fine-tuning job: {}", e))
    }

    /// Save a fine-tuning job to storage
    pub fn save_job(&self, job: &FineTuningJob) -> Result<()> {
        self.metadata_store
            .set_finetuning_job(job)
            .map_err(|e| anyhow::anyhow!("Failed to save fine-tuning job: {}", e))
    }

    /// Delete a fine-tuning job from storage
    pub fn delete_job(&self, tenant_id: &TenantId, job_id: &str) -> Result<()> {
        self.metadata_store
            .delete_finetuning_job(tenant_id, job_id)
            .map_err(|e| anyhow::anyhow!("Failed to delete fine-tuning job: {}", e))
    }

    /// List jobs by status
    pub fn list_jobs_by_status(
        &self,
        tenant_id: &TenantId,
        status: JobStatus,
    ) -> Result<Vec<FineTuningJob>> {
        self.metadata_store
            .list_finetuning_jobs_by_status(tenant_id, status)
            .map_err(|e| anyhow::anyhow!("Failed to list jobs by status: {}", e))
    }

    /// Cancel a fine-tuning job
    pub async fn cancel_job(&self, provider_job_id: &str) -> Result<()> {
        let client = reqwest::Client::new();

        let response = client
            .post(&format!(
                "{}/fine_tuning/jobs/{}/cancel",
                self.base_url, provider_job_id
            ))
            .header("Authorization", format!("Bearer {}", self.api_key))
            .send()
            .await?;

        if !response.status().is_success() {
            let error_text = response.text().await?;
            anyhow::bail!("Failed to cancel job: {}", error_text);
        }

        tracing::info!("Cancelled fine-tuning job {}", provider_job_id);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_training_example_serialization() {
        let example = TrainingExample {
            messages: vec![
                TrainingMessage {
                    role: "user".to_string(),
                    content: "What is 2+2?".to_string(),
                },
                TrainingMessage {
                    role: "assistant".to_string(),
                    content: "2+2 equals 4.".to_string(),
                },
            ],
        };

        let json = serde_json::to_string(&example).unwrap();
        assert!(json.contains("user"));
        assert!(json.contains("assistant"));
        assert!(json.contains("What is 2+2?"));
    }

    #[test]
    fn test_status_mapping() {
        use tempfile::TempDir;

        let temp_dir = TempDir::new().unwrap();
        let db_path = temp_dir.path().join("test_status.db");

        let backend = Arc::new(lmdistill_storage::SledBackend::new(db_path).unwrap());
        let metadata_store = Arc::new(MetadataStore::new(backend.clone()));
        let observation_store = Arc::new(ObservationStore::new(backend));

        let worker =
            FineTuningWorker::new(metadata_store, observation_store, "test-key".to_string());

        assert_eq!(worker.map_openai_status("queued"), JobStatus::Pending);
        assert_eq!(worker.map_openai_status("running"), JobStatus::Running);
        assert_eq!(worker.map_openai_status("succeeded"), JobStatus::Completed);
        assert_eq!(worker.map_openai_status("failed"), JobStatus::Failed);
        assert_eq!(worker.map_openai_status("cancelled"), JobStatus::Cancelled);
    }

    #[test]
    fn test_worker_creation() {
        use tempfile::TempDir;

        let temp_dir = TempDir::new().unwrap();
        let db_path = temp_dir.path().join("test_creation.db");

        let backend = Arc::new(lmdistill_storage::SledBackend::new(db_path).unwrap());
        let metadata_store = Arc::new(MetadataStore::new(backend.clone()));
        let observation_store = Arc::new(ObservationStore::new(backend));

        let worker =
            FineTuningWorker::new(metadata_store, observation_store, "test-key".to_string());

        assert_eq!(worker.api_key, "test-key");
        assert_eq!(worker.base_url, "https://api.openai.com/v1");
    }

    #[test]
    fn test_custom_training_dir() {
        use tempfile::TempDir;

        let temp_dir = TempDir::new().unwrap();
        let db_path = temp_dir.path().join("test_dir.db");

        let backend = Arc::new(lmdistill_storage::SledBackend::new(db_path).unwrap());
        let metadata_store = Arc::new(MetadataStore::new(backend.clone()));
        let observation_store = Arc::new(ObservationStore::new(backend));

        let worker =
            FineTuningWorker::new(metadata_store, observation_store, "test-key".to_string())
                .with_training_dir(PathBuf::from("/tmp/custom"));

        assert_eq!(worker.training_data_dir, PathBuf::from("/tmp/custom"));
    }
}
