use crate::backend::StorageBackend;
use lmdistill_core::{Cluster, Error, FineTuningJob, Result, TenantConfig, TenantId};
use serde_json;
use std::sync::Arc;

/// Metadata store for tenant configurations, clusters, and fine-tuning jobs
pub struct MetadataStore {
    backend: Arc<dyn StorageBackend>,
}

impl MetadataStore {
    pub fn new(backend: Arc<dyn StorageBackend>) -> Self {
        Self { backend }
    }

    // =========================================================================
    // Tenant Operations
    // =========================================================================

    pub fn get_tenant(&self, id: &TenantId) -> Result<Option<TenantConfig>> {
        let key = format!("tenants/{}/config", id.0);

        match self.backend.get("metadata", key.as_bytes())? {
            Some(data) => {
                let config = serde_json::from_slice(&data).map_err(|e| {
                    Error::SerializationError(format!("Failed to deserialize tenant config: {}", e))
                })?;
                Ok(Some(config))
            }
            None => Ok(None),
        }
    }

    pub fn set_tenant(&self, config: &TenantConfig) -> Result<()> {
        let key = format!("tenants/{}/config", config.id.0);
        let data = serde_json::to_vec(config).map_err(|e| {
            Error::SerializationError(format!("Failed to serialize tenant config: {}", e))
        })?;

        self.backend.set("metadata", key.as_bytes(), &data)
    }

    pub fn delete_tenant(&self, id: &TenantId) -> Result<()> {
        let key = format!("tenants/{}/config", id.0);
        self.backend.delete("metadata", key.as_bytes())
    }

    pub fn list_tenants(&self) -> Result<Vec<TenantConfig>> {
        let results = self.backend.scan("metadata", b"tenants/")?;
        let mut tenants = Vec::new();
        let mut errors = Vec::new();

        for (key, value) in results {
            // Only process config entries, not clusters or jobs
            let key_str = String::from_utf8_lossy(&key);
            if !key_str.ends_with("/config") {
                continue;
            }

            match serde_json::from_slice::<TenantConfig>(&value) {
                Ok(config) => tenants.push(config),
                Err(e) => {
                    // Log the error but continue processing other tenants
                    tracing::warn!(
                        "Failed to deserialize tenant config for key '{}': {}",
                        key_str,
                        e
                    );
                    errors.push(format!("{}: {}", key_str, e));
                }
            }
        }

        // Log summary if there were errors
        if !errors.is_empty() {
            tracing::error!(
                "Encountered {} deserialization errors while listing tenants",
                errors.len()
            );
        }

        Ok(tenants)
    }

    pub fn tenant_exists(&self, id: &TenantId) -> Result<bool> {
        let key = format!("tenants/{}/config", id.0);
        self.backend.exists("metadata", key.as_bytes())
    }

    // =========================================================================
    // Cluster Operations
    // =========================================================================

    pub fn get_cluster(&self, tenant_id: &TenantId, cluster_id: &str) -> Result<Option<Cluster>> {
        let key = format!("tenants/{}/clusters/{}", tenant_id.0, cluster_id);

        match self.backend.get("metadata", key.as_bytes())? {
            Some(data) => {
                let cluster = serde_json::from_slice(&data).map_err(|e| {
                    Error::SerializationError(format!("Failed to deserialize cluster: {}", e))
                })?;
                Ok(Some(cluster))
            }
            None => Ok(None),
        }
    }

    pub fn set_cluster(&self, tenant_id: &TenantId, cluster: &Cluster) -> Result<()> {
        let key = format!("tenants/{}/clusters/{}", tenant_id.0, cluster.id);
        let data = serde_json::to_vec(cluster).map_err(|e| {
            Error::SerializationError(format!("Failed to serialize cluster: {}", e))
        })?;

        self.backend.set("metadata", key.as_bytes(), &data)
    }

    pub fn list_clusters(&self, tenant_id: &TenantId) -> Result<Vec<Cluster>> {
        let prefix = format!("tenants/{}/clusters/", tenant_id.0);
        let results = self.backend.scan("metadata", prefix.as_bytes())?;
        let mut clusters = Vec::new();

        for (key, value) in results {
            match serde_json::from_slice::<Cluster>(&value) {
                Ok(cluster) => clusters.push(cluster),
                Err(e) => {
                    let key_str = String::from_utf8_lossy(&key);
                    tracing::warn!("Failed to deserialize cluster for key '{}': {}", key_str, e);
                }
            }
        }

        Ok(clusters)
    }

    pub fn delete_cluster(&self, tenant_id: &TenantId, cluster_id: &str) -> Result<()> {
        let key = format!("tenants/{}/clusters/{}", tenant_id.0, cluster_id);
        self.backend.delete("metadata", key.as_bytes())
    }

    pub fn count_clusters(&self, tenant_id: &TenantId) -> Result<usize> {
        let prefix = format!("tenants/{}/clusters/", tenant_id.0);
        self.backend.count_keys("metadata", prefix.as_bytes())
    }

    // =========================================================================
    // Fine-Tuning Job Operations
    // =========================================================================

    pub fn get_finetuning_job(
        &self,
        tenant_id: &TenantId,
        job_id: &str,
    ) -> Result<Option<FineTuningJob>> {
        let key = format!("tenants/{}/finetuning_jobs/{}", tenant_id.0, job_id);

        match self.backend.get("metadata", key.as_bytes())? {
            Some(data) => {
                let job = serde_json::from_slice(&data).map_err(|e| {
                    Error::SerializationError(format!(
                        "Failed to deserialize fine-tuning job: {}",
                        e
                    ))
                })?;
                Ok(Some(job))
            }
            None => Ok(None),
        }
    }

    pub fn set_finetuning_job(&self, job: &FineTuningJob) -> Result<()> {
        let key = format!("tenants/{}/finetuning_jobs/{}", job.tenant_id.0, job.id);
        let data = serde_json::to_vec(job).map_err(|e| {
            Error::SerializationError(format!("Failed to serialize fine-tuning job: {}", e))
        })?;

        self.backend.set("metadata", key.as_bytes(), &data)
    }

    pub fn list_finetuning_jobs(&self, tenant_id: &TenantId) -> Result<Vec<FineTuningJob>> {
        let prefix = format!("tenants/{}/finetuning_jobs/", tenant_id.0);
        let results = self.backend.scan("metadata", prefix.as_bytes())?;
        let mut jobs = Vec::new();

        for (key, value) in results {
            match serde_json::from_slice::<FineTuningJob>(&value) {
                Ok(job) => jobs.push(job),
                Err(e) => {
                    let key_str = String::from_utf8_lossy(&key);
                    tracing::warn!(
                        "Failed to deserialize fine-tuning job for key '{}': {}",
                        key_str,
                        e
                    );
                }
            }
        }

        // Sort by created_at descending (most recent first)
        jobs.sort_by_key(|j| std::cmp::Reverse(j.created_at));

        Ok(jobs)
    }

    pub fn delete_finetuning_job(&self, tenant_id: &TenantId, job_id: &str) -> Result<()> {
        let key = format!("tenants/{}/finetuning_jobs/{}", tenant_id.0, job_id);
        self.backend.delete("metadata", key.as_bytes())
    }

    pub fn count_finetuning_jobs(&self, tenant_id: &TenantId) -> Result<usize> {
        let prefix = format!("tenants/{}/finetuning_jobs/", tenant_id.0);
        self.backend.count_keys("metadata", prefix.as_bytes())
    }

    /// Get all jobs with a specific status
    pub fn list_finetuning_jobs_by_status(
        &self,
        tenant_id: &TenantId,
        status: lmdistill_core::JobStatus,
    ) -> Result<Vec<FineTuningJob>> {
        let jobs = self.list_finetuning_jobs(tenant_id)?;
        Ok(jobs.into_iter().filter(|j| j.status == status).collect())
    }

    /// Get jobs for a specific cluster
    pub fn list_finetuning_jobs_by_cluster(
        &self,
        tenant_id: &TenantId,
        cluster_id: &str,
    ) -> Result<Vec<FineTuningJob>> {
        let jobs = self.list_finetuning_jobs(tenant_id)?;
        Ok(jobs
            .into_iter()
            .filter(|j| j.cluster_id == cluster_id)
            .collect())
    }
}
