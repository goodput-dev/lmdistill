use lmdistill_core::{TenantId, TenantConfig, Cluster, Error, Result};
use crate::backend::StorageBackend;
use serde_json;
use std::sync::Arc;

/// Metadata store for tenant configurations and clusters
pub struct MetadataStore {
    backend: Arc<dyn StorageBackend>,
}

impl MetadataStore {
    pub fn new(backend: Arc<dyn StorageBackend>) -> Self {
        Self { backend }
    }

    // Tenant operations
    pub fn get_tenant(&self, id: &TenantId) -> Result<Option<TenantConfig>> {
        let key = format!("tenants/{}/config", id.0);

        match self.backend.get("metadata", key.as_bytes())? {
            Some(data) => {
                let config = serde_json::from_slice(&data)
                    .map_err(|e| Error::SerializationError(format!("Failed to deserialize tenant config: {}", e)))?;
                Ok(Some(config))
            }
            None => Ok(None),
        }
    }

    pub fn set_tenant(&self, config: &TenantConfig) -> Result<()> {
        let key = format!("tenants/{}/config", config.id.0);
        let data = serde_json::to_vec(config)
            .map_err(|e| Error::SerializationError(format!("Failed to serialize tenant config: {}", e)))?;

        self.backend.set("metadata", key.as_bytes(), &data)
    }

    pub fn list_tenants(&self) -> Result<Vec<TenantConfig>> {
        let results = self.backend.scan("metadata", b"tenants/")?;
        let mut tenants = Vec::new();

        for (_, value) in results {
            if let Ok(config) = serde_json::from_slice::<TenantConfig>(&value) {
                tenants.push(config);
            }
        }

        Ok(tenants)
    }

    // Cluster operations
    pub fn get_cluster(&self, tenant_id: &TenantId, cluster_id: &str) -> Result<Option<Cluster>> {
        let key = format!("tenants/{}/clusters/{}", tenant_id.0, cluster_id);

        match self.backend.get("metadata", key.as_bytes())? {
            Some(data) => {
                let cluster = serde_json::from_slice(&data)
                    .map_err(|e| Error::SerializationError(format!("Failed to deserialize cluster: {}", e)))?;
                Ok(Some(cluster))
            }
            None => Ok(None),
        }
    }

    pub fn set_cluster(&self, tenant_id: &TenantId, cluster: &Cluster) -> Result<()> {
        let key = format!("tenants/{}/clusters/{}", tenant_id.0, cluster.id);
        let data = serde_json::to_vec(cluster)
            .map_err(|e| Error::SerializationError(format!("Failed to serialize cluster: {}", e)))?;

        self.backend.set("metadata", key.as_bytes(), &data)
    }

    pub fn list_clusters(&self, tenant_id: &TenantId) -> Result<Vec<Cluster>> {
        let prefix = format!("tenants/{}/clusters/", tenant_id.0);
        let results = self.backend.scan("metadata", prefix.as_bytes())?;
        let mut clusters = Vec::new();

        for (_, value) in results {
            if let Ok(cluster) = serde_json::from_slice::<Cluster>(&value) {
                clusters.push(cluster);
            }
        }

        Ok(clusters)
    }

    pub fn delete_cluster(&self, tenant_id: &TenantId, cluster_id: &str) -> Result<()> {
        let key = format!("tenants/{}/clusters/{}", tenant_id.0, cluster_id);
        self.backend.delete("metadata", key.as_bytes())
    }
}
