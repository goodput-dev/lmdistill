use lmdistill_core::{TenantId, ObservationEnvelope, Error, Result};
use crate::backend::StorageBackend;
use std::sync::Arc;
use chrono::Utc;

/// Observation store for request/response pairs
/// Uses rkyv for zero-copy serialization (future enhancement)
pub struct ObservationStore {
    backend: Arc<dyn StorageBackend>,
}

impl ObservationStore {
    pub fn new(backend: Arc<dyn StorageBackend>) -> Self {
        Self { backend }
    }

    pub fn record(&self, tenant_id: &TenantId, observation: &ObservationEnvelope) -> Result<()> {
        // Create time-based key for sorting and efficient querying
        let timestamp = observation.metadata.timestamp.timestamp_millis();
        let key = format!(
            "observations/{}/{}/{}",
            tenant_id.0,
            timestamp,
            observation.metadata.request_id.0
        );

        // Serialize observation (using JSON for now, rkyv for future optimization)
        let data = serde_json::to_vec(observation)
            .map_err(|e| Error::SerializationError(format!("Failed to serialize observation: {}", e)))?;

        self.backend.set("observations", key.as_bytes(), &data)
    }

    pub fn get_recent(
        &self,
        tenant_id: &TenantId,
        limit: usize,
    ) -> Result<Vec<ObservationEnvelope>> {
        let prefix = format!("observations/{}/", tenant_id.0);
        let results = self.backend.scan("observations", prefix.as_bytes())?;

        let mut observations = Vec::new();
        for (_, value) in results.into_iter().rev().take(limit) {
            if let Ok(obs) = serde_json::from_slice::<ObservationEnvelope>(&value) {
                observations.push(obs);
            }
        }

        Ok(observations)
    }

    pub fn count(&self, tenant_id: &TenantId) -> Result<usize> {
        let prefix = format!("observations/{}/", tenant_id.0);
        let results = self.backend.scan("observations", prefix.as_bytes())?;
        Ok(results.len())
    }
}
