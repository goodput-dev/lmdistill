use lmdistill_core::{TenantId, ObservationEnvelope, Error, Result};
use crate::backend::StorageBackend;
use std::sync::Arc;
use chrono::{DateTime, Utc, Duration};

/// Result of a paginated query
#[derive(Debug, Clone)]
pub struct PaginatedResult<T> {
    /// The items for this page
    pub items: Vec<T>,
    /// Whether there are more items after this page
    pub has_more: bool,
    /// Total count (if available, may be None for performance)
    pub total: Option<usize>,
    /// Cursor for next page (timestamp of last item)
    pub next_cursor: Option<i64>,
}

/// Observation store for request/response pairs
/// Uses rkyv for zero-copy serialization (future enhancement)
pub struct ObservationStore {
    backend: Arc<dyn StorageBackend>,
}

impl ObservationStore {
    pub fn new(backend: Arc<dyn StorageBackend>) -> Self {
        Self { backend }
    }

    /// Record a new observation
    pub fn record(&self, tenant_id: &TenantId, observation: &ObservationEnvelope) -> Result<()> {
        // Create time-based key for sorting and efficient querying
        let timestamp = observation.metadata.timestamp.timestamp_millis();
        let key = format!(
            "observations/{}/{:016}/{}",
            tenant_id.0,
            timestamp,
            observation.metadata.request_id.0
        );

        // Serialize observation (using JSON for now, rkyv for future optimization)
        let data = serde_json::to_vec(observation)
            .map_err(|e| Error::SerializationError(format!("Failed to serialize observation: {}", e)))?;

        self.backend.set("observations", key.as_bytes(), &data)
    }

    /// Get recent observations (simple version for backward compatibility)
    pub fn get_recent(
        &self,
        tenant_id: &TenantId,
        limit: usize,
    ) -> Result<Vec<ObservationEnvelope>> {
        let result = self.get_recent_paginated(tenant_id, limit, 0)?;
        Ok(result.items)
    }

    /// Get recent observations with pagination support
    ///
    /// # Arguments
    /// * `tenant_id` - Tenant to query
    /// * `limit` - Maximum number of items to return
    /// * `offset` - Number of items to skip (0-based)
    ///
    /// # Returns
    /// Paginated result with items and pagination metadata
    pub fn get_recent_paginated(
        &self,
        tenant_id: &TenantId,
        limit: usize,
        offset: usize,
    ) -> Result<PaginatedResult<ObservationEnvelope>> {
        let prefix = format!("observations/{}/", tenant_id.0);
        let results = self.backend.scan("observations", prefix.as_bytes())?;

        // Get total count before pagination
        let total_count = results.len();

        // Apply offset and limit (results are in ascending order, we want descending)
        let mut observations = Vec::new();
        let mut last_timestamp: Option<i64> = None;

        for (_key, value) in results.into_iter().rev().skip(offset).take(limit) {
            if let Ok(obs) = serde_json::from_slice::<ObservationEnvelope>(&value) {
                last_timestamp = Some(obs.metadata.timestamp.timestamp_millis());
                observations.push(obs);
            }
        }

        let has_more = offset + observations.len() < total_count;

        Ok(PaginatedResult {
            items: observations,
            has_more,
            total: Some(total_count),
            next_cursor: last_timestamp,
        })
    }

    /// Get observations by cursor (for efficient pagination)
    ///
    /// # Arguments
    /// * `tenant_id` - Tenant to query
    /// * `before_timestamp` - Get observations before this timestamp (milliseconds)
    /// * `limit` - Maximum number of items to return
    pub fn get_before_cursor(
        &self,
        tenant_id: &TenantId,
        before_timestamp: i64,
        limit: usize,
    ) -> Result<PaginatedResult<ObservationEnvelope>> {
        let prefix = format!("observations/{}/", tenant_id.0);
        let results = self.backend.scan("observations", prefix.as_bytes())?;

        let mut observations = Vec::new();
        let mut last_timestamp: Option<i64> = None;

        // Filter to items before the cursor and take limit
        for (key, value) in results.into_iter().rev() {
            // Extract timestamp from key
            if let Some(ts_str) = key_to_timestamp(&key) {
                if let Ok(ts) = ts_str.parse::<i64>() {
                    if ts < before_timestamp {
                        if observations.len() >= limit {
                            break;
                        }
                        if let Ok(obs) = serde_json::from_slice::<ObservationEnvelope>(&value) {
                            last_timestamp = Some(ts);
                            observations.push(obs);
                        }
                    }
                }
            }
        }

        let has_more = observations.len() == limit;

        Ok(PaginatedResult {
            items: observations,
            has_more,
            total: None, // Not computed for cursor-based pagination
            next_cursor: last_timestamp,
        })
    }

    /// Get observations within a time range
    ///
    /// # Arguments
    /// * `tenant_id` - Tenant to query
    /// * `start` - Start of time range (inclusive)
    /// * `end` - End of time range (inclusive)
    /// * `limit` - Maximum number of items to return
    pub fn get_by_time_range(
        &self,
        tenant_id: &TenantId,
        start: DateTime<Utc>,
        end: DateTime<Utc>,
        limit: usize,
    ) -> Result<Vec<ObservationEnvelope>> {
        let start_ms = start.timestamp_millis();
        let end_ms = end.timestamp_millis();

        let prefix = format!("observations/{}/", tenant_id.0);
        let results = self.backend.scan("observations", prefix.as_bytes())?;

        let mut observations = Vec::new();

        for (key, value) in results.into_iter().rev() {
            if observations.len() >= limit {
                break;
            }

            // Extract timestamp from key
            if let Some(ts_str) = key_to_timestamp(&key) {
                if let Ok(ts) = ts_str.parse::<i64>() {
                    if ts >= start_ms && ts <= end_ms {
                        if let Ok(obs) = serde_json::from_slice::<ObservationEnvelope>(&value) {
                            observations.push(obs);
                        }
                    }
                }
            }
        }

        Ok(observations)
    }

    /// Get observations from the last N hours/days
    pub fn get_recent_duration(
        &self,
        tenant_id: &TenantId,
        duration: Duration,
        limit: usize,
    ) -> Result<Vec<ObservationEnvelope>> {
        let end = Utc::now();
        let start = end - duration;
        self.get_by_time_range(tenant_id, start, end, limit)
    }

    /// Count observations for a tenant (optimized to only count keys)
    pub fn count(&self, tenant_id: &TenantId) -> Result<usize> {
        let prefix = format!("observations/{}/", tenant_id.0);
        self.backend.count_keys("observations", prefix.as_bytes())
    }

    /// Count observations within a time range
    pub fn count_by_time_range(
        &self,
        tenant_id: &TenantId,
        start: DateTime<Utc>,
        end: DateTime<Utc>,
    ) -> Result<usize> {
        let start_ms = start.timestamp_millis();
        let end_ms = end.timestamp_millis();

        let prefix = format!("observations/{}/", tenant_id.0);
        let results = self.backend.scan("observations", prefix.as_bytes())?;

        let mut count = 0;
        for (key, _) in results {
            if let Some(ts_str) = key_to_timestamp(&key) {
                if let Ok(ts) = ts_str.parse::<i64>() {
                    if ts >= start_ms && ts <= end_ms {
                        count += 1;
                    }
                }
            }
        }

        Ok(count)
    }

    // =========================================================================
    // Data Retention / Cleanup Methods
    // =========================================================================

    /// Delete observations older than the specified timestamp
    ///
    /// # Arguments
    /// * `tenant_id` - Tenant to clean up
    /// * `before` - Delete observations before this time
    ///
    /// # Returns
    /// Number of observations deleted
    pub fn cleanup_before(
        &self,
        tenant_id: &TenantId,
        before: DateTime<Utc>,
    ) -> Result<usize> {
        let before_ms = before.timestamp_millis();
        let prefix = format!("observations/{}/", tenant_id.0);
        let results = self.backend.scan("observations", prefix.as_bytes())?;

        let mut deleted_count = 0;
        for (key, _) in results {
            if let Some(ts_str) = key_to_timestamp(&key) {
                if let Ok(ts) = ts_str.parse::<i64>() {
                    if ts < before_ms {
                        self.backend.delete("observations", &key)?;
                        deleted_count += 1;
                    }
                }
            }
        }

        tracing::info!(
            "Cleaned up {} observations for tenant {} before {}",
            deleted_count,
            tenant_id.0,
            before
        );

        Ok(deleted_count)
    }

    /// Delete observations older than the specified duration
    ///
    /// # Arguments
    /// * `tenant_id` - Tenant to clean up
    /// * `max_age` - Maximum age of observations to keep
    ///
    /// # Returns
    /// Number of observations deleted
    pub fn cleanup_older_than(
        &self,
        tenant_id: &TenantId,
        max_age: Duration,
    ) -> Result<usize> {
        let cutoff = Utc::now() - max_age;
        self.cleanup_before(tenant_id, cutoff)
    }

    /// Delete all observations for a tenant
    ///
    /// # Returns
    /// Number of observations deleted
    pub fn cleanup_all(&self, tenant_id: &TenantId) -> Result<usize> {
        let prefix = format!("observations/{}/", tenant_id.0);
        let results = self.backend.scan("observations", prefix.as_bytes())?;

        let mut deleted_count = 0;
        for (key, _) in results {
            self.backend.delete("observations", &key)?;
            deleted_count += 1;
        }

        tracing::info!(
            "Deleted all {} observations for tenant {}",
            deleted_count,
            tenant_id.0
        );

        Ok(deleted_count)
    }

    /// Get storage statistics for a tenant
    pub fn get_stats(&self, tenant_id: &TenantId) -> Result<ObservationStats> {
        let prefix = format!("observations/{}/", tenant_id.0);
        let results = self.backend.scan("observations", prefix.as_bytes())?;

        let mut count = 0;
        let mut total_size: usize = 0;
        let mut oldest_timestamp: Option<i64> = None;
        let mut newest_timestamp: Option<i64> = None;

        for (key, value) in results {
            count += 1;
            total_size += value.len();

            if let Some(ts_str) = key_to_timestamp(&key) {
                if let Ok(ts) = ts_str.parse::<i64>() {
                    oldest_timestamp = Some(oldest_timestamp.map_or(ts, |old| old.min(ts)));
                    newest_timestamp = Some(newest_timestamp.map_or(ts, |new| new.max(ts)));
                }
            }
        }

        Ok(ObservationStats {
            count,
            total_size_bytes: total_size,
            oldest_timestamp,
            newest_timestamp,
        })
    }
}

/// Statistics about observations for a tenant
#[derive(Debug, Clone)]
pub struct ObservationStats {
    /// Total number of observations
    pub count: usize,
    /// Total storage size in bytes
    pub total_size_bytes: usize,
    /// Oldest observation timestamp (milliseconds)
    pub oldest_timestamp: Option<i64>,
    /// Newest observation timestamp (milliseconds)
    pub newest_timestamp: Option<i64>,
}

impl ObservationStats {
    /// Get the time range of observations
    pub fn time_range(&self) -> Option<(DateTime<Utc>, DateTime<Utc>)> {
        match (self.oldest_timestamp, self.newest_timestamp) {
            (Some(oldest), Some(newest)) => {
                let oldest_dt = DateTime::from_timestamp_millis(oldest)?;
                let newest_dt = DateTime::from_timestamp_millis(newest)?;
                Some((oldest_dt, newest_dt))
            }
            _ => None,
        }
    }

    /// Get average observation size in bytes
    pub fn avg_size_bytes(&self) -> usize {
        if self.count > 0 {
            self.total_size_bytes / self.count
        } else {
            0
        }
    }
}

/// Helper to extract timestamp from observation key
fn key_to_timestamp(key: &[u8]) -> Option<String> {
    let key_str = std::str::from_utf8(key).ok()?;
    // Key format: observations/{tenant_id}/{timestamp}/{request_id}
    let parts: Vec<&str> = key_str.split('/').collect();
    if parts.len() >= 3 {
        Some(parts[2].to_string())
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SledBackend;
    use lmdistill_core::{
        RequestId, RequestMetadata, ChatRequest, ChatResponse, ChatMessage, ChatChoice,
        MessageContent, RoutingStrategy,
    };
    use tempfile::TempDir;

    fn create_test_store() -> (ObservationStore, TempDir) {
        let temp_dir = TempDir::new().unwrap();
        let backend = Arc::new(SledBackend::new(temp_dir.path()).unwrap());
        let store = ObservationStore::new(backend as Arc<dyn StorageBackend>);
        (store, temp_dir)
    }

    fn create_test_observation(tenant_id: &TenantId, request_id: RequestId) -> ObservationEnvelope {
        let metadata = RequestMetadata {
            request_id,
            tenant_id: tenant_id.clone(),
            timestamp: Utc::now(),
            requested_model: "gpt-4".to_string(),
            actual_model: "gpt-4".to_string(),
            routing_strategy: RoutingStrategy::Fallback,
            routing_confidence: None,
            cluster_id: None,
            latency_ms: Some(100),
            cost_usd: None,
            provider: "openai".to_string(),
        };

        let request = ChatRequest {
            model: "gpt-4".to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: MessageContent::Text("Hello".to_string()),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            }],
            temperature: None,
            max_tokens: None,
            top_p: None,
            frequency_penalty: None,
            presence_penalty: None,
            stop: None,
            stream: None,
            stream_options: None,
            user: None,
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
            response_format: None,
            seed: None,
            logprobs: None,
            top_logprobs: None,
            n: None,
            logit_bias: None,
        };

        let response = ChatResponse {
            id: "test".to_string(),
            object: "chat.completion".to_string(),
            created: 0,
            model: "gpt-4".to_string(),
            choices: vec![ChatChoice {
                index: 0,
                message: ChatMessage {
                    role: "assistant".to_string(),
                    content: MessageContent::Text("Hi!".to_string()),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                },
                finish_reason: Some("stop".to_string()),
                logprobs: None,
            }],
            usage: None,
            system_fingerprint: None,
        };

        ObservationEnvelope::new(metadata, request, response)
    }

    #[test]
    fn test_pagination_result_struct() {
        let result: PaginatedResult<i32> = PaginatedResult {
            items: vec![1, 2, 3],
            has_more: true,
            total: Some(10),
            next_cursor: Some(123),
        };

        assert_eq!(result.items.len(), 3);
        assert!(result.has_more);
        assert_eq!(result.total, Some(10));
    }

    #[test]
    fn test_observation_stats() {
        let stats = ObservationStats {
            count: 100,
            total_size_bytes: 10000,
            oldest_timestamp: Some(1000),
            newest_timestamp: Some(2000),
        };

        assert_eq!(stats.avg_size_bytes(), 100);
        assert!(stats.time_range().is_some());
    }

    #[test]
    fn test_observation_stats_empty() {
        let stats = ObservationStats {
            count: 0,
            total_size_bytes: 0,
            oldest_timestamp: None,
            newest_timestamp: None,
        };

        assert_eq!(stats.avg_size_bytes(), 0);
        assert!(stats.time_range().is_none());
    }

    #[test]
    fn test_record_and_retrieve_observation() {
        let (store, _dir) = create_test_store();
        let tenant_id = TenantId::new("test-tenant");
        let obs = create_test_observation(&tenant_id, RequestId::new());

        // Record
        store.record(&tenant_id, &obs).unwrap();

        // Retrieve
        let result = store.get_recent(&tenant_id, 10).unwrap();
        assert_eq!(result.len(), 1);
    }

    #[test]
    fn test_pagination() {
        let (store, _dir) = create_test_store();
        let tenant_id = TenantId::new("test-tenant");

        // Record 5 observations
        for _ in 0..5 {
            let obs = create_test_observation(&tenant_id, RequestId::new());
            store.record(&tenant_id, &obs).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(10));
        }

        // Get paginated with limit 2, offset 0
        let result = store.get_recent_paginated(&tenant_id, 2, 0).unwrap();
        assert_eq!(result.items.len(), 2);
        assert!(result.has_more);
        assert_eq!(result.total, Some(5));

        // Get paginated with limit 2, offset 2
        let result = store.get_recent_paginated(&tenant_id, 2, 2).unwrap();
        assert_eq!(result.items.len(), 2);
        assert!(result.has_more);

        // Get paginated with limit 2, offset 4
        let result = store.get_recent_paginated(&tenant_id, 2, 4).unwrap();
        assert_eq!(result.items.len(), 1);
        assert!(!result.has_more);
    }

    #[test]
    fn test_count() {
        let (store, _dir) = create_test_store();
        let tenant_id = TenantId::new("test-tenant");

        // Empty initially
        assert_eq!(store.count(&tenant_id).unwrap(), 0);

        // Record 3 observations
        for _ in 0..3 {
            let obs = create_test_observation(&tenant_id, RequestId::new());
            store.record(&tenant_id, &obs).unwrap();
        }

        assert_eq!(store.count(&tenant_id).unwrap(), 3);
    }

    #[test]
    fn test_cleanup_all() {
        let (store, _dir) = create_test_store();
        let tenant_id = TenantId::new("test-tenant");

        // Record 3 observations
        for _ in 0..3 {
            let obs = create_test_observation(&tenant_id, RequestId::new());
            store.record(&tenant_id, &obs).unwrap();
        }

        assert_eq!(store.count(&tenant_id).unwrap(), 3);

        // Cleanup all
        let deleted = store.cleanup_all(&tenant_id).unwrap();
        assert_eq!(deleted, 3);
        assert_eq!(store.count(&tenant_id).unwrap(), 0);
    }

    #[test]
    fn test_get_stats() {
        let (store, _dir) = create_test_store();
        let tenant_id = TenantId::new("test-tenant");

        // Record observations
        for _ in 0..3 {
            let obs = create_test_observation(&tenant_id, RequestId::new());
            store.record(&tenant_id, &obs).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(10));
        }

        let stats = store.get_stats(&tenant_id).unwrap();
        assert_eq!(stats.count, 3);
        assert!(stats.total_size_bytes > 0);
        assert!(stats.oldest_timestamp.is_some());
        assert!(stats.newest_timestamp.is_some());
    }
}
