use crate::embeddings::EmbeddingService;
use dashmap::DashMap;
use lmdistill_core::{ChatMessage, ChatRequest, Cluster, Error, Result, RoutingStrategy, TenantId};
use lmdistill_storage::MetadataStore;
use parking_lot::RwLock;
use regex::Regex;
use std::sync::Arc;
use usearch::{Index, IndexOptions, MetricKind, ScalarKind};

/// Embedding dimension for all-MiniLM-L6-v2
const EMBEDDING_DIM: usize = 384;

/// Routing pattern for fast-path matching
#[derive(Debug, Clone)]
pub struct RoutingPattern {
    pub name: String,
    pub regex: Regex,
    pub model: String,
    /// Priority (higher = checked first)
    pub priority: i32,
}

/// Routing decision with metadata
#[derive(Debug, Clone)]
pub struct RoutingDecision {
    pub model: String,
    pub strategy: RoutingStrategy,
    pub confidence: Option<f32>,
    pub cluster_id: Option<String>,
}

/// Cluster index entry for usearch
struct ClusterIndexEntry {
    index: Index,
    cluster_ids: Vec<String>,
}

/// Semantic router for intelligent model selection
pub struct SemanticRouter {
    embeddings: Arc<EmbeddingService>,
    metadata_store: Arc<MetadataStore>,
    /// Per-tenant usearch indexes for fast ANN search
    indexes: DashMap<TenantId, ClusterIndexEntry>,
    /// Pattern-based routing (fast path)
    patterns: Arc<RwLock<Vec<RoutingPattern>>>,
    /// Default similarity threshold
    default_similarity_threshold: f32,
    /// Per-tenant similarity thresholds
    tenant_thresholds: DashMap<TenantId, f32>,
}

impl SemanticRouter {
    pub fn new(embeddings: Arc<EmbeddingService>, metadata_store: Arc<MetadataStore>) -> Self {
        Self {
            embeddings,
            metadata_store,
            indexes: DashMap::new(),
            patterns: Arc::new(RwLock::new(Vec::new())),
            default_similarity_threshold: 0.85,
            tenant_thresholds: DashMap::new(),
        }
    }

    /// Create router with custom default threshold
    pub fn with_threshold(mut self, threshold: f32) -> Self {
        self.default_similarity_threshold = threshold;
        self
    }

    /// Set similarity threshold for a specific tenant
    pub fn set_tenant_threshold(&self, tenant_id: &TenantId, threshold: f32) {
        self.tenant_thresholds.insert(tenant_id.clone(), threshold);
    }

    /// Get similarity threshold for a tenant
    fn get_threshold(&self, tenant_id: &TenantId) -> f32 {
        self.tenant_thresholds
            .get(tenant_id)
            .map(|v| *v)
            .unwrap_or(self.default_similarity_threshold)
    }

    /// Add routing patterns for fast-path matching
    pub fn add_patterns(&self, patterns: Vec<(String, String, String)>) -> Result<()> {
        self.add_patterns_with_priority(
            patterns.into_iter().map(|(n, p, m)| (n, p, m, 0)).collect(),
        )
    }

    /// Add routing patterns with priority (higher priority = checked first)
    pub fn add_patterns_with_priority(
        &self,
        patterns: Vec<(String, String, String, i32)>,
    ) -> Result<()> {
        let mut compiled_patterns = Vec::new();

        for (name, pattern_str, model, priority) in patterns {
            match Regex::new(&pattern_str) {
                Ok(regex) => {
                    tracing::info!(
                        "Compiled pattern '{}' (priority {}): {} -> {}",
                        name,
                        priority,
                        pattern_str,
                        model
                    );
                    compiled_patterns.push(RoutingPattern {
                        name,
                        regex,
                        model,
                        priority,
                    });
                }
                Err(e) => {
                    tracing::error!("Failed to compile pattern '{}': {}", name, e);
                    return Err(Error::RoutingError(format!(
                        "Invalid regex pattern '{}': {}",
                        name, e
                    )));
                }
            }
        }

        // Sort by priority (descending)
        compiled_patterns.sort_by(|a, b| b.priority.cmp(&a.priority));

        *self.patterns.write() = compiled_patterns;
        Ok(())
    }

    /// Clear all patterns
    pub fn clear_patterns(&self) {
        self.patterns.write().clear();
    }

    /// Select model for a request
    pub async fn select_model(
        &self,
        tenant_id: &TenantId,
        request: &ChatRequest,
    ) -> Result<RoutingDecision> {
        // Extract prompt from messages
        let prompt = self.extract_prompt(&request.messages);

        // Layer 1: Check for user-provided cluster hint (from request user field)
        if let Some(ref user_hint) = request.user {
            if user_hint.starts_with("cluster:") {
                let cluster_id = &user_hint[8..];
                if let Some(cluster) = self.metadata_store.get_cluster(tenant_id, cluster_id)? {
                    return Ok(RoutingDecision {
                        model: cluster.recommended_model.clone(),
                        strategy: RoutingStrategy::UserHint,
                        confidence: Some(1.0),
                        cluster_id: Some(cluster_id.to_string()),
                    });
                }
            }
        }

        // Layer 2: Pattern matching (fast path)
        if let Some(decision) = self.pattern_route(&prompt) {
            return Ok(decision);
        }

        // Layer 3: Embedding-based semantic routing
        if let Some(decision) = self.semantic_route(tenant_id, &prompt).await? {
            return Ok(decision);
        }

        // Layer 4: Fallback to requested model
        Ok(RoutingDecision {
            model: request.model.clone(),
            strategy: RoutingStrategy::Fallback,
            confidence: None,
            cluster_id: None,
        })
    }

    /// Semantic routing using embeddings and usearch
    async fn semantic_route(
        &self,
        tenant_id: &TenantId,
        prompt: &str,
    ) -> Result<Option<RoutingDecision>> {
        // Get embedding for prompt
        let embedding = self.embeddings.embed(tenant_id, prompt)?;

        // Get clusters for tenant
        let clusters = self.metadata_store.list_clusters(tenant_id)?;
        if clusters.is_empty() {
            return Ok(None);
        }

        // Try usearch index first (fast ANN), fall back to linear scan
        let (cluster, similarity) = if let Some(entry) = self.indexes.get(tenant_id) {
            // Use usearch for fast nearest neighbor search
            self.find_nearest_cluster_usearch(&entry, &embedding, &clusters)?
        } else {
            // Fall back to linear scan
            match self.find_nearest_cluster_linear(&embedding, &clusters)? {
                Some(result) => result,
                None => return Ok(None),
            }
        };

        let threshold = self.get_threshold(tenant_id);
        if similarity >= threshold {
            return Ok(Some(RoutingDecision {
                model: cluster.recommended_model.clone(),
                strategy: RoutingStrategy::Embedding,
                confidence: Some(similarity),
                cluster_id: Some(cluster.id.clone()),
            }));
        }

        Ok(None)
    }

    /// Find nearest cluster using usearch ANN index
    fn find_nearest_cluster_usearch(
        &self,
        entry: &ClusterIndexEntry,
        embedding: &[f32],
        clusters: &[Cluster],
    ) -> Result<(Cluster, f32)> {
        // Search for nearest neighbor
        let results = entry
            .index
            .search(embedding, 1)
            .map_err(|e| Error::RoutingError(format!("usearch search failed: {}", e)))?;

        if results.keys.is_empty() {
            return Err(Error::RoutingError(
                "No clusters found in index".to_string(),
            ));
        }

        let cluster_idx = results.keys[0] as usize;
        let distance = results.distances[0];

        // Convert cosine distance to similarity (usearch uses distance, not similarity)
        let similarity = 1.0 - distance;

        if cluster_idx >= entry.cluster_ids.len() {
            return Err(Error::RoutingError(
                "Invalid cluster index from usearch".to_string(),
            ));
        }

        let cluster_id = &entry.cluster_ids[cluster_idx];
        let cluster = clusters
            .iter()
            .find(|c| &c.id == cluster_id)
            .ok_or_else(|| Error::ClusterNotFound(cluster_id.clone()))?;

        Ok((cluster.clone(), similarity))
    }

    /// Find nearest cluster using linear scan (fallback when no index)
    fn find_nearest_cluster_linear(
        &self,
        embedding: &[f32],
        clusters: &[Cluster],
    ) -> Result<Option<(Cluster, f32)>> {
        let mut best_match: Option<(Cluster, f32)> = None;

        for cluster in clusters {
            if let Some(centroid) = &cluster.centroid_embedding {
                let similarity = cosine_similarity(embedding, centroid);

                match &best_match {
                    None => best_match = Some((cluster.clone(), similarity)),
                    Some((_, best_sim)) if similarity > *best_sim => {
                        best_match = Some((cluster.clone(), similarity));
                    }
                    _ => {}
                }
            }
        }

        Ok(best_match)
    }

    /// Extract prompt text from messages
    fn extract_prompt(&self, messages: &[ChatMessage]) -> String {
        messages
            .iter()
            .map(|m| m.content_text())
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Build and update usearch index for a tenant's clusters
    pub fn update_cluster_index(&self, tenant_id: &TenantId, clusters: Vec<Cluster>) -> Result<()> {
        // First, save clusters to metadata store
        for cluster in &clusters {
            self.metadata_store.set_cluster(tenant_id, cluster)?;
        }

        // Build usearch index from cluster centroids
        let clusters_with_centroids: Vec<_> = clusters
            .iter()
            .filter(|c| c.centroid_embedding.is_some())
            .collect();

        if clusters_with_centroids.is_empty() {
            tracing::warn!("No clusters with centroids for tenant {}", tenant_id);
            return Ok(());
        }

        // Create new usearch index
        let options = IndexOptions {
            dimensions: EMBEDDING_DIM,
            metric: MetricKind::Cos,
            quantization: ScalarKind::F32,
            ..Default::default()
        };

        let index = Index::new(&options)
            .map_err(|e| Error::RoutingError(format!("Failed to create usearch index: {}", e)))?;

        // Reserve capacity
        index
            .reserve(clusters_with_centroids.len())
            .map_err(|e| Error::RoutingError(format!("Failed to reserve index capacity: {}", e)))?;

        // Add cluster centroids to index
        let mut cluster_ids = Vec::with_capacity(clusters_with_centroids.len());
        for (idx, cluster) in clusters_with_centroids.iter().enumerate() {
            let centroid = cluster.centroid_embedding.as_ref().unwrap();
            index.add(idx as u64, centroid).map_err(|e| {
                Error::RoutingError(format!("Failed to add cluster to index: {}", e))
            })?;
            cluster_ids.push(cluster.id.clone());
        }

        tracing::info!(
            "Built usearch index for tenant {} with {} clusters",
            tenant_id,
            cluster_ids.len()
        );

        // Store the index
        self.indexes
            .insert(tenant_id.clone(), ClusterIndexEntry { index, cluster_ids });

        Ok(())
    }

    /// Remove tenant's index
    pub fn remove_cluster_index(&self, tenant_id: &TenantId) {
        self.indexes.remove(tenant_id);
    }

    /// Check if tenant has an index
    pub fn has_index(&self, tenant_id: &TenantId) -> bool {
        self.indexes.contains_key(tenant_id)
    }

    /// Try to route based on pattern matching (fast path)
    fn pattern_route(&self, prompt: &str) -> Option<RoutingDecision> {
        let patterns = self.patterns.read();

        // Patterns are already sorted by priority (descending)
        for pattern in patterns.iter() {
            if pattern.regex.is_match(prompt) {
                tracing::debug!(
                    "Pattern match: '{}' (priority {}) -> model: {}",
                    pattern.name,
                    pattern.priority,
                    pattern.model
                );

                return Some(RoutingDecision {
                    model: pattern.model.clone(),
                    strategy: RoutingStrategy::Pattern,
                    confidence: Some(1.0), // Pattern matches are 100% confident
                    cluster_id: Some(pattern.name.clone()),
                });
            }
        }

        None
    }

    /// Get current pattern count
    pub fn pattern_count(&self) -> usize {
        self.patterns.read().len()
    }
}

/// Compute cosine similarity between two vectors
fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let dot_product: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();

    if norm_a == 0.0 || norm_b == 0.0 {
        0.0
    } else {
        dot_product / (norm_a * norm_b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cosine_similarity() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![1.0, 0.0, 0.0];
        assert!((cosine_similarity(&a, &b) - 1.0).abs() < 0.0001);

        let c = vec![0.0, 1.0, 0.0];
        assert!((cosine_similarity(&a, &c) - 0.0).abs() < 0.0001);

        let d = vec![-1.0, 0.0, 0.0];
        assert!((cosine_similarity(&a, &d) - (-1.0)).abs() < 0.0001);
    }
}
