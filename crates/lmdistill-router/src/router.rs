use lmdistill_core::{
    TenantId, ChatRequest, ChatMessage, Cluster, RoutingStrategy, Error, Result,
};
use lmdistill_storage::MetadataStore;
use crate::embeddings::EmbeddingService;
use std::sync::Arc;
use dashmap::DashMap;
use usearch::Index;
use regex::Regex;
use parking_lot::RwLock;

/// Routing pattern for fast-path matching
#[derive(Debug, Clone)]
pub struct RoutingPattern {
    pub name: String,
    pub regex: Regex,
    pub model: String,
}

/// Routing decision with metadata
#[derive(Debug, Clone)]
pub struct RoutingDecision {
    pub model: String,
    pub strategy: RoutingStrategy,
    pub confidence: Option<f32>,
    pub cluster_id: Option<String>,
}

/// Semantic router for intelligent model selection
pub struct SemanticRouter {
    embeddings: Arc<EmbeddingService>,
    metadata_store: Arc<MetadataStore>,
    // Per-tenant usearch indexes (cluster_id -> centroid)
    indexes: DashMap<TenantId, Arc<Index>>,
    // Pattern-based routing (fast path)
    patterns: Arc<RwLock<Vec<RoutingPattern>>>,
    // Routing configuration
    similarity_threshold: f32,
}

impl SemanticRouter {
    pub fn new(
        embeddings: Arc<EmbeddingService>,
        metadata_store: Arc<MetadataStore>,
    ) -> Self {
        Self {
            embeddings,
            metadata_store,
            indexes: DashMap::new(),
            patterns: Arc::new(RwLock::new(Vec::new())),
            similarity_threshold: 0.85,
        }
    }

    /// Add routing patterns for fast-path matching
    pub fn add_patterns(&self, patterns: Vec<(String, String, String)>) -> Result<()> {
        let mut compiled_patterns = Vec::new();

        for (name, pattern_str, model) in patterns {
            match Regex::new(&pattern_str) {
                Ok(regex) => {
                    tracing::info!("Compiled pattern '{}': {} -> {}", name, pattern_str, model);
                    compiled_patterns.push(RoutingPattern {
                        name,
                        regex,
                        model,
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

        *self.patterns.write() = compiled_patterns;
        Ok(())
    }

    /// Select model for a request
    pub async fn select_model(
        &self,
        tenant_id: &TenantId,
        request: &ChatRequest,
    ) -> Result<RoutingDecision> {
        // Extract prompt from messages
        let prompt = self.extract_prompt(&request.messages);

        // Layer 1: Check for user-provided cluster hint
        // (Would check headers in real implementation)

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

        // Get or create usearch index for tenant
        let clusters = self.metadata_store.list_clusters(tenant_id)?;
        if clusters.is_empty() {
            return Ok(None);
        }

        // Find nearest cluster
        if let Some((cluster, similarity)) = self.find_nearest_cluster(tenant_id, &embedding, &clusters)? {
            if similarity >= self.similarity_threshold {
                return Ok(Some(RoutingDecision {
                    model: cluster.recommended_model.clone(),
                    strategy: RoutingStrategy::Embedding,
                    confidence: Some(similarity),
                    cluster_id: Some(cluster.id.clone()),
                }));
            }
        }

        Ok(None)
    }

    /// Find nearest cluster using cosine similarity
    fn find_nearest_cluster(
        &self,
        tenant_id: &TenantId,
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
            .map(|m| m.content.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Update cluster index for a tenant
    pub fn update_cluster_index(&self, tenant_id: &TenantId, clusters: Vec<Cluster>) -> Result<()> {
        // Build new index with cluster centroids
        // This would use usearch::Index in production
        // For now, we just store clusters in metadata
        for cluster in clusters {
            self.metadata_store.set_cluster(tenant_id, &cluster)?;
        }
        Ok(())
    }

    /// Try to route based on pattern matching (fast path)
    fn pattern_route(&self, prompt: &str) -> Option<RoutingDecision> {
        let patterns = self.patterns.read();

        for pattern in patterns.iter() {
            if pattern.regex.is_match(prompt) {
                tracing::debug!(
                    "Pattern match: '{}' -> model: {}",
                    pattern.name,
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
