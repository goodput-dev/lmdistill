use lmdistill_core::{TenantId, Error, Result};
use fastembed::{TextEmbedding, InitOptions, EmbeddingModel};
use std::sync::Arc;
use parking_lot::RwLock;
use dashmap::DashMap;
use crate::cache::EmbeddingCache;

/// Embedding service for generating text embeddings
pub struct EmbeddingService {
    model: Arc<RwLock<TextEmbedding>>,
    caches: DashMap<TenantId, EmbeddingCache>,
    cache_size: usize,
}

impl EmbeddingService {
    pub fn new(cache_size: usize) -> Result<Self> {
        // Initialize fastembed with default model (all-MiniLM-L6-v2)
        let model = TextEmbedding::try_new(Default::default())
            .map_err(|e| Error::Internal(format!("Failed to initialize embedding model: {}", e)))?;

        Ok(Self {
            model: Arc::new(RwLock::new(model)),
            caches: DashMap::new(),
            cache_size,
        })
    }

    /// Embed a single text string for a tenant
    pub fn embed(&self, tenant_id: &TenantId, text: &str) -> Result<Vec<f32>> {
        // Check cache first
        let cache = self.caches
            .entry(tenant_id.clone())
            .or_insert_with(|| EmbeddingCache::new(self.cache_size));

        if let Some(embedding) = cache.get(text) {
            return Ok(embedding);
        }

        // Generate embedding
        let model = self.model.read();
        let embeddings = model
            .embed(vec![text.to_string()], None)
            .map_err(|e| Error::RoutingError(format!("Failed to generate embedding: {}", e)))?;

        let embedding = embeddings
            .into_iter()
            .next()
            .ok_or_else(|| Error::RoutingError("No embedding generated".to_string()))?;

        // Cache the result
        cache.insert(text.to_string(), embedding.clone());

        Ok(embedding)
    }

    /// Embed a batch of texts for a tenant
    pub fn embed_batch(&self, tenant_id: &TenantId, texts: Vec<String>) -> Result<Vec<Vec<f32>>> {
        let model = self.model.read();
        let embeddings = model
            .embed(texts.clone(), None)
            .map_err(|e| Error::RoutingError(format!("Failed to generate embeddings: {}", e)))?;

        // Cache all results
        let cache = self.caches
            .entry(tenant_id.clone())
            .or_insert_with(|| EmbeddingCache::new(self.cache_size));

        for (text, embedding) in texts.iter().zip(embeddings.iter()) {
            cache.insert(text.clone(), embedding.clone());
        }

        Ok(embeddings)
    }

    /// Get embedding dimension
    pub fn dimension(&self) -> usize {
        // all-MiniLM-L6-v2 has 384 dimensions
        384
    }

    /// Clear cache for a tenant
    pub fn clear_cache(&self, tenant_id: &TenantId) {
        self.caches.remove(tenant_id);
    }
}
