use crate::cache::EmbeddingCache;
use dashmap::DashMap;
use fastembed::TextEmbedding;
use lmdistill_core::{Error, Result, TenantId};
use parking_lot::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Maximum number of characters to process (approximately 512 tokens for MiniLM)
/// MiniLM uses ~4 chars per token on average
const MAX_INPUT_CHARS: usize = 2048;

/// Embedding service for generating text embeddings
pub struct EmbeddingService {
    model: Arc<RwLock<TextEmbedding>>,
    caches: Arc<DashMap<TenantId, EmbeddingCache>>,
    cache_size: usize,
    /// Cache hit counter
    cache_hits: AtomicU64,
    /// Cache miss counter
    cache_misses: AtomicU64,
}

impl EmbeddingService {
    pub fn new(cache_size: usize) -> Result<Self> {
        // Initialize fastembed with default model (all-MiniLM-L6-v2)
        let model = TextEmbedding::try_new(Default::default())
            .map_err(|e| Error::Internal(format!("Failed to initialize embedding model: {}", e)))?;

        Ok(Self {
            model: Arc::new(RwLock::new(model)),
            caches: Arc::new(DashMap::new()),
            cache_size,
            cache_hits: AtomicU64::new(0),
            cache_misses: AtomicU64::new(0),
        })
    }

    /// Truncate text to maximum input length for the model
    /// Handles UTF-8 safely and tries to break at word boundaries
    fn truncate_text(text: &str) -> String {
        if text.chars().count() <= MAX_INPUT_CHARS {
            return text.to_string();
        }

        // Find a safe byte position for truncation
        let mut last_whitespace_idx = 0;
        let mut byte_idx = 0;

        for (idx, c) in text.char_indices().take(MAX_INPUT_CHARS) {
            if c.is_whitespace() {
                last_whitespace_idx = idx;
            }
            byte_idx = idx + c.len_utf8();
        }

        // Prefer breaking at word boundary if it's not too far back
        if last_whitespace_idx > byte_idx / 2 {
            text[..last_whitespace_idx].to_string()
        } else {
            text[..byte_idx].to_string()
        }
    }

    /// Embed a single text string for a tenant
    pub fn embed(&self, tenant_id: &TenantId, text: &str) -> Result<Vec<f32>> {
        // Truncate long inputs to avoid model issues
        let truncated = Self::truncate_text(text);

        // Check cache first
        let cache = self
            .caches
            .entry(tenant_id.clone())
            .or_insert_with(|| EmbeddingCache::new(self.cache_size));

        if let Some(embedding) = cache.get(&truncated) {
            self.cache_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(embedding);
        }

        self.cache_misses.fetch_add(1, Ordering::Relaxed);

        // Generate embedding
        // fastembed 5 takes &mut self for embed()
        let mut model = self.model.write();
        let embeddings = model
            .embed(vec![truncated.clone()], None)
            .map_err(|e| Error::RoutingError(format!("Failed to generate embedding: {}", e)))?;

        let embedding = embeddings
            .into_iter()
            .next()
            .ok_or_else(|| Error::RoutingError("No embedding generated".to_string()))?;

        // Cache the result
        cache.insert(truncated, embedding.clone());

        Ok(embedding)
    }

    /// Embed a single text asynchronously (uses spawn_blocking to avoid blocking async runtime)
    pub async fn embed_async(&self, tenant_id: &TenantId, text: &str) -> Result<Vec<f32>> {
        let tenant_id = tenant_id.clone();
        let text = text.to_string();
        let service = self.clone_for_spawn();

        tokio::task::spawn_blocking(move || service.embed(&tenant_id, &text))
            .await
            .map_err(|e| Error::Internal(format!("Spawn blocking failed: {}", e)))?
    }

    /// Create a clone suitable for spawning (shares the model and caches)
    fn clone_for_spawn(&self) -> EmbeddingServiceHandle {
        EmbeddingServiceHandle {
            model: Arc::clone(&self.model),
            caches: Arc::clone(&self.caches),
            cache_size: self.cache_size,
        }
    }

    /// Embed a batch of texts for a tenant
    pub fn embed_batch(&self, tenant_id: &TenantId, texts: Vec<String>) -> Result<Vec<Vec<f32>>> {
        // Truncate all texts
        let truncated_texts: Vec<String> = texts.iter().map(|t| Self::truncate_text(t)).collect();

        // fastembed 5 takes &mut self for embed()
        let mut model = self.model.write();
        let embeddings = model
            .embed(truncated_texts.clone(), None)
            .map_err(|e| Error::RoutingError(format!("Failed to generate embeddings: {}", e)))?;

        // Cache all results
        let cache = self
            .caches
            .entry(tenant_id.clone())
            .or_insert_with(|| EmbeddingCache::new(self.cache_size));

        for (text, embedding) in truncated_texts.iter().zip(embeddings.iter()) {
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

    /// Get cache statistics
    pub fn cache_stats(&self) -> CacheStats {
        let hits = self.cache_hits.load(Ordering::Relaxed);
        let misses = self.cache_misses.load(Ordering::Relaxed);
        CacheStats {
            hits,
            misses,
            hit_rate: if hits + misses > 0 {
                hits as f64 / (hits + misses) as f64
            } else {
                0.0
            },
        }
    }

    /// Reset cache statistics
    pub fn reset_cache_stats(&self) {
        self.cache_hits.store(0, Ordering::Relaxed);
        self.cache_misses.store(0, Ordering::Relaxed);
    }
}

/// Handle for spawning embedding tasks (shares model and caches)
struct EmbeddingServiceHandle {
    model: Arc<RwLock<TextEmbedding>>,
    caches: Arc<DashMap<TenantId, EmbeddingCache>>,
    cache_size: usize,
}

impl EmbeddingServiceHandle {
    fn embed(&self, tenant_id: &TenantId, text: &str) -> Result<Vec<f32>> {
        // Truncate long inputs
        let truncated = EmbeddingService::truncate_text(text);

        // Check cache first
        let cache = self
            .caches
            .entry(tenant_id.clone())
            .or_insert_with(|| EmbeddingCache::new(self.cache_size));

        if let Some(embedding) = cache.get(&truncated) {
            return Ok(embedding);
        }

        // Generate embedding
        // fastembed 5 takes &mut self for embed()
        let mut model = self.model.write();
        let embeddings = model
            .embed(vec![truncated.clone()], None)
            .map_err(|e| Error::RoutingError(format!("Failed to generate embedding: {}", e)))?;

        let embedding = embeddings
            .into_iter()
            .next()
            .ok_or_else(|| Error::RoutingError("No embedding generated".to_string()))?;

        // Cache the result
        cache.insert(truncated, embedding.clone());

        Ok(embedding)
    }
}

/// Cache statistics
#[derive(Debug, Clone)]
pub struct CacheStats {
    /// Number of cache hits
    pub hits: u64,
    /// Number of cache misses
    pub misses: u64,
    /// Hit rate (0.0 - 1.0)
    pub hit_rate: f64,
}
