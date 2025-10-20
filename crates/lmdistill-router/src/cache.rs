use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::collections::hash_map::DefaultHasher;
use parking_lot::Mutex;

/// LRU cache for embeddings
pub struct EmbeddingCache {
    cache: Mutex<lru::LruCache<u64, Vec<f32>>>,
}

impl EmbeddingCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            cache: Mutex::new(lru::LruCache::new(
                std::num::NonZeroUsize::new(capacity).unwrap()
            )),
        }
    }

    pub fn get(&self, text: &str) -> Option<Vec<f32>> {
        let key = Self::hash_text(text);
        self.cache.lock().get(&key).cloned()
    }

    pub fn insert(&self, text: String, embedding: Vec<f32>) {
        let key = Self::hash_text(&text);
        self.cache.lock().put(key, embedding);
    }

    fn hash_text(text: &str) -> u64 {
        let mut hasher = DefaultHasher::new();
        text.hash(&mut hasher);
        hasher.finish()
    }
}
