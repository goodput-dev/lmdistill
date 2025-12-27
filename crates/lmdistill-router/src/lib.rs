pub mod embeddings;
pub mod router;
pub mod cache;

pub use embeddings::{EmbeddingService, CacheStats};
pub use router::{SemanticRouter, RoutingPattern, RoutingDecision};
pub use cache::EmbeddingCache;
