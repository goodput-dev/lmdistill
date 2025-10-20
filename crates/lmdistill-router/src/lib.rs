pub mod embeddings;
pub mod router;
pub mod cache;

pub use embeddings::EmbeddingService;
pub use router::{SemanticRouter, RoutingPattern};
pub use cache::EmbeddingCache;
