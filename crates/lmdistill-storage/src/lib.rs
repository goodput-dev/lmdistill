pub mod backend;
pub mod metadata;
pub mod observations;

pub use backend::{SledBackend, StorageBackend};
pub use metadata::MetadataStore;
pub use observations::{ObservationStats, ObservationStore, PaginatedResult};

// Re-export Result for convenience
pub use lmdistill_core::Result;

/// Storage configuration
#[derive(Debug, Clone)]
pub struct StorageConfig {
    pub metadata_path: String,
    pub observations_path: String,
}

impl Default for StorageConfig {
    fn default() -> Self {
        Self {
            metadata_path: "data/metadata".to_string(),
            observations_path: "data/observations".to_string(),
        }
    }
}
