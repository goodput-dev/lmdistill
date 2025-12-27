use lmdistill_storage::{MetadataStore, ObservationStore};
use lmdistill_router::{SemanticRouter, EmbeddingService};
use lmdistill_plugin::PluginEngine;
use std::sync::Arc;

/// Application state shared across handlers
pub struct AppState {
    pub metadata_store: Arc<MetadataStore>,
    pub observation_store: Arc<ObservationStore>,
    pub router: Arc<SemanticRouter>,
    #[allow(dead_code)]
    pub embeddings: Arc<EmbeddingService>,
    pub plugin_engine: Arc<PluginEngine>,
}

impl AppState {
    pub fn new(
        metadata_store: Arc<MetadataStore>,
        observation_store: Arc<ObservationStore>,
        router: Arc<SemanticRouter>,
        embeddings: Arc<EmbeddingService>,
        plugin_engine: Arc<PluginEngine>,
    ) -> Self {
        Self {
            metadata_store,
            observation_store,
            router,
            embeddings,
            plugin_engine,
        }
    }
}
