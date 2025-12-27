# Crate Structure

LMDistill is organized as a Cargo workspace with multiple crates for separation of concerns.

## Workspace Overview

```
lmdistill-rs/
├── Cargo.toml              # Workspace configuration
├── crates/
│   ├── lmdistill-core/     # Shared types and utilities
│   ├── lmdistill-storage/  # Persistence layer
│   ├── lmdistill-router/   # Routing and embeddings
│   ├── lmdistill-plugin/   # Plugin system
│   ├── lmdistill-worker/   # Background workers
│   └── lmdistill-proxy/    # HTTP server (main binary)
```

## Dependency Graph

```
                    ┌─────────────────┐
                    │  lmdistill-proxy │  (binary)
                    └────────┬────────┘
                             │
        ┌────────────────────┼────────────────────┐
        │                    │                    │
        ▼                    ▼                    ▼
┌───────────────┐   ┌───────────────┐   ┌───────────────┐
│lmdistill-worker│   │lmdistill-router│   │lmdistill-plugin│
└───────┬───────┘   └───────┬───────┘   └───────┬───────┘
        │                    │                    │
        └────────────────────┼────────────────────┘
                             │
                    ┌────────▼────────┐
                    │lmdistill-storage│
                    └────────┬────────┘
                             │
                    ┌────────▼────────┐
                    │ lmdistill-core  │
                    └─────────────────┘
```

## Crate Details

### lmdistill-core

**Purpose:** Shared types, traits, and utilities used across all crates.

**Key Types:**

```rust
// Identifiers
pub struct TenantId(pub String);
pub struct RequestId(pub String);

// Request/Response
pub struct ChatRequest { ... }
pub struct ChatResponse { ... }
pub struct ChatMessage { ... }

// Configuration
pub struct TenantConfig { ... }
pub enum TenantMode { Observation, Analysis, ABTesting, Production }
pub enum RedactionPolicy { None, Hash, Remove }
pub enum RoutingStrategy { Pattern, Embedding, Fallback, Bypass }

// Errors
pub enum Error { ... }
```

**Dependencies:** Minimal (serde, chrono, uuid)

---

### lmdistill-storage

**Purpose:** Persistence layer using sled embedded database.

**Key Components:**

```rust
// Metadata storage
pub struct MetadataStore {
    db: sled::Db,
}

impl MetadataStore {
    pub fn get_tenant(&self, id: &TenantId) -> Result<Option<TenantConfig>>;
    pub fn save_tenant(&self, config: &TenantConfig) -> Result<()>;
    pub fn list_clusters(&self, tenant: &TenantId) -> Result<Vec<Cluster>>;
    pub fn save_cluster(&self, cluster: &Cluster) -> Result<()>;
}

// Observation storage
pub struct ObservationStore {
    db: sled::Db,
}

impl ObservationStore {
    pub fn record(&self, obs: &ObservationEnvelope) -> Result<()>;
    pub fn get_recent(&self, tenant: &TenantId, limit: usize) -> Result<Vec<ObservationEnvelope>>;
    pub fn get_by_time_range(&self, tenant: &TenantId, start: DateTime, end: DateTime) -> Result<Vec<ObservationEnvelope>>;
    pub fn cleanup_before(&self, tenant: &TenantId, before: DateTime) -> Result<usize>;
}
```

**Dependencies:** sled, rkyv (zero-copy serialization)

---

### lmdistill-router

**Purpose:** Semantic routing using embeddings and pattern matching.

**Key Components:**

```rust
// Embedding service
pub struct EmbeddingService {
    model: TextEmbedding,
    cache: EmbeddingCache,
}

impl EmbeddingService {
    pub async fn embed(&self, text: &str) -> Result<Vec<f32>>;
    pub fn cache_stats(&self) -> CacheStats;
}

// Router
pub struct Router {
    indexes: HashMap<TenantId, Arc<Index>>,  // usearch
    patterns: HashMap<TenantId, Vec<RoutingPattern>>,
}

impl Router {
    pub fn route(&self, tenant: &TenantId, embedding: &[f32]) -> RoutingDecision;
    pub fn update_cluster_index(&self, tenant: &TenantId, clusters: Vec<Cluster>) -> Result<()>;
}
```

**Dependencies:** fastembed, usearch

---

### lmdistill-plugin

**Purpose:** Rhai-based plugin system for extensibility.

**Key Components:**

```rust
// Plugin engine
pub struct PluginEngine {
    engine: rhai::Engine,
    scripts: HashMap<String, Arc<AST>>,
    hooks: HashMap<HookType, Vec<String>>,
}

impl PluginEngine {
    pub fn register_plugin(&self, name: &str, hook: HookType, script: &str) -> Result<()>;
    pub fn execute_hook(&self, hook: HookType, ctx: PluginContext) -> Result<Option<HookResult>>;
    pub fn reload_by_name(&self, name: &str) -> Result<()>;
}

// Hook types
pub enum HookType {
    PreRoute,
    PostRoute,
    ModelSwitchPolicy,
    JudgeOverride,
    SyntheticGenerator,
    SyntheticGuard,
    SanitizeOverride,
}

// Built-in helpers
pub mod helpers {
    pub mod http;      // HTTP client for whitelisted endpoints
    pub mod litellm;   // LiteLLM pricing integration
    pub mod tensorzero; // TensorZero adapter
    pub mod observability; // Langfuse/HoneyHive
}
```

**Dependencies:** rhai, reqwest

---

### lmdistill-worker

**Purpose:** Background processing workers for async tasks.

**Key Components:**

```rust
// Clustering worker
pub struct ClusteringWorker {
    metadata_store: Arc<MetadataStore>,
    observation_store: Arc<ObservationStore>,
    embedding_service: Arc<EmbeddingService>,
}

impl ClusteringWorker {
    pub async fn process_job(&self, tenant: TenantId) -> Result<()>;
}

// Judge worker
pub struct JudgeWorker { ... }

impl JudgeWorker {
    pub async fn evaluate(&self, tenant: TenantId, samples: Vec<Observation>) -> Result<JudgeReport>;
}

// Fine-tuning worker
pub struct FineTuningWorker { ... }

impl FineTuningWorker {
    pub async fn create_job(&self, tenant: TenantId, cluster: String) -> Result<FineTuningJob>;
    pub async fn check_status(&self, job_id: &str) -> Result<JobStatus>;
}

// Orchestrator
pub struct WorkerOrchestrator {
    workers: Vec<WorkerHandle>,
    bus: MessageBus,
}
```

**Dependencies:** async-nng (message bus), hdbscan

---

### lmdistill-proxy

**Purpose:** HTTP server and main binary entry point.

**Key Components:**

```rust
// Main entry point
fn main() {
    match cli.command {
        Command::Proxy { bind } => run_proxy(bind),
        Command::Worker { worker_type, proxy } => run_worker(worker_type, proxy),
        Command::AllInOne { bind, num_workers } => run_all_in_one(bind, num_workers),
        Command::Cluster { subcommand } => handle_cluster_command(subcommand),
        Command::Plugin { subcommand } => handle_plugin_command(subcommand),
    }
}

// HTTP handlers
pub mod handlers {
    pub async fn chat_completions(req: ChatRequest, state: AppState) -> HttpResponse;
    pub async fn list_models(state: AppState) -> HttpResponse;
    pub async fn health() -> HttpResponse;
    pub async fn metrics() -> HttpResponse;
}

// Management handlers
pub mod management_handlers {
    pub async fn list_tenants(state: AppState) -> HttpResponse;
    pub async fn list_clusters(query: TenantQuery, state: AppState) -> HttpResponse;
    pub async fn trigger_clustering(body: TriggerRequest, state: AppState) -> HttpResponse;
}

// Provider abstraction
pub mod providers {
    pub trait Provider { ... }
    pub struct OpenAIProvider { ... }
    pub struct AnthropicProvider { ... }
    pub struct GoogleProvider { ... }
    pub struct AzureProvider { ... }
    pub struct BedrockProvider { ... }
}
```

**Dependencies:** actix-web, clap (CLI)

## Test Organization

Each crate has its own tests:

```
crates/lmdistill-core/src/
├── lib.rs
├── types.rs
└── types_test.rs

crates/lmdistill-storage/src/
├── lib.rs
├── observations.rs
└── tests/           # Integration tests
```

Run all tests:

```bash
cargo test --all
```

Run specific crate tests:

```bash
cargo test -p lmdistill-storage
```

## Feature Flags

```toml
# Cargo.toml
[features]
default = ["openai", "anthropic"]
openai = []
anthropic = []
google = []
azure = []
bedrock = []
all-providers = ["openai", "anthropic", "google", "azure", "bedrock"]
```

## Adding a New Crate

1. Create directory: `crates/lmdistill-newcrate/`
2. Add `Cargo.toml` with workspace references
3. Add to workspace `Cargo.toml`
4. Update dependencies in consuming crates

```toml
# New crate Cargo.toml
[package]
name = "lmdistill-newcrate"
version.workspace = true
edition.workspace = true

[dependencies]
lmdistill-core = { path = "../lmdistill-core" }
serde.workspace = true
```

## Next Steps

- [System Design](system-design.md): Architecture overview
- [Data Flow](data-flow.md): Request lifecycle
