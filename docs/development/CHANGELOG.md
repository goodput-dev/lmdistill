# Changelog

All notable changes to the LMDistill project will be documented in this file.

## [Unreleased]

### Architecture Change - Single Binary Design

**Major architectural change**: Consolidated into a single `lmdistill` binary with multiple operational modes.

### Added

#### Core Implementation
- ✅ Single `lmdistill` binary with mode-based operation
- ✅ CLI argument parsing with clap
- ✅ Process forking for single-machine deployment (`all-in-one` mode)
- ✅ Three operational modes:
  - `proxy` - HTTP server only
  - `worker` - Background processing only
  - `all-in-one` - Fork proxy + workers (single machine)
- ✅ Cluster management CLI commands
- ✅ Plugin management CLI commands

#### Modules
- ✅ **lmdistill-core** (v0.1.0)
  - Core types (Request, Response, Tenant, Cluster)
  - Error handling
  - OpenAI-compatible API types

- ✅ **lmdistill-storage** (v0.1.0)
  - Sled-based storage backend
  - MetadataStore for tenants and clusters
  - ObservationStore for request/response logging
  - Pluggable storage backend trait

- ✅ **lmdistill-router** (v0.1.0)
  - EmbeddingService with fastembed-rs integration
  - Semantic router with cosine similarity
  - Per-tenant LRU caching
  - Multi-tier routing strategy

- ✅ **lmdistill-plugin** (v0.1.0)
  - Rhai-based plugin system
  - Sandboxed script execution
  - 7 hook types (pre_route, post_route, etc.)
  - Timeout enforcement and metrics

- ✅ **lmdistill-worker** (v0.1.0)
  - Worker stubs for:
    - Clustering (HDBSCAN)
    - Judge (LLM-as-Judge)
    - Fine-tuning orchestrator
    - Snapshot exporter

- ✅ **lmdistill-proxy** (v0.1.0)
  - Main binary implementation
  - Actix-web HTTP server
  - OpenAI-compatible endpoints
  - Provider adapters (OpenAI)
  - Mode implementations (proxy, worker, all-in-one)

#### Features
- ✅ Local embeddings via fastembed (no API calls)
- ✅ OpenAI provider adapter with async-trait
- ✅ Graceful shutdown with SIGTERM/SIGKILL cascade
- ✅ Multi-process coordination for single-machine
- ✅ Distributed deployment support
- ✅ Prometheus metrics scaffolding
- ✅ Structured logging with tracing

#### Documentation
- ✅ IMPLEMENTATION.md - Complete implementation guide
- ✅ ARCHITECTURE_NOTES.md - Single binary design rationale
- ✅ USAGE.md - Comprehensive usage guide
- ✅ Updated README.md with new architecture
- ✅ Config examples for different modes

### TODO (Upcoming)

#### High Priority
- [ ] NNG message bus integration for worker coordination
- [ ] usearch ANN index integration for fast routing
- [ ] Pattern-based routing (fast path before embeddings)
- [ ] Configuration file loading (YAML)
- [ ] Clustering worker implementation (HDBSCAN)
- [ ] Judge worker implementation (LLM-as-Judge)

#### Medium Priority
- [ ] Fine-tuning orchestrator implementation
- [ ] Snapshot exporter implementation
- [ ] Plugin helper functions (LiteLLM, TensorZero)
- [ ] Complete cluster management commands
- [ ] Complete plugin management commands
- [ ] Tenant initialization and management
- [ ] Cost tracking and reporting

#### Low Priority
- [ ] Unit tests for all modules
- [ ] Integration tests
- [ ] End-to-end tests
- [ ] Benchmarks
- [ ] Docker images
- [ ] Kubernetes manifests
- [ ] Helm charts

### Breaking Changes

- **Binary rename**: `lmdistill-proxy` → `lmdistill`
- **New CLI**: All commands now go through subcommands
- **Mode requirement**: Must specify `proxy`, `worker`, or `all-in-one` mode

### Migration Guide

#### From Previous Version (if existed)

Old:
```bash
lmdistill-proxy
```

New:
```bash
# For single machine
lmdistill all-in-one

# For distributed
lmdistill proxy --bind 0.0.0.0:8000
lmdistill worker --worker-type all
```

## [0.1.0] - 2024-10-10

### Initial Implementation

First working implementation of the LMDistill transparent proxy system with:
- Core data structures
- Storage layer
- Semantic routing
- Plugin system
- HTTP server
- Multiple operational modes

Total: ~2,000 lines of Rust code across 28 files

### Contributors

- Initial implementation: [Your Name]
