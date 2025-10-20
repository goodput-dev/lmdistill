# LMDistill Rust Implementation

This document describes the Rust implementation of the LMDistill transparent proxy system.

## Architecture Overview

The implementation follows the design specified in `docs/ARCHITECTURE.md` and `docs/RHAI_PLUGIN_DESIGN.md`, with the following components:

### Core Crates

1. **lmdistill-core** - Core types and error handling
   - Request/Response types (OpenAI-compatible)
   - Tenant and cluster data structures
   - Common error types

2. **lmdistill-storage** - Storage layer with sled backend
   - MetadataStore: Tenant configs and cluster information
   - ObservationStore: Request/response observations
   - Pluggable storage backend trait

3. **lmdistill-router** - Semantic routing with embeddings
   - EmbeddingService: fastembed-rs integration
   - SemanticRouter: Multi-tier routing strategy
   - LRU caching for embeddings

4. **lmdistill-plugin** - Rhai plugin system
   - Sandboxed script execution
   - Hook system for extensibility
   - Metrics collection
   - Integration points for LiteLLM, TensorZero, Langfuse

5. **lmdistill-worker** - Background workers
   - Clustering worker (HDBSCAN)
   - Judge worker (LLM-as-Judge)
   - Fine-tuning orchestrator
   - Snapshot exporter

6. **lmdistill-proxy** - HTTP server (main binary)
   - Actix-web HTTP server
   - OpenAI-compatible endpoints
   - Provider adapters
   - Request orchestration

## Current Status

### Implemented ✅

- [x] Project structure and Cargo workspace
- [x] Core data types (Request, Response, Tenant, Cluster)
- [x] Storage layer with sled backend
- [x] Embedding service with fastembed-rs
- [x] Semantic router with similarity matching
- [x] Rhai plugin system with hooks
- [x] Provider adapters (OpenAI)
- [x] HTTP server with Actix-web
- [x] Request handler and routing logic

### TODO 🚧

- [ ] usearch integration for ANN clustering
- [ ] Pattern-based routing (fast path)
- [ ] Background worker implementation
  - [ ] NNG messaging setup
  - [ ] Clustering worker (HDBSCAN)
  - [ ] Judge worker (LLM evaluation)
  - [ ] Fine-tuning orchestrator
- [ ] Plugin helpers
  - [ ] LiteLLM pricing integration
  - [ ] TensorZero adapter
  - [ ] Langfuse/HoneyHive adapters
  - [ ] HTTP client for whitelisted endpoints
- [ ] Metrics and logging
  - [ ] Prometheus metrics export
  - [ ] Structured logging with tracing
  - [ ] Cost tracking
- [ ] Configuration management
  - [ ] YAML config loading
  - [ ] Environment variable support
  - [ ] Hot reload
- [ ] CLI tools
  - [ ] lmdctl for cluster management
  - [ ] Plugin management commands
- [ ] Tests
  - [ ] Unit tests for core components
  - [ ] Integration tests
  - [ ] End-to-end tests

## Binary Architecture

### Single Binary, Multiple Modes

LMDistill uses a **single binary** (`lmdistill`) that can run in different operational modes:

1. **`proxy`** - HTTP server only
2. **`worker`** - Background processing only (clustering, judge, fine-tuning, snapshots)
3. **`all-in-one`** - Forks multiple processes for single-machine deployment
4. **`cluster`** - Cluster management CLI
5. **`plugin`** - Plugin management CLI

### Process Architecture

```
┌─────────────────────────────────────────────────────────┐
│  Single Machine (all-in-one mode)                       │
│                                                          │
│  Master Process (PID 1234)                              │
│  ├─ Proxy Process (PID 1235)                            │
│  │  └─ HTTP Server :8000                                │
│  ├─ Worker 0 (PID 1236) - Clustering                    │
│  ├─ Worker 1 (PID 1237) - Judge                         │
│  ├─ Worker 2 (PID 1238) - Fine-tuning                   │
│  └─ Worker 3 (PID 1239) - Snapshots                     │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│  Distributed (separate processes)                        │
│                                                          │
│  Machine 1: lmdistill proxy --bind 0.0.0.0:8000         │
│  Machine 2: lmdistill worker --worker-type cluster      │
│  Machine 3: lmdistill worker --worker-type judge        │
│  Machine 4: lmdistill worker --worker-type finetune     │
└─────────────────────────────────────────────────────────┘
```

## Building and Running

### Prerequisites

```bash
# Install Rust
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# Install system dependencies (for fastembed)
# On macOS:
brew install libomp

# On Ubuntu/Debian:
sudo apt-get install libopenblas-dev
```

### Build

```bash
# Build all crates
cargo build --release

# Binary will be at: ./target/release/lmdistill
```

### Run Modes

#### 1. All-in-One Mode (Single Machine)

Recommended for development and small deployments:

```bash
export OPENAI_API_KEY=sk-...
export RUST_LOG=info

# Fork proxy + 4 worker processes
./target/release/lmdistill all-in-one --bind 127.0.0.1:8000 --num-workers 4
```

#### 2. Proxy Mode (Distributed)

Run only the HTTP server:

```bash
./target/release/lmdistill proxy --bind 0.0.0.0:8000
```

#### 3. Worker Mode (Distributed)

Run specific worker types:

```bash
# Clustering worker
./target/release/lmdistill worker --worker-type cluster --proxy 127.0.0.1:8000

# Judge worker
./target/release/lmdistill worker --worker-type judge --proxy 127.0.0.1:8000

# Fine-tuning orchestrator
./target/release/lmdistill worker --worker-type finetune --proxy 127.0.0.1:8000

# Snapshot exporter
./target/release/lmdistill worker --worker-type snapshot --proxy 127.0.0.1:8000

# All workers in one process
./target/release/lmdistill worker --worker-type all --proxy 127.0.0.1:8000
```

### CLI Commands

#### Cluster Management

```bash
# List clusters for a tenant
./target/release/lmdistill cluster list --tenant default

# Show cluster details
./target/release/lmdistill cluster show --tenant default --cluster sentiment

# Run clustering analysis
./target/release/lmdistill cluster analyze --tenant default

# Delete a cluster
./target/release/lmdistill cluster delete --tenant default --cluster old_cluster
```

#### Plugin Management

```bash
# List loaded plugins
./target/release/lmdistill plugin list

# Load a plugin
./target/release/lmdistill plugin load \
  --name pricing \
  --path plugins/litellm_pricing.rhai \
  --hook model_switch_policy

# Hot reload a plugin
./target/release/lmdistill plugin reload --name pricing

# Unload a plugin
./target/release/lmdistill plugin unload --name pricing
```

### Test

```bash
# Test basic request
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-LMDistill-Tenant: default" \
  -d '{
    "model": "gpt-4",
    "messages": [
      {"role": "user", "content": "Hello!"}
    ]
  }'
```

### Process Management

#### All-in-One Mode

The master process handles graceful shutdown:

```bash
# Start
./target/release/lmdistill all-in-one

# Stop (CTRL+C)
# Master sends SIGTERM to all children
# After 5s timeout, sends SIGKILL if needed
```

#### Systemd Service

```ini
[Unit]
Description=LMDistill Proxy
After=network.target

[Service]
Type=simple
User=lmdistill
WorkingDirectory=/opt/lmdistill
ExecStart=/usr/local/bin/lmdistill all-in-one --bind 0.0.0.0:8000 --num-workers 4
Restart=on-failure
Environment="OPENAI_API_KEY=sk-..."
Environment="RUST_LOG=info"

[Install]
WantedBy=multi-user.target
```

## Design Decisions

### 1. Fastembed over OpenAI Embeddings

**Rationale:** Local embeddings via fastembed-rs provide:
- Low latency (8-12ms vs 150ms for API calls)
- No external dependencies
- Cost savings
- Privacy (data doesn't leave system)

**Trade-off:** Requires shipping ~400MB model weights

### 2. Sled for Metadata Storage

**Rationale:** Embedded key-value store with:
- Simple deployment (no external DB)
- Good performance for metadata
- ACID guarantees
- Easy replication via snapshots

**Trade-off:** Single-node by default (can add Raft later)

### 3. Rhai for Plugin System

**Rationale:**
- Rust-native scripting language
- Easy sandboxing
- Good performance
- Familiar syntax (JavaScript-like)

**Trade-off:** Smaller ecosystem than Lua or JavaScript

### 4. Actix-web for HTTP Server

**Rationale:**
- High performance
- Mature ecosystem
- Good async support
- OpenAPI/middleware support

**Alternative:** Could use Axum (more modern, less features)

## Next Steps

1. **Complete worker implementation** - Background clustering and evaluation
2. **Add usearch integration** - Fast ANN search for routing
3. **Implement plugin helpers** - LiteLLM, TensorZero integrations
4. **Add comprehensive tests** - Ensure reliability
5. **Performance optimization** - Profile and optimize hot paths
6. **Documentation** - API docs, deployment guide

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## References

- [Architecture Design](docs/ARCHITECTURE.md)
- [Rhai Plugin Design](docs/RHAI_PLUGIN_DESIGN.md)
- [Research Overview](docs/RESEARCH_OVERVIEW.md)
- [Pipeline Guide](docs/PIPELINE.md)
