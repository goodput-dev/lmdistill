# LMDistill Architecture

This document describes the complete architecture of the LMDistill transparent proxy system.

## Table of Contents

1. [Overview](#overview)
2. [Design Principles](#design-principles)
3. [Core Components](#core-components)
4. [Data Flow](#data-flow)
5. [Storage Layer](#storage-layer)
6. [Operational Modes](#operational-modes)
7. [Deployment Architecture](#deployment-architecture)

---

## Overview

LMDistill is a transparent HTTP proxy that intercepts OpenAI API calls, analyzes traffic patterns, and intelligently routes requests to cost-optimized models while maintaining quality.

### Key Architecture Decisions

1. **Transparent Proxy** - No SDK changes, just base URL modification
2. **Rust Binary + Async Runtime** - Tokio + Actix/Axum for high concurrency
3. **Multi-Tenant Isolation** - Per-tenant auth, queues, caches, and indexes
4. **Local Embeddings + `usearch`** - `fastembed` + ANN for ≤15ms routing (≈3ms avg)
5. **Tiered Routing** - Pattern → embedding → fallback with confidence gating
6. **rkyv + Object Storage** - Zero-copy hot data, Parquet exports for cold storage
7. **Stateless Proxy Nodes** - State lives in sled/object store, scale horizontally

---

## Design Principles

### 1. Zero User Impact
- Requests forwarded immediately (no blocking)
- Analysis happens asynchronously
- Fallback to original models on uncertainty
- User can override with headers

### 2. Safety First
- Conservative routing (high confidence thresholds)
- A/B testing before full deployment
- Automatic rollback on quality degradation
- User control over optimization modes

### 3. Performance
- Local embeddings via `fastembed-rs` (no external API calls)
- `usearch` ANN indexes for <3ms similarity search
- Aggressive caching (per-tenant LRU)
- Pattern matching fast path

### 4. Observability
- All traffic logged
- Metrics on routing decisions
- Quality monitoring
- Cost tracking

---

## Core Components

### 1. HTTP Server (Actix-Web/Axum)

Compiled into a single Rust binary (Tokio runtime) that serves OpenAI-compatible endpoints.

```
┌─────────────────────────────────────────┐
│         HTTP Server                     │
│  ┌───────────────────────────────────┐  │
│  │  POST /v1/chat/completions        │  │
│  │  POST /v1/embeddings              │  │
│  │  GET  /v1/models                  │  │
│  └───────────────────────────────────┘  │
│                                         │
│  Features:                              │
│  • OpenAI-compatible API                │
│  • SSE streaming support                │
│  • Request validation                   │
│  • Multi-tenant auth & rate limits      │
│  • Error handling                       │
└─────────────────────────────────────────┘
```

**Endpoints:**
- `/v1/chat/completions` - Chat completions (main endpoint)
- `/v1/embeddings` - Embedding generation (passthrough)
- `/v1/models` - List available models
- `/health` - Health check
- `/metrics` - Prometheus metrics

---

### 2. Request Handler

Orchestrates the request lifecycle.

```rust
struct RequestHandler {
    router: SemanticRouter,
    providers: ProviderRegistry,      // OpenAI, Anthropic, etc.
    background_tx: NngBus<ObservationEnvelope>,
}

impl RequestHandler {
    async fn handle(&self, mut req: ChatRequest) -> ChatResponse {
        // 1. Select model (tenant aware)
        let target = self.router.select_model(&req).await;
        let provider = self.providers.resolve(&target)?;

        // 2. Forward to upstream provider (with tenant credentials)
        let response = provider.infer(&target, &mut req).await?;

        // 3. Log for background analysis (non-blocking)
        self.background_tx.send(ObservationEnvelope::new(req, &response))?;

        // 4. Return immediately
        response
    }
}
```

**Responsibilities:**
- Parse incoming requests
- Invoke semantic router (per-tenant context)
- Call configured upstream provider (OpenAI first, others via adapters)
- Enqueue background analysis over NNG mesh
- Handle errors, timeouts, and multi-tenant fallbacks

---

### 3. Semantic Router

Decides which model to use for each request using a tiered strategy: regex fast-path, embedding similarity via `fastembed-rs`, and tenant-scoped `usearch` vector indexes.

```
┌────────────────────────────────────────────┐
│         Semantic Router                    │
│                                            │
│  Input: ChatRequest (messages)             │
│  Output: ModelName (gpt-4, gpt-4o-mini-ft) │
│                                            │
│  Strategies (in order):                    │
│  1. User Hint Header                       │
│  2. Pattern Matching (~2ms)                │
│  3. Embedding Similarity (~3ms avg)        │
│  4. Fallback to Original                   │
└────────────────────────────────────────────┘
```

**Logic:**
```rust
impl SemanticRouter {
    async fn select_model(&self, req: &ChatRequest) -> String {
        // Layer 1: User-provided hint
        if let Some(cluster_id) = req.headers.get("X-LMDistill-Cluster") {
            if let Some(cluster) = self.get_cluster(cluster_id) {
                return cluster.optimized_model;
            }
        }

        // Layer 2: Check optimization mode
        let mode = req.headers
            .get("X-LMDistill-Mode")
            .unwrap_or("balanced");

        if mode == "fast" {
            return req.model.clone(); // Bypass
        }

        // Layer 3: Pattern matching (fast path)
        if let Some(cluster) = self.pattern_match(&req.messages) {
            return cluster.optimized_model;
        }

        if mode == "balanced" {
            return req.model.clone(); // Stop here
        }

        // Layer 4: Embedding similarity (slow path)
        if mode == "optimize" {
            let embedding = self.embed_cached(&req.messages).await;
            if let Some((cluster, score)) = self.find_nearest_cluster(embedding) {
                if score > 0.85 {
                    return cluster.optimized_model;
                }
            }
        }

        // Layer 5: Fallback
        req.model.clone()
    }
}
```

Under the hood:
- `fastembed-rs` provides tenant-scoped embedding pools (CPU/GPU) with LRU caches for reuse.
- `usearch` maintains per-tenant HNSW indexes for ultra-fast nearest-neighbour lookups; clustering is performed separately by background workers (HDBSCAN via Rust crates or external service) and results are pushed back into the index.
- Router state and thresholds are loaded from sled (metadata) and hot-reloaded when tenants update configuration.

---

### 4. Traffic Analyzer & Background Orchestrator

Runs out-of-band, coordinating tenant-specific background work over an `nng` mesh.

```
┌──────────────────────────────────────────────┐
│   Background Orchestrator + Workers          │
│                                              │
│  1. Receive observation envelope (nng BUS)   │
│  2. Sanitize (PII redaction/hashing per policy) │
│  3. Persist to rkyv segment (per tenant)     │
│  4. Enqueue sled job manifest                │
│  5. Issue SURVEY for available workers       │
│  6. Selected worker processes + ACK          │
│       ├─ Cluster updater (HDBSCAN → usearch) │
│       ├─ Judge evaluator                     │
│       ├─ Snapshot exporter (rkyv → object)   │
│       ├─ Fine-tune manager                   │
│       └─ Synthetic data builder (teacher-guided augmentation) │
└──────────────────────────────────────────────┘
```

**Data collected (per tenant, rkyv serialized; sanitized variant used for analytics unless policy allows raw):**
- Timestamp, trace/request IDs, latency, cost
- Prompt/response payloads (sanitized per tenant policy; raw kept separately if permitted)
- Requested model, actual model, provider alias
- Routing strategy, similarity score, mode
- Judge verdicts and A/B outcomes
- Tenant metadata (cluster id, config revision, redaction mode)

---

### 5. Clustering Engine

Discovers semantic patterns in traffic using an offline clustering pipeline that consumes tenant embeddings and writes centroids back into the `usearch` indexes.

```
┌─────────────────────────────────────────────────┐
│           Clustering Engine                     │
│                                                 │
│  Input: up to 100K recent request/response pairs│
│  Output: List of clusters                       │
│                                                 │
│  Algorithm:                                     │
│  1. Stream & sample recent traffic (reservoir)  │
│  2. Apply tenant redaction policy (sanitized text) │
│  3. Embed prompts with fastembed (batched)      │
│  4. Materialize vectors + requested model stats │
│  5. Run HDBSCAN (e.g., `linfa-clustering-hdbscan`) │
│  6. LLM labels each discovered cluster          │
│  7. Update usearch centroids + persist stats    │
└─────────────────────────────────────────────────┘
```

**Example output (per cluster):**
```json
{
  "clusters": [
    {
      "id": "sentiment-classification",
      "label": "Sentiment Classification",
      "count": 15000,
      "centroid_embedding": [0.123, -0.456, ...],
      "keywords": ["sentiment", "positive", "negative"],
      "avg_tokens": 50,
      "complexity_score": 0.2,
      "requested_models": {
        "gpt-4": {
          "share": 0.82,
          "avg_cost_usd": 0.0025,
          "avg_latency_ms": 780
        },
        "gpt-4o": {
          "share": 0.18,
          "avg_cost_usd": 0.0010,
          "avg_latency_ms": 410
        }
      },
      "recommended_model": "gpt-4o-mini-ft",
      "estimated_savings_per_month": 675.00,
      "priority_score": 0.92  // combines volume × savings × quality stability
    }
  ]
}
```

> Implementation note: the Rust `usearch` crate currently exposes ANN search but not the built-in HDBSCAN clustering API available in the C++/Python versions. Our pipeline therefore runs clustering via Rust libraries (e.g., `linfa-clustering-hdbscan`) or, if needed, through a small FFI shim to the C++ implementation, and then writes the resulting centroids back into the `usearch` index. Requested-model pricing shown above is sourced from LiteLLM’s public catalog and cached in the metadata store for consistent savings calculations.

**Sampling strategy:** we maintain a streaming reservoir (default 100 k items, 14-day lookback) per tenant. Observations stream from rkyv segments in arrival order, with filters for opt-outs and de-duplication. We support stratified reservoirs (per requested model or cluster alias) to guarantee representation of high-cost teachers, and we cap identical prompt/model pairs to avoid replay bias. Embeddings are materialized in batches (1 k) once the reservoir fills; if fewer than 100 k qualified items exist, we work with the available sample and flag the cluster as low-data before training. Synthetic augmentation hooks can tap the same reservoir to seed generation scenarios (edge cases, multilingual, adversarial probes).

---

### 6. Embedding Service

Fast local embeddings for semantic matching.

```rust
struct EmbeddingService {
    backend: fastembed::TextEmbedding,         // CPU or GPU
    caches: HashMap<TenantId, LruCache<u64, Arc<Vec<f32>>>>,
}

impl EmbeddingService {
    async fn embed(&self, tenant: TenantId, text: &str) -> Arc<Vec<f32>> {
        let key = xxhash64(text.as_bytes());

        if let Some(hit) = self.caches
            .get(&tenant)
            .and_then(|cache| cache.get(&key))
        {
            return Arc::clone(hit);
        }

        // fastembed supports batched execution; we submit through a Tokio task pool.
        let embedding = self.backend.embed_async([text]).await?.swap_remove(0);

        let entry = Arc::new(embedding);
        self.caches
            .entry(tenant)
            .or_default()
            .put(key, Arc::clone(&entry));

        entry
    }
}
```

**Model details:**
- Backend: `fastembed-rs` (MiniLM, MPNet, multilingual variants)
- Size: 400-500MB on disk (per model variant)
- Latency: 8-12ms (CPU), 2-4ms (GPU) per prompt (batched)
- Dimension: 384-768 depending on chosen model

---

### 7. Fine-Tuning Orchestrator

Manages the fine-tuning lifecycle.

```
┌────────────────────────────────────────────────┐
│      Fine-Tuning Orchestrator                  │
│                                                │
│  For each approved cluster (or sub-cluster):   │
│  1. Extract rkyv snapshots → JSONL             │
│  2. Upload via TrainingProvider (OpenAI v1)    │
│  3. Submit supervised fine-tune job (queued)   │
│  4. Poll provider + persist status in sled     │
│  5. Register model with InferenceProvider      │
│  6. Gradual rollout: shadow → A/B → 100%       │
│  7. Monitor quality + auto-rollback            │
│  8. Multi-model support (shared or per locale) │
│  9. Backfill with synthetic data when needed   │
└────────────────────────────────────────────────┘
```

**Dataset generation:**
```rust
async fn generate_dataset(&self, tenant: TenantId, cluster_id: &str) -> DatasetBundle {
    let mut cursor = self.snapshots.tail_sanitized(tenant, cluster_id).await?; // sanitized view
    let mut file = JsonlBuilder::new();

    while let Some(obs) = cursor.next().await {
        let example = FineTuningExample::from(obs);
        file.write(example)?;
    }

    DatasetBundle {
        jsonl_path: file.finish().await?,
        metadata: ProviderMetadata::from(tenant),
    }
}
```

The orchestrator works against trait-based adapters:
- `TrainingProvider` (initial implementation: OpenAI supervised fine-tuning) handles dataset uploads, job submission, and status polling; additional providers (Anthropic, Gemini) can be added without changing orchestration logic.
- `InferenceProvider` configures runtime inference endpoints and credentials so the semantic router can seamlessly route to cross-provider deployments.
- Lifecycle state transitions (`discovery → approval → training → shadow → A/B → production/rollback`) are persisted in sled as rkyv `LifecycleEvent`s for auditability, along with sampling budgets, failure thresholds, cost baselines for each requested model, and synthetic augmentation provenance.
- A shared pricing cache (populated from LiteLLM’s `model_prices_and_context_window.json`) feeds savings estimates, promotion heuristics, and cost delta logging.
- When real data volume is low or heavily redacted, the orchestrator can invoke a synthetic data pipeline: generate variations via templated perturbations, obtain teacher outputs, validate with judge heuristics, and merge approved synthetic examples into training datasets with provenance tags.
- Synthetic generation/validation are modular: generators implement a trait (`SyntheticScenario`) to produce candidate prompts (e.g., redaction recovery, localization, adversarial), and validators implement `SyntheticGuard` to approve teacher outputs (judge scores, schema checks). Tenants can enable scenarios per cluster.

---

### 8. LLM Judge

Validates quality of optimized models.

```
┌──────────────────────────────────────────────┐
│          LLM Judge (Async Worker)            │
│                                              │
│  For A/B test requests:                      │
│  1. Receive (teacher, student) outputs       │
│  2. Compare using teacher model as judge     │
│  3. Score: correctness, completeness, format │
│  4. Verdict: PASS/FAIL                       │
│  5. Persist verdict to rkyv + sled metadata  │
└──────────────────────────────────────────────┘
```

**Judge prompt template:**
```
Compare these two responses:

INPUT: {user_prompt}

TEACHER (GPT-4): {teacher_output}
STUDENT (GPT-4o-mini-ft): {student_output}

Evaluate the student response:
1. Correctness (0-100): Factually accurate?
2. Completeness (0-100): Answers fully?
3. Format (0-100): Proper format/structure?

Return JSON:
{
  "correctness_score": <0-100>,
  "completeness_score": <0-100>,
  "format_score": <0-100>,
  "overall_score": <0-100>,
  "verdict": "PASS" or "FAIL",
  "reasoning": "brief explanation"
}
```

---

### 9. Background Worker Roles

Workers register over `nng` and pull sled-backed jobs. Core roles:
- **Cluster Updater** – runs HDBSCAN over tenant embeddings (Rust crate or external service), updates centroids, refreshes `usearch` indexes and router caches.
- **Embed Prewarmer** – batches high-volume prompts through `fastembed` to keep caches warm.
- **Judge Evaluator** – executes A/B or shadow comparisons and emits verdicts.
- **Fine-Tune Manager** – interfaces with `TrainingProvider` implementations (OpenAI first) and coordinates model registration with inference providers.
- **Snapshot Exporter** – uploads rkyv segments to object storage and produces Parquet exports when requested.
- **Pricing Sync** – periodically refreshes model pricing/context windows from LiteLLM’s catalog and updates sled caches.
  - Runs hourly with exponential backoff on failure; cached prices remain valid for 24h before triggering warnings.

Orchestrator heartbeats workers, tracks capacity, and enforces per-tenant fairness when dispatching jobs.

---

## Data Flow

### Request Flow (Normal Operation)

```
1. User Request
   ↓
2. HTTP Server receives POST /v1/chat/completions
   ↓
3. Request Handler invoked
   ↓
4. Semantic Router selects model
   │
   ├─ Pattern match? → Return optimized model (~1-2ms)
   ├─ Embedding match? → Return optimized model (~3ms avg, 12-15ms miss)
   └─ No match? → Return original model (~0ms)
   ↓
5. Resolve provider + forward request (OpenAI, Anthropic, etc.)
   ↓
6. Response received
   ↓
7. Enqueue observation on nng bus (rkyv segment + sled job)
   ↓
8. Return response to user
```

**Latency additions (P50 / miss cases):**
- Pattern match: +≈1.2 ms (regex + headers)
- Embedding (cache hit): +≈1.5 ms (0.2 ms cache + 1.3 ms ANN)
- Embedding (cache miss CPU): +≈12 ms (fastembed 9–11 ms + ANN 1.2 ms)
- Bypass / forced fast mode: +≈0 ms

---

### A/B Testing Flow

```
1. Request routed to distillation track (based on similarity band & sampling plan)
   ↓
2. Tiered handling:
   • Shadow pool (similarity 0.75–0.80): return teacher response, run student + judge asynchronously on 10% sample (cap configurable)
   • A/B pool (0.80–0.90): 50/50 split between student and teacher responses; judge evaluates student half
   ↓
3. Return chosen response immediately (student or teacher)
   ↓
4. Background: enqueue judge job (nng SURVEY) with both outputs
   ↓
5. Judge worker (GPT-4 or tenant-defined) compares responses
   ↓
6. Persist verdict, latency, and cost to rkyv + sled metadata
   ↓
7. Metrics roll up per tenant/cluster; adaptive sampler adjusts rates
   ↓
8. Promotion if sustained quality/cost wins; otherwise rollback
```

---

### Background Analysis Flow

```
Every 1000 requests:
  ├─ Trigger incremental clustering
  └─ Update cluster centroids

Every 24 hours:
  ├─ Full re-clustering
  ├─ Identify new patterns
  ├─ Check for promotion candidates
  └─ Alert on anomalies

Weekly (cron):
  ├─ Scan for eligible clusters (per tenant; split large ones if needed)
  ├─ Generate fine-tuning datasets from rkyv
  ├─ Submit supervised fine-tune jobs (provider adapters, throttled)
  ├─ Refresh shadow/A-B sampling plans based on budget + quality
  ├─ Sync pricing catalog from LiteLLM and recalc savings forecasts
  └─ Assess synthetic augmentation needs (low-data clusters) and queue generation jobs

Ad-hoc (on demand / daily):
  ├─ Model switch advisor compares teacher usage vs available cheaper base models (from pricing catalog)
  ├─ Emit recommendations (e.g., "switch GPT-4 traffic in cluster X to GPT-4o-mini without fine-tune") with projected cost/latency deltas
  └─ Surface results via CLI / API for tenant approval
```

---

## Storage Layer

### Metadata vs Data Plane

| Layer | Technology | Purpose |
|-------|------------|---------|
| Metadata | Pluggable KV (`sled` default) | Tenant registry, routing configs, job manifests, offsets |
| Hot data | Append-only `rkyv` segment files | Request/response observations, judge results |
| Cold data | Object storage (S3/GCS/Azure) | Archived rkyv segments, derived Parquet for analytics |

### Sled Trees

`StorageBackend` (default: sled) implements a trait that hides the underlying KV. Deployments can swap in RocksDB, SQLite, or external stores by providing a compatible adapter without touching higher-level components.

Metadata lives in tenant-prefixed trees:
- `tenants/{id}/config` – serialization of runtime settings, provider credentials (encrypted).
- `tenants/{id}/routing` – thresholds, cluster pointers, usearch index metadata, requested→actual model mappings, sampling budgets, and cached provider pricing (synced from LiteLLM’s [`model_prices_and_context_window.json`](https://raw.githubusercontent.com/BerriAI/litellm/refs/heads/main/model_prices_and_context_window.json) with 24 h TTL).
- `tenants/{id}/jobs` – background job manifests, fine-tuning lifecycle state.
- `system/checkpoints` – per-tenant offsets into rkyv segments and object storage URIs.

All sled values are stored as rkyv payloads for zero-copy reads into the runtime.

### rkyv Segments

- Each tenant writes to rolling segment files (`segments/{tenant}/{date}.rkyv`).
- Observations, judge verdicts, and lifecycle events share a unified enum schema.
- Segments are memory-mapped for low-overhead replay at startup.
- `snapshot_exporter` streams segments to object storage once they age past a retention window; sled tracks upload completion and deletion eligibility.

### Parquet Exports

- Optional converter streams rkyv records into Arrow2 → Parquet for BI tools.
- Export metadata stored in sled (`tenants/{id}/exports/{timestamp}`) with schema and location.
- Supports partitioning by day/cluster for efficient analytics queries.

### usearch Persistence

- Each tenant’s `usearch` index lives under `indexes/{tenant}/routing.usearch`.
- Index snapshots are coordinated with rkyv offsets to guarantee consistency; rebuilds can be triggered from rkyv segments if needed.
- Cluster artifacts (labels, statistics) stored in sled and mirrored in object storage for offline review.

---

## Operational Modes

### Mode 1: Observation (Week 1)

**Behavior:**
- Passthrough all requests
- Log everything
- No routing decisions
- Build initial clusters

**Configuration:**
```yaml
mode: observation
routing_enabled: false
analysis_enabled: true
```

---

### Mode 2: Analysis (Week 2)

**Behavior:**
- Still passthrough
- Cluster analysis complete
- Show recommendations
- Wait for user approval

**CLI:**
```bash
$ lmdistill analyze
# Shows discovered clusters and recommendations
```

---

### Mode 3: A/B Testing (Week 3+)

**Behavior:**
- Route 10% traffic to optimized models
- Shadow execution
- LLM Judge validation
- Metrics collection

**Configuration:**
```yaml
mode: ab_testing
routing_enabled: true
ab_test_traffic: 0.10
judge_enabled: true
```

---

### Mode 4: Production (Week 4+)

**Behavior:**
- Route 100% traffic to promoted models
- Continuous monitoring
- Auto-rollback on quality issues
- Ongoing discovery for new patterns

**Configuration:**
```yaml
mode: production
routing_enabled: true
ab_test_traffic: 1.00
judge_sample_rate: 0.10  # Sample 10% for monitoring
```

---

## Deployment Architecture

### Single-Instance (Development)

```
┌────────────────────────────────┐
│      Developer Machine         │
│                                │
│  ┌──────────────────────────┐  │
│  │  LMDistill Proxy Binary  │  │
│  │  (Actix + Tokio)         │  │
│  └──────────────────────────┘  │
│                                │
│  ┌──────────────────────────┐  │
│  │  sled (metadata)         │  │
│  │  rkyv segments (disk)    │  │
│  └──────────────────────────┘  │
└────────────────────────────────┘
```

**Deployment:**
```bash
lmdistill-proxy --config config.dev.yaml
```

---

### Kubernetes Sidecar (Production)

```
┌────────────────────────────────────────┐
│            Kubernetes Pod              │
│                                        │
│  ┌──────────────┐  ┌───────────────┐  │
│  │  App         │  │  LMDistill    │  │
│  │  Container   │→ │  Proxy        │  │
│  │              │  │  localhost:   │  │
│  │              │  │  8000         │  │
│  └──────────────┘  └───────────────┘  │
│                                        │
└────────────────────────────────────────┘
                ↓
    External: Model Providers (OpenAI, Anthropic, …)
    Internal: PersistentVolume (sled + rkyv) & Object Storage
```

**Benefits:**
- Low latency (localhost communication)
- No network hops
- Automatic scaling with app

---

### Centralized Gateway (Enterprise)

```
┌────────────────────────────────────────┐
│         App 1  App 2  App 3            │
└───────────┬──────┬──────┬──────────────┘
            │      │      │
            ↓      ↓      ↓
┌────────────────────────────────────────┐
│    LMDistill Gateway (Load Balanced)   │
│  ┌──────┐  ┌──────┐  ┌──────┐          │
│  │Proxy1│  │Proxy2│  │Proxy3│          │
│  └──────┘  └──────┘  └──────┘          │
└────────────────────────────────────────┘
            │
            ↓
┌────────────────────────────────────────┐
│   Shared Object Store + sled replicas  │
│   (metadata + rkyv segments)           │
└────────────────────────────────────────┘
```

**Benefits:**
- Centralized management
- Shared learning across apps
- Easier monitoring

---

## Performance Considerations

### Latency Budget

| Component | Target | P50 | P95 | P99 |
|-----------|--------|-----|-----|-----|
| HTTP parsing | <1ms | 0.4ms | 0.9ms | 1.5ms |
| Pattern matching | <2ms | 1.0ms | 1.8ms | 3.0ms |
| Embedding (cached) | <3ms | 1.5ms | 2.2ms | 3.0ms |
| Embedding (uncached) | <15ms | 12.0ms | 14.0ms | 18.0ms |
| `usearch` search | <3ms | 1.2ms | 1.8ms | 2.5ms |
| **Total overhead** | **<14ms** | **3.8ms** | **9.8ms** | **15.5ms** |

---

### Scaling Limits

**Single instance (8 vCPU, fastembed CPU):**
- ~3,500 req/sec (mixed workload with 60% pattern hits)
- ~800 req/sec (all optimized mode, no cache hits)

**Horizontal scaling:**
- Stateless proxy nodes → scale out via load balancer
- Per-tenant sled metadata can be sharded across nodes; optional Raft layer for HA
- rkyv segments streamed to shared object store; workers subscribe via NNG to avoid thundering herd

---

### Memory Usage

| Component | Memory |
|-----------|--------|
| Embedding model (fastembed) | 420MB |
| Embedding cache (per tenant, 10K) | 150MB |
| `usearch` index (50k vectors) | 100MB |
| HTTP server & routing state | 80MB |
| sled metadata | 50MB |
| **Total** | **~800MB** (per node, before response buffers) |

---

## Security Considerations

### API Key Handling
- Proxy stores provider credentials per tenant (OpenAI, Anthropic, etc.) encrypted in sled
- Keys never logged; automatically masked in structured logs
- Passed through to chosen provider only for the active request
- Optional client-side envelope encryption for bring-your-own KMS

### Data Privacy
- Tenant controls prompt/body retention (full, redacted, hashed tokens, embeddings-only)
- Configurable redaction pipeline (regex/MSP or external service) runs before persistence; raw payloads optional & separately encrypted if allowed
- rkyv segments (raw or sanitized) encrypted at rest before uploading to object storage
- Configurable retention period + deletion workflow (removes sled metadata + object-store blobs)
- GDPR compliance: right to deletion, export via Parquet snapshots with sanitized text by default

### Network Security
- TLS termination
- mTLS for internal communication (HTTP + nng)
- API key rotation
- Rate limiting
- PII audit logging (redaction outcomes, sanitizer version)

---

## Monitoring & Observability

### Metrics (Prometheus)

```
# Request metrics
lmdistill_requests_total{model="gpt-4", cluster="sentiment"}
lmdistill_request_duration_seconds{model="gpt-4o-mini-ft"}
lmdistill_routing_confidence{cluster="sentiment"}

# Routing metrics
lmdistill_routing_decisions_total{strategy="pattern", outcome="optimized"}
lmdistill_cache_hits_total
lmdistill_cache_misses_total
lmdistill_usearch_query_duration_seconds_bucket
lmdistill_embedding_batch_size_histogram

# Cost metrics
lmdistill_cost_saved_usd{cluster="sentiment"}
lmdistill_cost_actual_usd{model="gpt-4o-mini-ft"}
lmdistill_requested_model_cost_usd{requested_model="gpt-4"}
lmdistill_pricing_catalog_last_sync_timestamp
lmdistill_pricing_cache_age_seconds

# Quality metrics
lmdistill_judge_verdicts_total{cluster="sentiment", verdict="pass"}
lmdistill_judge_scores{cluster="sentiment", metric="correctness"}

# Advisor metrics
lmdistill_model_switch_recommendations_total
lmdistill_model_switch_approved_total

# Background jobs
lmdistill_background_jobs_inflight{worker="cluster_updater"}
lmdistill_snapshot_export_lag_seconds
lmdistill_pii_redactions_total
lmdistill_synthetic_examples_generated_total
lmdistill_synthetic_examples_rejected_total
```

### Logging (Structured)

```json
{
  "level": "info",
  "timestamp": "2024-10-09T12:34:56Z",
  "request_id": "abc123",
  "tenant_id": "acme",
  "user_id": "user-456",
  "provider": "openai",
  "requested_model": "gpt-4",
  "actual_model": "gpt-4o-mini-ft",
  "cluster_id": "sentiment-classification",
  "routing_confidence": 0.92,
  "usearch_distance": 0.08,
  "routing_strategy": "embedding",
  "latency_ms": 315,
  "teacher_cost_usd": 0.0025,
  "student_cost_usd": 0.0003,
  "cost_delta_usd": 0.0022,
  "model_switch_hint": "consider gpt-4o for remaining GPT-4 traffic in cluster sentiment",
  "background_job_id": "judge-b5fdf6"
}
```

*Prompts/responses recorded separately in sanitized form according to tenant policy.*

---

## Human-in-the-Loop Touchpoints

- **Cluster Approval:** Every transition from discovery → training → shadow/A/B → production requires explicit tenant approval via CLI/API. Dashboards surface judge metrics, cost deltas, sanitized prompt samples, and synthetic proportions before sign-off.
- **PII Policy Oversight:** Tenants configure redaction/retention modes. Redaction audit logs (`lmdistill_pii_redactions_total`, sanitizer version tags) allow compliance teams to review outcomes and adjust policies.
- **Synthetic Review:** Synthetic builder outputs are tagged with scenario and guard results. Operators can inspect samples, enable/disable scenarios, or reject batches; rejected counts feed metrics (`lmdistill_synthetic_examples_rejected_total`).
- **Judge Escalations:** Low-confidence or repeated failure cases are queued for human review with sanitized prompt-response pairs. Reviewer feedback updates judge prompts/heuristics and synthetic guards.
- **Model Switch Advisor:** Recommendations (e.g., “move cluster X from GPT-4 to GPT-4o”) are surfaced but only applied after human approval. Acceptance toggles update `lmdistill_model_switch_approved_total`.
- **Manual Rollback:** Although automated rollback triggers exist, tenants can manually revert clusters, freeze routing, or adjust sampling budgets when qualitative issues arise.

These checkpoints ensure automation accelerates routine work while humans remain in control of safety, privacy, and business trade-offs.

---

## Next Steps

See related documentation:
- [Routing Logic](ROUTING.md) - Detailed routing decisions
- [Latency Analysis](LATENCY.md) - Performance deep dive
- [Original Motivation](PROXY_MOTIVATION.md) - Why we built this
- [Rhai Plugin Design](../architecture/RHAI_PLUGIN_DESIGN.md) - Extensibility hooks for partners
