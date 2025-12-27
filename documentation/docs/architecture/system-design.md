# System Design

LMDistill is built as a single Rust binary with multiple operational modes, enabling flexible deployment from development to production.

## Design Philosophy

### Single Binary Architecture

LMDistill compiles to a single binary that can run as:

- **Proxy**: HTTP server handling API requests
- **Worker**: Background processing tasks
- **All-in-One**: Combined proxy + workers

Benefits:

- Simplified deployment and versioning
- Consistent configuration across modes
- Flexible scaling options
- Easier debugging and development

### Component Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                         LMDistill Binary                            │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌───────────┐  │
│  │   Proxy     │  │  Clustering │  │   Judge     │  │Fine-tune  │  │
│  │   Server    │  │   Worker    │  │   Worker    │  │  Worker   │  │
│  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘  └─────┬─────┘  │
│         │                │                │               │         │
│  ┌──────▼────────────────▼────────────────▼───────────────▼─────┐  │
│  │                     Shared Infrastructure                     │  │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────┐  │  │
│  │  │ Storage  │  │ Router   │  │ Plugins  │  │  Embeddings  │  │  │
│  │  │  (sled)  │  │ (usearch)│  │  (rhai)  │  │ (fastembed)  │  │  │
│  │  └──────────┘  └──────────┘  └──────────┘  └──────────────┘  │  │
│  └──────────────────────────────────────────────────────────────┘  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

## Core Components

### HTTP Proxy (actix-web)

Handles OpenAI-compatible API requests:

- Request parsing and validation
- Tenant identification and isolation
- Provider routing and forwarding
- Response streaming
- Observation recording

### Storage Layer (sled)

Embedded key-value store for:

- **Metadata Store**: Tenant configs, clusters, routing rules
- **Observation Store**: Request/response pairs with embeddings

Uses [rkyv](https://rkyv.org/) for zero-copy deserialization.

### Router (usearch)

Semantic similarity search:

- Embedding-based query matching
- Approximate nearest neighbor (ANN) search
- Pattern-based routing rules
- Configurable thresholds per tenant

### Plugin Engine (rhai)

Sandboxed scripting:

- Pre/post request hooks
- Custom routing logic
- External integrations (Langfuse, etc.)
- Hot reload support

### Embedding Service (fastembed)

Local embedding generation:

- all-MiniLM-L6-v2 model
- 384-dimensional vectors
- CPU inference (no GPU required)
- Embedding cache for performance

### Background Workers

Async task processing:

- **Clustering**: HDBSCAN on embeddings
- **Judge**: LLM quality evaluation
- **Fine-tuning**: Training data generation + job management
- **Snapshot**: Data export to object storage

## Communication

### Single-Machine (All-in-One)

Uses tokio channels for inter-process communication:

```
Proxy ──[channel]──► Clustering Worker
      ──[channel]──► Judge Worker
      ──[channel]──► Fine-tuning Worker
```

### Distributed

Uses NNG message bus for cross-machine communication:

```
Machine A              Machine B              Machine C
┌─────────┐           ┌─────────────┐        ┌──────────┐
│  Proxy  │──[NNG]───►│  Clustering │        │  Judge   │
└─────────┘           │   Worker    │        │  Worker  │
                      └─────────────┘        └──────────┘
```

## Request Flow

### Non-Streaming

```
1. Client sends POST /v1/chat/completions
2. Proxy parses request, identifies tenant
3. Pre-route plugins execute
4. Router checks for cluster match
5. Provider selected (OpenAI/Anthropic/etc.)
6. Request forwarded to provider
7. Response received
8. Post-route plugins execute
9. Observation stored
10. Response returned to client
```

### Streaming

```
1. Client sends POST /v1/chat/completions (stream: true)
2. Proxy establishes SSE connection
3. Provider returns stream
4. Chunks forwarded to client as SSE events
5. On stream complete:
   - Post-route plugins execute
   - Observation stored
6. Final event: data: [DONE]
```

## Data Model

### Observation

```rust
struct ObservationEnvelope {
    id: RequestId,
    tenant_id: TenantId,
    request: ChatRequest,
    response: Option<ChatResponse>,
    embedding: Option<Vec<f32>>,
    metadata: ObservationMetadata,
    created_at: DateTime<Utc>,
}

struct ObservationMetadata {
    model: String,
    provider: String,
    latency_ms: u64,
    tokens_in: u32,
    tokens_out: u32,
    cost_usd: f64,
    routing_strategy: RoutingStrategy,
    cluster_id: Option<String>,
}
```

### Cluster

```rust
struct Cluster {
    id: String,
    tenant_id: TenantId,
    label: String,
    centroid: Vec<f32>,
    size: usize,
    complexity_score: f32,
    recommended_model: String,
    estimated_savings: f64,
    keywords: Vec<String>,
    created_at: DateTime<Utc>,
    updated_at: DateTime<Utc>,
}
```

### Tenant Configuration

```rust
struct TenantConfig {
    id: TenantId,
    name: String,
    mode: TenantMode,  // Observation, Analysis, ABTesting, Production
    routing_enabled: bool,
    routing_threshold: f32,
    redaction_policy: RedactionPolicy,
    provider_credentials: HashMap<String, ProviderConfig>,
}
```

## Scaling Considerations

### Horizontal Scaling

- **Proxy**: Stateless, scale with load balancer
- **Workers**: Scale by task type
- **Storage**: Shared filesystem or distributed store

### Vertical Scaling

- **Memory**: Embedding cache, in-flight requests
- **CPU**: Embedding generation, request processing
- **Disk**: Observation storage

### Bottlenecks

| Component | Bottleneck | Solution |
|-----------|------------|----------|
| Proxy | Request rate | Add replicas behind LB |
| Embeddings | CPU | Increase cache size |
| Storage | Write throughput | Use SSD, batch writes |
| Router | Index size | Shard by tenant |

## Security Model

### Tenant Isolation

- Separate storage prefixes
- Per-tenant credentials
- Request header validation

### Plugin Sandbox

- No filesystem access
- Whitelisted HTTP endpoints
- Execution timeouts
- Memory limits

### Data Protection

- Prompt hashing/redaction
- Credential encryption (planned)
- Audit logging

## Reliability

### Graceful Degradation

- Plugin failures → use defaults
- Provider failures → return error (no silent fallback)
- Storage failures → return error + alert

### Health Monitoring

- `/health` endpoint
- Prometheus metrics
- Structured logging
- Worker heartbeats

## Next Steps

- [Data Flow](data-flow.md): Detailed request lifecycle
- [Crate Structure](crates.md): Code organization
- [Deployment](../deployment/production.md): Production setup
