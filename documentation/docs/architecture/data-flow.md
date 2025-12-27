# Data Flow

This document details the complete lifecycle of data through LMDistill.

## Request Lifecycle

### Phase 1: Request Ingestion

```
┌──────────┐     ┌─────────────────────────────────────────┐
│  Client  │────►│          HTTP Server (actix-web)        │
└──────────┘     │  1. Parse JSON body                     │
                 │  2. Validate request structure          │
                 │  3. Extract tenant from headers         │
                 │  4. Load tenant configuration           │
                 └─────────────────────────────────────────┘
```

**Request Headers:**

```
POST /v1/chat/completions HTTP/1.1
Content-Type: application/json
Authorization: Bearer sk-...
X-LMDistill-Tenant: production
```

### Phase 2: Pre-Processing

```
┌─────────────────────────────────────────────────────────────┐
│                    Pre-Processing Pipeline                   │
│                                                              │
│  ┌──────────────┐   ┌──────────────┐   ┌──────────────────┐ │
│  │   Sanitize   │──►│   Embed      │──►│   Pre-Route      │ │
│  │   Prompt     │   │   Text       │   │   Plugins        │ │
│  └──────────────┘   └──────────────┘   └──────────────────┘ │
│         │                  │                    │           │
│    redacted text      384-dim vector      modified ctx      │
└─────────────────────────────────────────────────────────────┘
```

**Sanitization:**

```rust
// Hash-based redaction
fn sanitize(prompt: &str, policy: RedactionPolicy) -> String {
    match policy {
        RedactionPolicy::None => prompt.to_string(),
        RedactionPolicy::Hash => sha256(prompt)[..16].to_string(),
        RedactionPolicy::Remove => "[REDACTED]".to_string(),
    }
}
```

**Embedding:**

```rust
// Generate semantic embedding
let embedding = embedding_service.embed(prompt).await?;
// Returns: Vec<f32> with 384 dimensions
```

### Phase 3: Routing Decision

```
┌─────────────────────────────────────────────────────────────┐
│                      Router                                  │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  1. Check bypass header (X-LMDistill-Bypass)         │   │
│  │  2. If routing disabled → use requested model        │   │
│  │  3. Search cluster index (usearch ANN)               │   │
│  │  4. If similarity > threshold → route to cluster     │   │
│  │  5. Else → use requested model                       │   │
│  └──────────────────────────────────────────────────────┘   │
│                           │                                  │
│              ┌────────────┴────────────┐                    │
│              ▼                         ▼                    │
│       ┌──────────┐              ┌──────────┐               │
│       │  Routed  │              │ Original │               │
│       │  Model   │              │  Model   │               │
│       └──────────┘              └──────────┘               │
└─────────────────────────────────────────────────────────────┘
```

**Routing Logic:**

```rust
fn route(embedding: &[f32], tenant: &TenantConfig) -> RoutingDecision {
    if !tenant.routing_enabled {
        return RoutingDecision::UseOriginal;
    }

    let (nearest_cluster, similarity) = index.search(embedding, 1)?;

    if similarity >= tenant.routing_threshold {
        RoutingDecision::RouteToCluster {
            cluster_id: nearest_cluster.id,
            model: nearest_cluster.recommended_model,
            similarity,
        }
    } else {
        RoutingDecision::UseOriginal
    }
}
```

### Phase 4: Provider Execution

```
┌─────────────────────────────────────────────────────────────┐
│                   Provider Selection                         │
│                                                              │
│  Model Name ─────────────────────────────► Provider         │
│                                                              │
│  gpt-4, gpt-4o, gpt-3.5-*     →  OpenAI                    │
│  claude-*, anthropic.*        →  Anthropic                  │
│  gemini-*, google.*           →  Google                     │
│  azure/*                      →  Azure OpenAI               │
│  bedrock/*                    →  AWS Bedrock                │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                   HTTP Request to Provider                   │
│                                                              │
│  POST https://api.openai.com/v1/chat/completions            │
│  Authorization: Bearer $OPENAI_API_KEY                      │
│  Content-Type: application/json                             │
│                                                              │
│  {                                                          │
│    "model": "gpt-4o-mini",                                  │
│    "messages": [...],                                       │
│    "temperature": 0.7                                       │
│  }                                                          │
└─────────────────────────────────────────────────────────────┘
```

### Phase 5: Response Processing

```
┌─────────────────────────────────────────────────────────────┐
│                   Response Processing                        │
│                                                              │
│  ┌──────────────┐   ┌──────────────┐   ┌──────────────────┐ │
│  │   Parse      │──►│   Post-Route │──►│   Store          │ │
│  │   Response   │   │   Plugins    │   │   Observation    │ │
│  └──────────────┘   └──────────────┘   └──────────────────┘ │
│         │                  │                    │           │
│   ChatResponse        observability       sled database     │
└─────────────────────────────────────────────────────────────┘
```

**Observation Storage:**

```rust
let observation = ObservationEnvelope {
    id: RequestId::new(),
    tenant_id: tenant.id.clone(),
    request: sanitized_request,
    response: Some(response.clone()),
    embedding: Some(embedding),
    metadata: ObservationMetadata {
        model: actual_model,
        provider: provider_name,
        latency_ms: latency.as_millis() as u64,
        tokens_in: response.usage.prompt_tokens,
        tokens_out: response.usage.completion_tokens,
        cost_usd: calculate_cost(&response),
        routing_strategy: routing_decision.strategy(),
        cluster_id: routing_decision.cluster_id(),
    },
    created_at: Utc::now(),
};

observation_store.record(&observation)?;
```

### Phase 6: Response Delivery

```
┌─────────────────────────────────────────────────────────────┐
│                   Response Headers                           │
│                                                              │
│  HTTP/1.1 200 OK                                            │
│  Content-Type: application/json                             │
│  X-LMDistill-Routed: true                                   │
│  X-LMDistill-Cluster: cluster_faq                           │
│  X-LMDistill-Original-Model: gpt-4                          │
│                                                              │
│  { "id": "...", "choices": [...], "usage": {...} }          │
└─────────────────────────────────────────────────────────────┘
```

## Streaming Flow

```
┌──────────┐         ┌─────────┐         ┌──────────┐
│  Client  │◄──SSE──│  Proxy  │◄──SSE──│ Provider │
└──────────┘         └─────────┘         └──────────┘

Event stream:
data: {"id":"..","choices":[{"delta":{"role":"assistant"}}]}

data: {"id":"..","choices":[{"delta":{"content":"Hello"}}]}

data: {"id":"..","choices":[{"delta":{"content":"!"}}]}

data: {"id":"..","choices":[{"delta":{},"finish_reason":"stop"}]}

data: [DONE]
```

## Background Processing Flow

### Clustering Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│                  Clustering Worker                           │
│                                                              │
│  1. Fetch observations (last N or since last run)           │
│  2. Extract embeddings                                       │
│  3. Run HDBSCAN clustering                                   │
│  4. Compute cluster centroids                                │
│  5. Analyze cluster content (keywords, complexity)          │
│  6. Save clusters to metadata store                          │
│  7. Update router index                                      │
└─────────────────────────────────────────────────────────────┘
```

**HDBSCAN Process:**

```
Embeddings (N × 384)
        │
        ▼
┌───────────────────┐
│  Distance Matrix  │  Compute pairwise distances
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│  Mutual Reach.    │  Build mutual reachability graph
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│  MST + Hierarchy  │  Construct cluster hierarchy
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│  Extract Clusters │  Select stable clusters
└───────────────────┘
          │
          ▼
   Clusters + Noise
```

### Judge Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│                     Judge Worker                             │
│                                                              │
│  For each cluster with candidate model:                     │
│                                                              │
│  1. Sample observations from cluster                        │
│  2. For each observation:                                   │
│     a. Get teacher response (original)                      │
│     b. Get student response (candidate model)               │
│     c. LLM-as-Judge comparison                              │
│  3. Aggregate scores                                        │
│  4. Decide: approve/reject candidate                        │
│  5. Update cluster metadata                                 │
└─────────────────────────────────────────────────────────────┘
```

### Fine-tuning Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│                  Fine-tuning Worker                          │
│                                                              │
│  1. Select cluster for fine-tuning                          │
│  2. Fetch high-quality observations (judge score > 0.8)     │
│  3. Generate training JSONL                                 │
│  4. Upload to OpenAI                                        │
│  5. Create fine-tuning job                                  │
│  6. Poll for completion                                     │
│  7. Update cluster with fine-tuned model ID                 │
└─────────────────────────────────────────────────────────────┘
```

## Storage Schema

### Sled Key Structure

```
Metadata Store:
  tenants/{tenant_id}                → TenantConfig
  tenants/{tenant_id}/clusters/{id}  → Cluster
  tenants/{tenant_id}/patterns/{id}  → RoutingPattern
  finetuning/{job_id}               → FineTuningJob

Observation Store:
  obs/{tenant_id}/{timestamp}_{id}   → ObservationEnvelope
  idx/{tenant_id}/model/{model}      → [observation_ids]
  idx/{tenant_id}/cluster/{cluster}  → [observation_ids]
```

### Data Retention

```rust
// Cleanup old observations
observation_store.cleanup_before(
    &tenant_id,
    Utc::now() - Duration::days(30)
)?;
```

## Metrics Collection

Throughout the flow, metrics are collected:

```
lmdistill_requests_total{model, tenant, routed}
lmdistill_request_duration_seconds{model, provider}
lmdistill_tokens_total{model, direction}
lmdistill_cost_usd{model, tenant}
lmdistill_routing_decisions{strategy, cluster}
lmdistill_cache_hits{type}
lmdistill_plugin_invocations{hook, script}
```

## Next Steps

- [Crate Structure](crates.md): Code organization
- [System Design](system-design.md): Architecture overview
