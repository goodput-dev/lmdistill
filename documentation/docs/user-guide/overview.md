# User Guide Overview

This guide covers how to use LMDistill effectively in your applications.

## Core Concepts

### Transparent Proxy

LMDistill acts as a transparent proxy between your application and LLM providers. It implements the OpenAI API specification, making it a drop-in replacement.

```
Your App  →  LMDistill (:8000)  →  OpenAI / Anthropic / etc.
```

### Tenants

A tenant represents an isolated environment with its own:

- Configuration and mode
- Provider credentials
- Observations and clusters
- Routing rules

```yaml
tenants:
  production:
    mode: production
    routing_enabled: true
  staging:
    mode: observation
    routing_enabled: false
```

Specify the tenant via HTTP header:

```bash
curl -H "X-LMDistill-Tenant: production" ...
```

### Operational Modes

LMDistill progresses through stages as you collect more data:

```
Observation → Analysis → A/B Testing → Production
```

| Mode | What Happens |
|------|--------------|
| **Observation** | Proxy and collect data. No analysis or routing. |
| **Analysis** | Background workers cluster data and discover patterns. |
| **A/B Testing** | Route some traffic to test model quality. |
| **Production** | Full automatic routing to optimized models. |

### Observations

Every request/response pair is stored as an "observation":

```json
{
  "id": "obs_123",
  "tenant_id": "default",
  "request": {
    "model": "gpt-4",
    "messages": [{"role": "user", "content": "..."}]
  },
  "response": {
    "content": "...",
    "model": "gpt-4"
  },
  "metadata": {
    "latency_ms": 1234,
    "tokens_in": 50,
    "tokens_out": 100,
    "cost_usd": 0.005
  }
}
```

### Clusters

Clusters are groups of similar queries discovered by HDBSCAN:

```json
{
  "id": "cluster_sentiment",
  "label": "Sentiment Analysis",
  "size": 5000,
  "centroid": [0.1, 0.2, ...],
  "recommended_model": "gpt-4o-mini",
  "estimated_savings": 0.95
}
```

### Routing

When routing is enabled, incoming queries are matched to clusters:

1. Compute embedding of incoming query
2. Find nearest cluster centroid (cosine similarity)
3. If similarity > threshold, route to cluster's recommended model
4. Otherwise, use the original requested model

## Request Flow

```
                                    ┌─────────────────┐
                                    │   Pre-Route     │
                                    │   Plugins       │
                                    └────────┬────────┘
                                             │
┌──────────┐    ┌──────────────┐    ┌────────▼────────┐
│  Client  │───►│  HTTP Server │───►│     Router      │
└──────────┘    └──────────────┘    └────────┬────────┘
                                             │
                         ┌───────────────────┼───────────────────┐
                         │                   │                   │
                    ┌────▼────┐         ┌────▼────┐         ┌────▼────┐
                    │ OpenAI  │         │Anthropic│         │ Google  │
                    └────┬────┘         └────┬────┘         └────┬────┘
                         │                   │                   │
                         └───────────────────┼───────────────────┘
                                             │
                                    ┌────────▼────────┐
                                    │  Post-Route     │
                                    │   Plugins       │
                                    └────────┬────────┘
                                             │
                                    ┌────────▼────────┐
                                    │  Observation    │
                                    │    Store        │
                                    └─────────────────┘
```

## Background Workers

LMDistill runs background workers for:

| Worker | Function |
|--------|----------|
| **Clustering** | HDBSCAN clustering on embeddings |
| **Judge** | LLM-as-Judge quality evaluation |
| **Fine-tuning** | Generate training data, submit to OpenAI |
| **Snapshot** | Export data to object storage |

Workers communicate via NNG message bus (distributed) or tokio channels (single-machine).

## API Compatibility

LMDistill implements the OpenAI Chat Completions API:

| Endpoint | Support |
|----------|---------|
| `POST /v1/chat/completions` | Full |
| `POST /v1/chat/completions` (streaming) | Full |
| `GET /v1/models` | Full |
| `GET /health` | LMDistill-specific |
| `GET /metrics` | LMDistill-specific |

### Headers

| Header | Purpose |
|--------|---------|
| `Authorization` | Bearer token (passed to provider) |
| `X-LMDistill-Tenant` | Tenant identifier |
| `X-LMDistill-Bypass` | Skip routing (use requested model) |

### Response Headers

| Header | Purpose |
|--------|---------|
| `X-LMDistill-Routed` | Whether query was routed |
| `X-LMDistill-Cluster` | Matched cluster ID |
| `X-LMDistill-Original-Model` | Originally requested model |

## Next Steps

- [API Reference](api.md): Detailed endpoint documentation
- [Providers](providers.md): Configure LLM providers
- [Plugins](plugins.md): Extend with custom logic
- [Clustering](clustering.md): Understand pattern discovery
- [Fine-tuning](finetuning.md): Create specialized models
