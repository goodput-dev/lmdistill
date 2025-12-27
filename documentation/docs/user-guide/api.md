# API Reference

LMDistill implements the OpenAI Chat Completions API with additional management endpoints.

## Chat Completions

### Create Chat Completion

```
POST /v1/chat/completions
```

Create a chat completion.

#### Request Headers

| Header | Required | Description |
|--------|----------|-------------|
| `Content-Type` | Yes | `application/json` |
| `Authorization` | Yes | `Bearer <api_key>` |
| `X-LMDistill-Tenant` | No | Tenant ID (default: `default`) |
| `X-LMDistill-Bypass` | No | Set to `true` to skip routing |

#### Request Body

```json
{
  "model": "gpt-4",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hello!"}
  ],
  "temperature": 0.7,
  "max_tokens": 100,
  "stream": false
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `model` | string | Yes | Model identifier |
| `messages` | array | Yes | Array of message objects |
| `temperature` | number | No | Sampling temperature (0-2) |
| `max_tokens` | integer | No | Maximum tokens to generate |
| `stream` | boolean | No | Enable streaming (SSE) |
| `top_p` | number | No | Nucleus sampling parameter |
| `frequency_penalty` | number | No | Frequency penalty (-2 to 2) |
| `presence_penalty` | number | No | Presence penalty (-2 to 2) |
| `stop` | string/array | No | Stop sequences |
| `user` | string | No | End-user identifier |

#### Message Object

```json
{
  "role": "user",
  "content": "Hello, world!"
}
```

| Field | Type | Description |
|-------|------|-------------|
| `role` | string | `system`, `user`, `assistant` |
| `content` | string | Message content |

#### Response

```json
{
  "id": "chatcmpl-abc123",
  "object": "chat.completion",
  "created": 1703123456,
  "model": "gpt-4",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "Hello! How can I help you today?"
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 12,
    "completion_tokens": 9,
    "total_tokens": 21
  }
}
```

#### Response Headers

| Header | Description |
|--------|-------------|
| `X-LMDistill-Routed` | `true` if query was routed to different model |
| `X-LMDistill-Cluster` | Matched cluster ID (if routed) |
| `X-LMDistill-Original-Model` | Originally requested model |

#### Streaming Response

When `stream: true`, response is Server-Sent Events:

```
data: {"id":"chatcmpl-abc","object":"chat.completion.chunk","created":1703123456,"model":"gpt-4","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}

data: {"id":"chatcmpl-abc","object":"chat.completion.chunk","created":1703123456,"model":"gpt-4","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}

data: {"id":"chatcmpl-abc","object":"chat.completion.chunk","created":1703123456,"model":"gpt-4","choices":[{"index":0,"delta":{"content":"!"},"finish_reason":null}]}

data: {"id":"chatcmpl-abc","object":"chat.completion.chunk","created":1703123456,"model":"gpt-4","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]
```

---

## Models

### List Models

```
GET /v1/models
```

List available models for the tenant.

#### Response

```json
{
  "object": "list",
  "data": [
    {
      "id": "gpt-4",
      "object": "model",
      "owned_by": "openai"
    },
    {
      "id": "gpt-4o-mini",
      "object": "model",
      "owned_by": "openai"
    },
    {
      "id": "claude-3-sonnet",
      "object": "model",
      "owned_by": "anthropic"
    }
  ]
}
```

---

## Health & Metrics

### Health Check

```
GET /health
```

Check proxy health.

#### Response

```json
{
  "status": "healthy",
  "version": "0.1.0"
}
```

### Prometheus Metrics

```
GET /metrics
```

Get Prometheus-formatted metrics.

#### Response

```
# HELP lmdistill_requests_total Total number of requests
# TYPE lmdistill_requests_total counter
lmdistill_requests_total{model="gpt-4",tenant="default"} 1234

# HELP lmdistill_request_duration_seconds Request latency
# TYPE lmdistill_request_duration_seconds histogram
lmdistill_request_duration_seconds_bucket{le="0.1"} 100
lmdistill_request_duration_seconds_bucket{le="0.5"} 500
lmdistill_request_duration_seconds_bucket{le="1.0"} 800
```

---

## Management API

### List Tenants

```
GET /api/tenants
```

List all configured tenants.

#### Response

```json
{
  "tenants": [
    {
      "id": "default",
      "name": "Default Tenant",
      "mode": "production",
      "routing_enabled": true
    }
  ],
  "total": 1
}
```

### Get Tenant

```
GET /api/tenants/:tenant_id
```

Get tenant configuration (credentials redacted).

#### Response

```json
{
  "id": "default",
  "name": "Default Tenant",
  "mode": "production",
  "routing_enabled": true,
  "routing_threshold": 0.85,
  "redaction_policy": "hash",
  "providers": ["openai", "anthropic"]
}
```

### List Clusters

```
GET /api/clusters?tenant_id=default
```

List discovered clusters.

#### Response

```json
{
  "clusters": [
    {
      "id": "cluster_123",
      "label": "Sentiment Analysis",
      "size": 5000,
      "complexity_score": 0.3,
      "recommended_model": "gpt-4o-mini",
      "estimated_savings": 0.95,
      "priority_score": 0.8,
      "keywords": ["sentiment", "positive", "negative"]
    }
  ],
  "total": 1
}
```

### Get Cluster Details

```
GET /api/clusters/:cluster_id?tenant_id=default
```

Get detailed cluster information.

### Trigger Clustering

```
POST /api/clusters/trigger
```

Trigger clustering analysis.

#### Request Body

```json
{
  "tenant_id": "default"
}
```

#### Response

```json
{
  "status": "accepted",
  "message": "Clustering job started in background",
  "tenant_id": "default"
}
```

### A/B Testing Stats

```
GET /api/stats/ab-testing?tenant_id=default
```

Get A/B testing statistics.

#### Response

```json
{
  "tenant_id": "default",
  "total_requests": 10000,
  "routing_breakdown": {
    "pattern_routed": 3000,
    "embedding_routed": 5000,
    "fallback": 1500,
    "bypass": 500
  },
  "performance_metrics": {
    "avg_latency_ms": 234.5,
    "p95_latency_ms": 450.0,
    "p99_latency_ms": 890.0
  }
}
```

---

## Plugin Management

### List Plugins

```
GET /api/plugins
```

List loaded plugins.

#### Response

```json
{
  "plugins": [
    {
      "name": "pricing",
      "hook": "model_switch_policy",
      "loaded": true
    }
  ],
  "total": 1
}
```

### Load Plugin

```
POST /api/plugins
```

Load a new plugin.

#### Request Body

```json
{
  "name": "my-plugin",
  "path": "/etc/lmdistill/plugins/my-plugin.rhai",
  "hook": "pre_route"
}
```

#### Hook Types

| Hook | Description |
|------|-------------|
| `pre_route` | Before routing decision |
| `post_route` | After response received |
| `model_switch_policy` | Model selection advisor |
| `judge_override` | Override judge verdict |
| `synthetic_generator` | Generate synthetic prompts |
| `synthetic_guard` | Filter synthetic data |
| `sanitize_override` | Custom PII handling |

### Reload Plugin

```
POST /api/plugins/:name/reload
```

Hot-reload a plugin.

### Unload Plugin

```
DELETE /api/plugins/:name
```

Unload a plugin.

---

## Error Responses

All endpoints return standard error format:

```json
{
  "error": {
    "message": "Model not found: gpt-5",
    "type": "invalid_request_error",
    "code": "model_not_found"
  }
}
```

### HTTP Status Codes

| Code | Description |
|------|-------------|
| 200 | Success |
| 400 | Bad request |
| 401 | Unauthorized (invalid API key) |
| 404 | Not found |
| 429 | Rate limited |
| 500 | Internal server error |
| 502 | Bad gateway (upstream error) |
| 503 | Service unavailable |
