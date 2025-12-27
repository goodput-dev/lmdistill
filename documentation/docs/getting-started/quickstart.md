# Quickstart

Get LMDistill running in 5 minutes.

## Prerequisites

- LMDistill binary installed ([Installation Guide](installation.md))
- OpenAI API key (or other provider credentials)

## Step 1: Create Configuration

Create a `config.yaml` file:

```yaml
server:
  bind: "127.0.0.1:8000"

storage:
  metadata_path: "data/metadata"
  observations_path: "data/observations"

routing:
  enabled: false  # Start in observation-only mode
  similarity_threshold: 0.85

tenants:
  default:
    mode: observation
    routing_enabled: false
    provider_credentials:
      openai:
        api_key: "${OPENAI_API_KEY}"
```

## Step 2: Set Environment Variables

```bash
export OPENAI_API_KEY="sk-your-key-here"
```

## Step 3: Start LMDistill

```bash
lmdistill all-in-one --config config.yaml
```

You should see:

```
INFO lmdistill: Starting LMDistill in all-in-one mode
INFO lmdistill::modes::proxy: Proxy server listening on 127.0.0.1:8000
INFO lmdistill::modes::worker: Clustering worker started
INFO lmdistill::modes::worker: Judge worker started
```

## Step 4: Make Your First Request

In another terminal:

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -H "X-LMDistill-Tenant: default" \
  -d '{
    "model": "gpt-4",
    "messages": [
      {"role": "user", "content": "What is the capital of France?"}
    ]
  }'
```

Response:

```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "model": "gpt-4",
  "choices": [
    {
      "message": {
        "role": "assistant",
        "content": "The capital of France is Paris."
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 14,
    "completion_tokens": 8,
    "total_tokens": 22
  }
}
```

## Step 5: Check Health

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "healthy",
  "version": "0.1.0"
}
```

## Step 6: View Metrics

```bash
curl http://localhost:8000/metrics
```

```
# HELP lmdistill_requests_total Total number of requests
# TYPE lmdistill_requests_total counter
lmdistill_requests_total{model="gpt-4",tenant="default"} 1
```

## Using with OpenAI SDK

LMDistill is a drop-in replacement. Just change the base URL:

=== "Python"

    ```python
    from openai import OpenAI

    client = OpenAI(
        api_key="sk-your-key",
        base_url="http://localhost:8000/v1"
    )

    response = client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": "Hello!"}]
    )
    print(response.choices[0].message.content)
    ```

=== "JavaScript"

    ```javascript
    import OpenAI from 'openai';

    const client = new OpenAI({
      apiKey: 'sk-your-key',
      baseURL: 'http://localhost:8000/v1'
    });

    const response = await client.chat.completions.create({
      model: 'gpt-4',
      messages: [{ role: 'user', content: 'Hello!' }]
    });
    console.log(response.choices[0].message.content);
    ```

=== "curl"

    ```bash
    curl http://localhost:8000/v1/chat/completions \
      -H "Content-Type: application/json" \
      -H "Authorization: Bearer $OPENAI_API_KEY" \
      -d '{
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello!"}]
      }'
    ```

## Next Steps

1. **[Configuration](configuration.md)**: Learn about all configuration options
2. **[Providers](../user-guide/providers.md)**: Set up multiple LLM providers
3. **[Clustering](../user-guide/clustering.md)**: Understand automatic pattern discovery
4. **[Deployment](../deployment/production.md)**: Deploy to production
