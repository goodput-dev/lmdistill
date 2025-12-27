# LLM Providers

LMDistill supports multiple LLM providers through a unified interface.

## Supported Providers

| Provider | Models | Status |
|----------|--------|--------|
| OpenAI | GPT-4, GPT-4o, GPT-4o-mini, GPT-3.5 | Full Support |
| Anthropic | Claude 3 Opus, Sonnet, Haiku | Full Support |
| Google | Gemini Pro, Gemini Ultra | Full Support |
| Azure OpenAI | GPT-4, GPT-3.5 (deployed) | Full Support |
| AWS Bedrock | Claude, Titan, Llama | Full Support |

## Provider Configuration

### OpenAI

```yaml
tenants:
  default:
    provider_credentials:
      openai:
        api_key: "${OPENAI_API_KEY}"
        base_url: "https://api.openai.com/v1"  # Optional
```

**Environment Variables:**

```bash
export OPENAI_API_KEY="sk-..."
```

**Supported Models:**

- `gpt-4` / `gpt-4-turbo` / `gpt-4-turbo-preview`
- `gpt-4o` / `gpt-4o-mini`
- `gpt-3.5-turbo`
- `gpt-4o-mini:ft-*` (fine-tuned)

### Anthropic (Claude)

```yaml
tenants:
  default:
    provider_credentials:
      anthropic:
        api_key: "${ANTHROPIC_API_KEY}"
```

**Environment Variables:**

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

**Supported Models:**

- `claude-3-opus-20240229`
- `claude-3-sonnet-20240229`
- `claude-3-haiku-20240307`
- `claude-2.1` / `claude-2.0`
- `claude-instant-1.2`

**Usage:**

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $ANTHROPIC_API_KEY" \
  -d '{
    "model": "claude-3-sonnet-20240229",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

### Google (Gemini)

```yaml
tenants:
  default:
    provider_credentials:
      google:
        api_key: "${GOOGLE_API_KEY}"
```

**Environment Variables:**

```bash
export GOOGLE_API_KEY="..."
```

**Supported Models:**

- `gemini-pro`
- `gemini-pro-vision`
- `gemini-ultra`

**Usage:**

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $GOOGLE_API_KEY" \
  -d '{
    "model": "gemini-pro",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

### Azure OpenAI

```yaml
tenants:
  default:
    provider_credentials:
      azure:
        api_key: "${AZURE_API_KEY}"
        endpoint: "https://your-resource.openai.azure.com"
        deployment: "gpt-4"
        api_version: "2024-02-01"
```

**Environment Variables:**

```bash
export AZURE_API_KEY="..."
export AZURE_ENDPOINT="https://your-resource.openai.azure.com"
```

**Usage:**

Request with Azure-prefixed model name:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $AZURE_API_KEY" \
  -d '{
    "model": "azure/gpt-4",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

### AWS Bedrock

```yaml
tenants:
  default:
    provider_credentials:
      bedrock:
        region: "us-east-1"
        # Uses AWS credentials from environment
```

**Environment Variables:**

```bash
export AWS_ACCESS_KEY_ID="..."
export AWS_SECRET_ACCESS_KEY="..."
export AWS_REGION="us-east-1"
```

**Supported Models:**

- `anthropic.claude-v2`
- `anthropic.claude-instant-v1`
- `amazon.titan-text-express-v1`
- `meta.llama2-70b-chat-v1`

**Usage:**

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "bedrock/anthropic.claude-v2",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

## Automatic Provider Selection

LMDistill automatically routes to the appropriate provider based on model name:

| Model Pattern | Provider |
|---------------|----------|
| `gpt-*` | OpenAI |
| `claude-*` | Anthropic |
| `gemini-*` | Google |
| `azure/*` | Azure OpenAI |
| `bedrock/*` | AWS Bedrock |
| `anthropic.*` (without `bedrock`) | Anthropic |

You can also prefix explicitly:

```json
{"model": "openai/gpt-4"}
{"model": "anthropic/claude-3-sonnet"}
{"model": "azure/my-deployment"}
{"model": "bedrock/anthropic.claude-v2"}
```

## Multi-Provider Setup

Configure multiple providers for fallback or model diversity:

```yaml
tenants:
  production:
    provider_credentials:
      openai:
        api_key: "${OPENAI_API_KEY}"
      anthropic:
        api_key: "${ANTHROPIC_API_KEY}"
      google:
        api_key: "${GOOGLE_API_KEY}"
```

## Provider-Specific Features

### OpenAI

- **Function Calling**: Supported
- **JSON Mode**: Supported (`response_format: {"type": "json_object"}`)
- **Streaming**: Supported
- **Fine-tuned Models**: Supported

### Anthropic

- **System Prompts**: Converted from OpenAI format
- **Streaming**: Supported
- **Long Context**: Up to 200K tokens

### Google

- **Multi-modal**: Gemini Pro Vision supported
- **Streaming**: Supported

### Azure OpenAI

- **Content Filtering**: Azure content filters applied
- **Private Endpoints**: Supported via custom endpoint
- **Managed Identity**: Coming soon

### AWS Bedrock

- **IAM Authentication**: Uses AWS credentials chain
- **VPC Endpoints**: Supported
- **Cross-Region**: Configure per tenant

## Rate Limiting

LMDistill respects provider rate limits and implements:

- **429 Handling**: Automatic retry with backoff
- **Concurrent Requests**: Configurable per provider
- **Queue Management**: Requests queued during rate limit

## Cost Tracking

Each provider has associated costs tracked in observations:

```json
{
  "metadata": {
    "provider": "openai",
    "model": "gpt-4",
    "tokens_in": 100,
    "tokens_out": 200,
    "cost_usd": 0.0099
  }
}
```

## Fallback Configuration

Configure fallback providers:

```yaml
tenants:
  production:
    fallback_order:
      - openai
      - anthropic
      - google
```

If OpenAI fails, request is retried with Anthropic (with model mapping).

## Custom Base URLs

For proxies or self-hosted models:

```yaml
provider_credentials:
  openai:
    api_key: "${API_KEY}"
    base_url: "http://localhost:11434/v1"  # Ollama
```

## Testing Providers

Verify provider connectivity:

```bash
# Test OpenAI
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -d '{"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "ping"}]}'

# Test Anthropic
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $ANTHROPIC_API_KEY" \
  -d '{"model": "claude-3-haiku-20240307", "messages": [{"role": "user", "content": "ping"}]}'
```

## Next Steps

- [Plugins](plugins.md): Extend provider behavior
- [Clustering](clustering.md): Analyze usage patterns
- [Fine-tuning](finetuning.md): Create specialized models
