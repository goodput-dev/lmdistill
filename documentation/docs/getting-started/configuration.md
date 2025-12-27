# Configuration

LMDistill is configured through a YAML configuration file. By default, it looks for `config.yaml` in the current directory.

## Configuration File Location

```bash
# Default
lmdistill proxy

# Custom path
lmdistill proxy --config /etc/lmdistill/config.yaml

# Environment variable
LMDISTILL_CONFIG=/etc/lmdistill/config.yaml lmdistill proxy
```

## Complete Configuration Reference

```yaml
# Server configuration
server:
  bind: "0.0.0.0:8000"    # Address to bind HTTP server

# Storage configuration
storage:
  metadata_path: "data/metadata"        # Sled database for metadata
  observations_path: "data/observations" # Sled database for observations

# Routing configuration
routing:
  enabled: true                  # Enable semantic routing
  similarity_threshold: 0.85     # Minimum similarity for routing (0.0-1.0)
  embedding_cache_size: 10000    # Number of embeddings to cache

# Plugin configuration
plugins:
  enabled: true
  paths:
    - plugins/pricing.rhai
    - plugins/observability.rhai

# Tenant configurations
tenants:
  default:
    mode: observation          # observation, analysis, ab_testing, production
    routing_enabled: false     # Enable routing for this tenant
    routing_threshold: 0.85    # Override global threshold
    redaction_policy: hash     # none, hash, remove
    provider_credentials:
      openai:
        api_key: "${OPENAI_API_KEY}"
        base_url: "https://api.openai.com/v1"  # Optional
      anthropic:
        api_key: "${ANTHROPIC_API_KEY}"
      google:
        api_key: "${GOOGLE_API_KEY}"
      azure:
        api_key: "${AZURE_API_KEY}"
        endpoint: "${AZURE_ENDPOINT}"
        deployment: "gpt-4"
```

## Environment Variable Expansion

Configuration values can reference environment variables using `${VAR_NAME}` syntax:

```yaml
provider_credentials:
  openai:
    api_key: "${OPENAI_API_KEY}"
```

## Tenant Modes

LMDistill operates in different modes per tenant:

| Mode | Description |
|------|-------------|
| `observation` | Proxy only, collect data (no analysis) |
| `analysis` | Run clustering and pattern discovery |
| `ab_testing` | Compare teacher vs student models |
| `production` | Full routing to optimized models |

### Observation Mode

Safe starting point. All requests are proxied and logged.

```yaml
tenants:
  my-tenant:
    mode: observation
    routing_enabled: false
```

### Analysis Mode

Background workers analyze collected data.

```yaml
tenants:
  my-tenant:
    mode: analysis
    routing_enabled: false
```

### A/B Testing Mode

Routes a percentage of traffic to candidate models.

```yaml
tenants:
  my-tenant:
    mode: ab_testing
    routing_enabled: true
    routing_threshold: 0.90  # Higher threshold = more conservative
```

### Production Mode

Full automatic routing enabled.

```yaml
tenants:
  my-tenant:
    mode: production
    routing_enabled: true
    routing_threshold: 0.85
```

## Redaction Policies

Control how prompts are stored:

| Policy | Description |
|--------|-------------|
| `none` | Store prompts as-is (not recommended for PII) |
| `hash` | Store SHA-256 hash of prompts |
| `remove` | Don't store prompt content at all |

```yaml
tenants:
  default:
    redaction_policy: hash
```

## Provider Configuration

### OpenAI

```yaml
provider_credentials:
  openai:
    api_key: "${OPENAI_API_KEY}"
    base_url: "https://api.openai.com/v1"  # Optional, for proxies
```

### Anthropic (Claude)

```yaml
provider_credentials:
  anthropic:
    api_key: "${ANTHROPIC_API_KEY}"
    base_url: "https://api.anthropic.com"  # Optional
```

### Google (Gemini)

```yaml
provider_credentials:
  google:
    api_key: "${GOOGLE_API_KEY}"
```

### Azure OpenAI

```yaml
provider_credentials:
  azure:
    api_key: "${AZURE_API_KEY}"
    endpoint: "https://your-resource.openai.azure.com"
    deployment: "gpt-4"
    api_version: "2024-02-01"
```

### AWS Bedrock

```yaml
provider_credentials:
  bedrock:
    region: "us-east-1"
    # Uses AWS credentials from environment (AWS_ACCESS_KEY_ID, etc.)
```

## Routing Configuration

### Similarity Threshold

Controls how confident the router must be to route away from the default model:

```yaml
routing:
  similarity_threshold: 0.85  # 85% similarity required
```

- **0.95**: Very conservative (only near-exact matches)
- **0.85**: Balanced (recommended starting point)
- **0.75**: Aggressive (more routing, higher risk)

### Embedding Cache

Cache size for embedding vectors:

```yaml
routing:
  embedding_cache_size: 10000
```

Larger cache = faster routing, more memory usage.

## Plugin Configuration

Enable and configure plugins:

```yaml
plugins:
  enabled: true
  paths:
    - plugins/litellm_pricing.rhai
    - plugins/langfuse.rhai
```

See [Plugins Guide](../user-guide/plugins.md) for details.

## Logging

Configure via environment variable:

```bash
# Log levels: error, warn, info, debug, trace
RUST_LOG=info lmdistill proxy

# Module-specific logging
RUST_LOG=lmdistill=debug,actix_web=info lmdistill proxy
```

## Example Configurations

### Development

```yaml
server:
  bind: "127.0.0.1:8000"

storage:
  metadata_path: "data/metadata"
  observations_path: "data/observations"

routing:
  enabled: false

tenants:
  default:
    mode: observation
    provider_credentials:
      openai:
        api_key: "${OPENAI_API_KEY}"
```

### Production Single-Tenant

```yaml
server:
  bind: "0.0.0.0:8000"

storage:
  metadata_path: "/var/lib/lmdistill/metadata"
  observations_path: "/var/lib/lmdistill/observations"

routing:
  enabled: true
  similarity_threshold: 0.85
  embedding_cache_size: 50000

plugins:
  enabled: true
  paths:
    - /etc/lmdistill/plugins/pricing.rhai

tenants:
  production:
    mode: production
    routing_enabled: true
    redaction_policy: hash
    provider_credentials:
      openai:
        api_key: "${OPENAI_API_KEY}"
      anthropic:
        api_key: "${ANTHROPIC_API_KEY}"
```

### Multi-Tenant SaaS

```yaml
server:
  bind: "0.0.0.0:8000"

storage:
  metadata_path: "/data/metadata"
  observations_path: "/data/observations"

routing:
  enabled: true
  similarity_threshold: 0.85

tenants:
  customer-a:
    mode: production
    routing_enabled: true
    provider_credentials:
      openai:
        api_key: "${CUSTOMER_A_OPENAI_KEY}"

  customer-b:
    mode: observation
    routing_enabled: false
    provider_credentials:
      openai:
        api_key: "${CUSTOMER_B_OPENAI_KEY}"

  customer-c:
    mode: ab_testing
    routing_enabled: true
    routing_threshold: 0.90
    provider_credentials:
      openai:
        api_key: "${CUSTOMER_C_OPENAI_KEY}"
```

## Validating Configuration

LMDistill validates configuration on startup:

```bash
lmdistill proxy --config config.yaml
```

If there are errors, you'll see:

```
ERROR: Configuration error: missing required field 'tenants.default.provider_credentials'
```

## Next Steps

- [Providers](../user-guide/providers.md): Detailed provider setup
- [Plugins](../user-guide/plugins.md): Extend with custom logic
- [Deployment](../deployment/production.md): Production deployment
