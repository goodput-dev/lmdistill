# LMDistill

**Automated LLM Model Distillation**

LMDistill is a transparent proxy that sits between your application and LLM providers, enabling intelligent routing, automatic clustering, and fine-tuning of specialized models. Reduce your LLM costs by up to 90% while maintaining quality.

---

## What is LMDistill?

LMDistill observes your production LLM traffic, discovers usage patterns through unsupervised clustering, and automatically creates fine-tuned models for high-volume query patterns. The result: specialized models that are faster and cheaper than general-purpose LLMs.

```
Your App  →  LMDistill Proxy  →  LLM Providers (OpenAI, Anthropic, etc.)
                  ↓
           Observation Store
                  ↓
            HDBSCAN Clustering
                  ↓
           LLM-as-Judge Evaluation
                  ↓
           Automatic Fine-tuning
                  ↓
           Semantic Routing
```

---

## Key Features

### Transparent Proxy
Drop-in replacement for OpenAI API. No code changes required - just change your base URL.

### Multi-Provider Support
Works with OpenAI, Anthropic (Claude), Google (Gemini), Azure OpenAI, and AWS Bedrock.

### Automatic Pattern Discovery
HDBSCAN clustering identifies natural groupings in your queries without manual labeling.

### LLM-as-Judge Evaluation
Automatically evaluates response quality between teacher (expensive) and student (fine-tuned) models.

### Fine-tuning Orchestration
Generates training data and creates fine-tuned models via OpenAI's API.

### Semantic Routing
Routes incoming queries to the most appropriate model using embedding similarity.

### Plugin System
Extend functionality with Rhai scripts for custom routing logic, observability, and integrations.

### Multi-Tenant
Isolate data and configuration per tenant for SaaS deployments.

---

## Quick Example

```bash
# Start LMDistill proxy
lmdistill all-in-one --bind 0.0.0.0:8000

# Use it just like OpenAI
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -d '{
    "model": "gpt-4",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

---

## How It Works

### Phase 1: Observation
LMDistill proxies all requests to your chosen LLM provider, storing sanitized prompts and responses for analysis.

### Phase 2: Analysis
Background workers cluster similar queries using HDBSCAN on semantic embeddings, identifying natural usage patterns.

### Phase 3: A/B Testing
For each cluster, LMDistill runs LLM-as-Judge evaluations comparing expensive teacher models with cheaper alternatives.

### Phase 4: Production
Once validated, queries are automatically routed to the most cost-effective model for each pattern. Fine-tuned models can be deployed for maximum savings.

---

## Cost Savings Example

| Cluster | Queries/Month | Before (GPT-4) | After (GPT-4o-mini) | Savings |
|---------|---------------|----------------|---------------------|---------|
| FAQ | 50,000 | $750 | $7.50 | 99% |
| Classification | 20,000 | $300 | $3.00 | 99% |
| Summarization | 10,000 | $150 | $15.00 | 90% |
| **Total** | 80,000 | **$1,200** | **$25.50** | **98%** |

---

## Getting Started

<div class="grid cards" markdown>

- :material-download: **Installation**

    Install LMDistill from source

    [:octicons-arrow-right-24: Installation Guide](getting-started/installation.md)

- :material-rocket-launch: **Quickstart**

    Get up and running in 5 minutes

    [:octicons-arrow-right-24: Quickstart](getting-started/quickstart.md)

- :material-cog: **Configuration**

    Configure tenants, providers, and routing

    [:octicons-arrow-right-24: Configuration Guide](getting-started/configuration.md)

</div>

---

## Architecture

LMDistill is built as a single Rust binary with multiple operational modes:

- **Proxy Mode**: HTTP server handling OpenAI-compatible API requests
- **Worker Mode**: Background processing (clustering, judging, fine-tuning)
- **All-in-One Mode**: Combined proxy and workers for single-machine deployment

[Learn more about the architecture](architecture/system-design.md)

---

## Production Ready

- **90 tests passing** across all crates
- **Prometheus metrics** for observability
- **Graceful shutdown** with proper signal handling
- **Multi-tenant isolation** with per-tenant configuration
- **Plugin hot-reload** without restarts

---

## License

LMDistill-rs is open source software. See the repository for license details.
