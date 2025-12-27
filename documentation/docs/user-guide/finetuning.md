# Fine-tuning

LMDistill automates the creation of specialized fine-tuned models from discovered clusters.

## Overview

The fine-tuning pipeline:

```
Cluster (5000+ queries)
        ↓
Generate Training Data (100 examples)
        ↓
Upload to OpenAI
        ↓
Create Fine-tuning Job
        ↓
Monitor Progress
        ↓
Deploy Fine-tuned Model
```

## When to Fine-tune

Fine-tuning is beneficial when:

- Cluster has 100+ high-quality examples
- LLM-as-Judge confirms quality is good
- Pattern is stable (not changing rapidly)
- Cost savings justify training cost

## Creating a Fine-tuning Job

### Prerequisites

1. Cluster must exist with sufficient observations
2. OpenAI API key with fine-tuning permissions
3. Observations must have quality scores from judge

### Via CLI

```bash
lmdistill finetune create \
  --tenant default \
  --cluster cluster_abc123 \
  --base-model gpt-4o-mini
```

### Via API

```bash
curl -X POST http://localhost:8000/api/finetune \
  -H "Content-Type: application/json" \
  -d '{
    "tenant_id": "default",
    "cluster_id": "cluster_abc123",
    "base_model": "gpt-4o-mini"
  }'
```

## Training Data Generation

LMDistill automatically generates training data:

### Format

OpenAI Chat Completion format (JSONL):

```json
{"messages": [{"role": "user", "content": "What is the capital of France?"}, {"role": "assistant", "content": "The capital of France is Paris."}]}
{"messages": [{"role": "user", "content": "What is the capital of Germany?"}, {"role": "assistant", "content": "The capital of Germany is Berlin."}]}
```

### Selection Criteria

Training examples are selected based on:

1. **Judge Score**: Only high-quality responses (score > 0.8)
2. **Diversity**: Varied prompts within cluster
3. **Recency**: Prefer recent observations
4. **Completeness**: Full request/response pairs

### Example Count

- Minimum: 10 examples (OpenAI requirement)
- Recommended: 50-100 examples
- Maximum: 100 examples (LMDistill default)

## Monitoring Jobs

### Check Status

```bash
lmdistill finetune status --job-id ft_abc123
```

```
Job ID:     ft_abc123
Status:     running
Progress:   65%
Base Model: gpt-4o-mini
Created:    2024-01-15T10:30:00Z
ETA:        ~15 minutes
```

### List All Jobs

```bash
lmdistill finetune list --tenant default
```

```
JOB ID        CLUSTER         STATUS      MODEL              CREATED
ft_abc123     cluster_faq     completed   gpt-4o-mini:ft-x   2024-01-15
ft_def456     cluster_code    running     gpt-4o:ft-y        2024-01-15
ft_ghi789     cluster_sum     pending     gpt-4o-mini:ft-z   2024-01-15
```

## Job Lifecycle

```
┌─────────┐
│ Pending │ ← File validation, queue
└────┬────┘
     ↓
┌─────────┐
│ Running │ ← Training in progress
└────┬────┘
     ↓
┌─────────────┐     ┌──────────┐
│ Completed   │     │  Failed  │
└─────────────┘     └──────────┘
     ↓
┌─────────────┐
│ Fine-tuned  │
│ Model Ready │
└─────────────┘
```

### Status Mapping

| OpenAI Status | LMDistill Status |
|--------------|------------------|
| validating_files | Pending |
| queued | Pending |
| running | Running |
| succeeded | Completed |
| failed | Failed |
| cancelled | Cancelled |

## Using Fine-tuned Models

Once complete, the model is available for routing:

### Automatic Routing

LMDistill automatically routes matching queries to the fine-tuned model:

```yaml
clusters:
  cluster_faq:
    recommended_model: "gpt-4o-mini:ft-cluster-faq"
    similarity_threshold: 0.85
```

### Manual Usage

Request the fine-tuned model directly:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -d '{
    "model": "gpt-4o-mini:ft-cluster-faq",
    "messages": [{"role": "user", "content": "What is your return policy?"}]
  }'
```

## Cost Analysis

### Training Costs

| Base Model | Training Cost |
|------------|---------------|
| gpt-4o-mini | $3.00 / 1M tokens |
| gpt-4o | $25.00 / 1M tokens |

Example calculation:
- 100 examples × 100 tokens/example = 10,000 tokens
- 3 epochs = 30,000 training tokens
- gpt-4o-mini: $0.09 training cost

### Inference Savings

| Model | Input | Output |
|-------|-------|--------|
| gpt-4 | $30.00/1M | $60.00/1M |
| gpt-4o | $5.00/1M | $15.00/1M |
| gpt-4o-mini | $0.15/1M | $0.60/1M |
| gpt-4o-mini (ft) | $0.30/1M | $1.20/1M |

ROI calculation:
- 5000 queries/month × 100 tokens = 500K tokens
- gpt-4: $45/month
- gpt-4o-mini-ft: $0.75/month
- Savings: $44.25/month (98%)
- Training cost recovered in: < 1 day

## Configuration

### Worker Configuration

```yaml
finetuning:
  enabled: true
  training_dir: "/data/training"  # Where to store training files
  auto_trigger: true              # Auto-trigger when cluster ready
  min_examples: 50                # Minimum examples required
  max_examples: 100               # Maximum examples per job
```

### Hyperparameters

LMDistill uses OpenAI defaults:

```rust
Hyperparameters {
    n_epochs: 3,
    batch_size: null,  // Auto
    learning_rate_multiplier: null,  // Auto
}
```

## Canceling Jobs

```bash
lmdistill finetune cancel --job-id ft_abc123
```

```bash
curl -X POST http://localhost:8000/api/finetune/ft_abc123/cancel
```

## Re-training

Trigger re-training when:

- Cluster content has shifted
- Quality issues with current model
- New data available

```bash
lmdistill finetune create \
  --tenant default \
  --cluster cluster_abc123 \
  --force  # Override existing model
```

## Best Practices

1. **Validate cluster quality first**: Use judge evaluation
2. **Start with gpt-4o-mini**: Lower training cost
3. **Monitor model performance**: Track accuracy over time
4. **Retrain periodically**: Data drift degrades performance
5. **Keep training data**: Archive for auditing

## Troubleshooting

### Job Stuck in Pending

OpenAI queue times vary. Check:

```bash
lmdistill finetune status --job-id ft_abc123 --verbose
```

### Job Failed

Common causes:

- Insufficient examples (< 10)
- Malformed training data
- API key permissions

Check error details:

```bash
lmdistill finetune status --job-id ft_abc123 --show-error
```

### Model Quality Issues

If fine-tuned model underperforms:

1. Review training data quality
2. Increase example count
3. Check for data imbalance
4. Consider different base model

## Metrics

```
lmdistill_finetuning_jobs_total{status="completed"} 15
lmdistill_finetuning_jobs_total{status="failed"} 2
lmdistill_finetuning_training_examples 1500
lmdistill_finetuning_cost_usd 4.50
```

## Limitations

Current limitations:

- OpenAI only (Anthropic/other providers coming)
- No validation split (uses all data for training)
- Fixed hyperparameters
- Synchronous status polling

## Next Steps

- [Clustering](clustering.md): Improve cluster quality
- [Plugins](plugins.md): Custom fine-tuning policies
- [Deployment](../deployment/production.md): Production setup
