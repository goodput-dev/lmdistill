# Clustering

LMDistill uses unsupervised clustering to discover natural patterns in your LLM usage.

## How It Works

### 1. Embedding Generation

Each incoming prompt is converted to a dense vector using a local embedding model (all-MiniLM-L6-v2):

```
"What is the capital of France?" → [0.1, 0.2, -0.3, ..., 0.5]
                                    384-dimensional vector
```

### 2. HDBSCAN Clustering

[HDBSCAN](https://hdbscan.readthedocs.io/) (Hierarchical Density-Based Spatial Clustering) groups similar embeddings:

- No need to specify number of clusters
- Automatically identifies outliers (noise)
- Handles varying cluster densities
- Works well with high-dimensional data

### 3. Cluster Analysis

Each cluster is analyzed to determine:

- **Size**: Number of observations
- **Centroid**: Average embedding vector
- **Keywords**: Common terms in prompts
- **Complexity**: Estimated task difficulty
- **Recommended Model**: Cost-effective model for this pattern

## Viewing Clusters

### CLI

```bash
lmdistill cluster list --tenant default
```

```
ID                   LABEL                SIZE   COMPLEXITY  RECOMMENDED      SAVINGS
cluster_abc123       FAQ Questions        5000   0.2         gpt-4o-mini      95%
cluster_def456       Code Review          1200   0.7         gpt-4            10%
cluster_ghi789       Summarization        3000   0.4         gpt-4o-mini      85%
```

### API

```bash
curl "http://localhost:8000/api/clusters?tenant_id=default"
```

```json
{
  "clusters": [
    {
      "id": "cluster_abc123",
      "label": "FAQ Questions",
      "size": 5000,
      "complexity_score": 0.2,
      "recommended_model": "gpt-4o-mini",
      "estimated_savings": 0.95,
      "priority_score": 0.8,
      "keywords": ["what", "how", "capital", "weather"]
    }
  ],
  "total": 3
}
```

### Cluster Details

```bash
lmdistill cluster show --tenant default --cluster cluster_abc123
```

## Triggering Clustering

### Automatic

Clustering runs automatically when enough new observations accumulate (default: every 1000 observations).

### Manual

```bash
lmdistill cluster analyze --tenant default
```

Or via API:

```bash
curl -X POST http://localhost:8000/api/clusters/trigger \
  -H "Content-Type: application/json" \
  -d '{"tenant_id": "default"}'
```

## Cluster Properties

### Complexity Score

Estimated difficulty of queries in this cluster (0.0 - 1.0):

| Score | Interpretation | Example |
|-------|----------------|---------|
| 0.0 - 0.3 | Simple | FAQ, lookups, basic Q&A |
| 0.3 - 0.6 | Moderate | Summarization, translation |
| 0.6 - 0.8 | Complex | Code review, analysis |
| 0.8 - 1.0 | Very Complex | Multi-step reasoning, research |

### Priority Score

Combination of size and potential savings:

```
priority = size_weight * normalized_size + savings_weight * estimated_savings
```

Higher priority = bigger impact if optimized.

### Recommended Model

Based on complexity and cost analysis:

| Complexity | Default Recommendation |
|------------|------------------------|
| Low | gpt-4o-mini |
| Medium | gpt-4o |
| High | gpt-4 |

These can be overridden via plugins or manual configuration.

## Routing with Clusters

When routing is enabled, incoming queries are matched to clusters:

```
1. Compute embedding of new query
2. Search cluster centroids using usearch (ANN)
3. If similarity > threshold:
   - Route to cluster's recommended model
   - Tag observation with cluster_id
4. Else:
   - Use originally requested model
   - Mark as "unclustered"
```

### Similarity Threshold

Configure the minimum similarity for routing:

```yaml
routing:
  similarity_threshold: 0.85  # 85% similarity required
```

Higher threshold = more conservative routing (fewer false positives).

## Understanding Cluster Labels

LMDistill generates labels by analyzing cluster content:

1. Extract keywords from prompts
2. Identify common patterns
3. Generate descriptive label

You can override labels:

```bash
lmdistill cluster update \
  --tenant default \
  --cluster cluster_abc123 \
  --label "Customer Support FAQ"
```

## Cluster Lifecycle

```
New Observations
      ↓
  Embedding
      ↓
  Accumulate (1000+)
      ↓
  HDBSCAN Analysis
      ↓
  Clusters Created
      ↓
  Judge Evaluation
      ↓
  Routing Enabled
      ↓
  Fine-tuning (optional)
```

## Managing Clusters

### Delete Cluster

```bash
lmdistill cluster delete --tenant default --cluster cluster_abc123
```

### Merge Clusters

Currently manual - observations must be re-clustered.

### Export Cluster Data

```bash
lmdistill cluster export \
  --tenant default \
  --cluster cluster_abc123 \
  --format jsonl \
  --output cluster_data.jsonl
```

## Configuration

### Clustering Parameters

```yaml
clustering:
  min_cluster_size: 10      # Minimum observations per cluster
  min_samples: 5            # HDBSCAN min_samples parameter
  epsilon: 0.5              # Distance threshold
  auto_trigger_count: 1000  # Auto-run after N new observations
```

### Embedding Configuration

```yaml
embeddings:
  model: "all-MiniLM-L6-v2"  # Local embedding model
  cache_size: 10000          # Embedding cache size
  max_length: 512            # Max tokens for embedding
```

## Monitoring

### Metrics

```
lmdistill_clusters_total{tenant="default"} 15
lmdistill_clustering_duration_seconds 45.2
lmdistill_cluster_sizes{cluster="cluster_abc"} 5000
lmdistill_routing_decisions_total{strategy="embedding"} 8500
```

### Logs

```
INFO clustering: Starting HDBSCAN analysis with 50000 observations
INFO clustering: Discovered 15 clusters (3 new, 12 updated)
INFO clustering: Cluster cluster_abc: 5000 obs, complexity=0.2
```

## Best Practices

1. **Wait for sufficient data**: At least 1000 observations before meaningful clusters
2. **Review before enabling routing**: Check cluster quality manually
3. **Start with high threshold**: Begin at 0.90, lower gradually
4. **Monitor cluster drift**: Re-run clustering periodically
5. **Use judge evaluation**: Validate quality before production routing

## Troubleshooting

### Too Many Small Clusters

Increase `min_cluster_size`:

```yaml
clustering:
  min_cluster_size: 50
```

### Most Data is Noise

Lower epsilon or check data quality:

```yaml
clustering:
  epsilon: 0.3  # Tighter clusters
```

### Clusters Not Updating

Trigger manually or check observation count:

```bash
lmdistill cluster analyze --tenant default --force
```

## Next Steps

- [Fine-tuning](finetuning.md): Train specialized models
- [Plugins](plugins.md): Custom routing logic
- [Deployment](../deployment/production.md): Production setup
