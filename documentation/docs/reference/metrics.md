# Metrics Reference

LMDistill exposes Prometheus-compatible metrics at the `/metrics` endpoint.

## Accessing Metrics

```bash
curl http://localhost:8000/metrics
```

## Request Metrics

### lmdistill_requests_total

Total number of requests processed.

```
lmdistill_requests_total{model="gpt-4",tenant="default",provider="openai"} 1234
```

| Label | Description |
|-------|-------------|
| `model` | Requested model name |
| `tenant` | Tenant identifier |
| `provider` | Provider used |

### lmdistill_request_duration_seconds

Request latency histogram.

```
lmdistill_request_duration_seconds_bucket{model="gpt-4",le="0.1"} 100
lmdistill_request_duration_seconds_bucket{model="gpt-4",le="0.5"} 500
lmdistill_request_duration_seconds_bucket{model="gpt-4",le="1.0"} 800
lmdistill_request_duration_seconds_bucket{model="gpt-4",le="5.0"} 950
lmdistill_request_duration_seconds_bucket{model="gpt-4",le="+Inf"} 1000
lmdistill_request_duration_seconds_sum{model="gpt-4"} 234.5
lmdistill_request_duration_seconds_count{model="gpt-4"} 1000
```

### lmdistill_request_errors_total

Total request errors.

```
lmdistill_request_errors_total{model="gpt-4",error="timeout"} 5
lmdistill_request_errors_total{model="gpt-4",error="rate_limit"} 12
lmdistill_request_errors_total{model="gpt-4",error="provider_error"} 3
```

## Token Metrics

### lmdistill_tokens_total

Total tokens processed.

```
lmdistill_tokens_total{model="gpt-4",direction="input"} 500000
lmdistill_tokens_total{model="gpt-4",direction="output"} 250000
```

### lmdistill_cost_usd

Estimated cost in USD.

```
lmdistill_cost_usd{model="gpt-4",tenant="default"} 45.67
lmdistill_cost_usd{model="gpt-4o-mini",tenant="default"} 1.23
```

## Routing Metrics

### lmdistill_routing_decisions_total

Total routing decisions by strategy.

```
lmdistill_routing_decisions_total{strategy="embedding",outcome="routed"} 8500
lmdistill_routing_decisions_total{strategy="embedding",outcome="fallback"} 1500
lmdistill_routing_decisions_total{strategy="pattern",outcome="routed"} 500
lmdistill_routing_decisions_total{strategy="bypass",outcome="bypass"} 200
```

| Strategy | Description |
|----------|-------------|
| `embedding` | Semantic similarity routing |
| `pattern` | Pattern-based routing |
| `fallback` | No match, used original model |
| `bypass` | Explicitly bypassed routing |

### lmdistill_cluster_matches_total

Matches per cluster.

```
lmdistill_cluster_matches_total{cluster="cluster_faq",tenant="default"} 5000
lmdistill_cluster_matches_total{cluster="cluster_code",tenant="default"} 1200
```

## Cache Metrics

### lmdistill_cache_hits_total

Cache hits by type.

```
lmdistill_cache_hits_total{type="embedding"} 45000
lmdistill_cache_misses_total{type="embedding"} 5000
```

### lmdistill_cache_size

Current cache size.

```
lmdistill_cache_size{type="embedding"} 10000
```

## Plugin Metrics

### lmdistill_plugin_invocations_total

Plugin invocation counts.

```
lmdistill_plugin_invocations_total{hook="pre_route",script="pricing"} 10000
lmdistill_plugin_invocations_total{hook="post_route",script="langfuse"} 10000
```

### lmdistill_plugin_failures_total

Plugin failures.

```
lmdistill_plugin_failures_total{hook="pre_route",script="pricing",reason="timeout"} 5
lmdistill_plugin_failures_total{hook="pre_route",script="pricing",reason="error"} 2
```

### lmdistill_plugin_duration_seconds

Plugin execution time.

```
lmdistill_plugin_duration_seconds_bucket{hook="pre_route",script="pricing",le="0.001"} 9000
lmdistill_plugin_duration_seconds_bucket{hook="pre_route",script="pricing",le="0.01"} 9900
lmdistill_plugin_duration_seconds_bucket{hook="pre_route",script="pricing",le="+Inf"} 10000
```

## Worker Metrics

### lmdistill_worker_jobs_total

Total background jobs.

```
lmdistill_worker_jobs_total{worker="cluster",status="completed"} 50
lmdistill_worker_jobs_total{worker="cluster",status="failed"} 2
lmdistill_worker_jobs_total{worker="judge",status="completed"} 100
lmdistill_worker_jobs_total{worker="finetune",status="completed"} 10
```

### lmdistill_worker_jobs_inflight

Currently running jobs.

```
lmdistill_worker_jobs_inflight{worker="cluster"} 1
lmdistill_worker_jobs_inflight{worker="judge"} 2
lmdistill_worker_jobs_inflight{worker="finetune"} 1
```

### lmdistill_worker_job_duration_seconds

Job duration histogram.

```
lmdistill_worker_job_duration_seconds_bucket{worker="cluster",le="60"} 40
lmdistill_worker_job_duration_seconds_bucket{worker="cluster",le="300"} 48
lmdistill_worker_job_duration_seconds_bucket{worker="cluster",le="+Inf"} 50
```

## Cluster Metrics

### lmdistill_clusters_total

Total clusters per tenant.

```
lmdistill_clusters_total{tenant="default"} 15
```

### lmdistill_cluster_size

Observations per cluster.

```
lmdistill_cluster_size{cluster="cluster_faq",tenant="default"} 5000
lmdistill_cluster_size{cluster="cluster_code",tenant="default"} 1200
```

### lmdistill_observations_total

Total stored observations.

```
lmdistill_observations_total{tenant="default"} 50000
```

## Fine-tuning Metrics

### lmdistill_finetuning_jobs_total

Fine-tuning jobs by status.

```
lmdistill_finetuning_jobs_total{status="completed"} 10
lmdistill_finetuning_jobs_total{status="running"} 1
lmdistill_finetuning_jobs_total{status="failed"} 2
```

### lmdistill_finetuning_cost_usd

Fine-tuning costs.

```
lmdistill_finetuning_cost_usd{tenant="default"} 4.50
```

## System Metrics

### lmdistill_storage_bytes

Storage usage.

```
lmdistill_storage_bytes{store="metadata"} 10485760
lmdistill_storage_bytes{store="observations"} 1073741824
```

### lmdistill_uptime_seconds

Process uptime.

```
lmdistill_uptime_seconds 86400
```

## Prometheus Configuration

```yaml
# prometheus.yml
scrape_configs:
  - job_name: 'lmdistill'
    static_configs:
      - targets: ['localhost:8000']
    scrape_interval: 15s
    metrics_path: /metrics
```

## Alerting Rules

Example alerting rules:

```yaml
# alerts.yml
groups:
  - name: lmdistill
    rules:
      - alert: HighErrorRate
        expr: rate(lmdistill_request_errors_total[5m]) > 1
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: High error rate detected

      - alert: HighLatency
        expr: histogram_quantile(0.99, rate(lmdistill_request_duration_seconds_bucket[5m])) > 5
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: High latency detected (p99 > 5s)

      - alert: PluginFailures
        expr: rate(lmdistill_plugin_failures_total[5m]) > 0.1
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: Plugin failures detected

      - alert: WorkerBacklog
        expr: lmdistill_worker_jobs_inflight > 10
        for: 15m
        labels:
          severity: warning
        annotations:
          summary: Worker job backlog growing
```

## Grafana Dashboard

Key panels to include:

1. **Request Rate**: `rate(lmdistill_requests_total[5m])`
2. **Error Rate**: `rate(lmdistill_request_errors_total[5m])`
3. **Latency P50/P95/P99**: `histogram_quantile(0.95, ...)`
4. **Routing Distribution**: `lmdistill_routing_decisions_total by strategy`
5. **Cost Over Time**: `increase(lmdistill_cost_usd[1h])`
6. **Cache Hit Rate**: `rate(lmdistill_cache_hits_total) / (rate(lmdistill_cache_hits_total) + rate(lmdistill_cache_misses_total))`
