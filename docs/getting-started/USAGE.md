# LMDistill Usage Guide

## Command-Line Interface

### Help Output

```bash
$ lmdistill --help

LMDistill - Automated LLM Model Distillation

Usage: lmdistill [OPTIONS] <COMMAND>

Commands:
  proxy       Run proxy server only
  worker      Run worker only
  all-in-one  Run all components (proxy + workers) - forks processes
  cluster     Cluster management commands
  plugin      Plugin management commands
  help        Print this message or the help of the given subcommand(s)

Options:
  -c, --config <CONFIG>        Configuration file path [default: config.yaml] [env: LMDISTILL_CONFIG]
  -l, --log-level <LOG_LEVEL>  Log level [default: info] [env: RUST_LOG]
  -h, --help                   Print help
  -V, --version                Print version
```

## Mode Details

### 1. Proxy Mode

HTTP server only - handles OpenAI-compatible API requests.

```bash
$ lmdistill proxy --help

Run proxy server only

Usage: lmdistill proxy [OPTIONS]

Options:
  -b, --bind <BIND>  Bind address [default: 127.0.0.1:8000]
  -h, --help         Print help
```

**Example:**
```bash
# Local development
lmdistill proxy --bind 127.0.0.1:8000

# Production (all interfaces)
lmdistill proxy --bind 0.0.0.0:8000
```

### 2. Worker Mode

Background processing only - clustering, judging, fine-tuning, snapshots.

```bash
$ lmdistill worker --help

Run worker only

Usage: lmdistill worker [OPTIONS]

Options:
  -w, --worker-type <WORKER_TYPE>  Worker type: cluster, judge, finetune, snapshot, all [default: all]
  -p, --proxy <PROXY>              Proxy address to connect to [default: 127.0.0.1:8000]
  -h, --help                       Print help
```

**Worker Types:**
- `cluster` - Clustering worker (HDBSCAN on embeddings)
- `judge` - LLM-as-Judge evaluator
- `finetune` - Fine-tuning orchestrator
- `snapshot` - Snapshot exporter (rkyv → object storage)
- `all` - All workers in one process

**Examples:**
```bash
# Run specific worker
lmdistill worker --worker-type cluster --proxy 10.0.1.100:8000

# Run all workers in one process
lmdistill worker --worker-type all --proxy 10.0.1.100:8000
```

### 3. All-in-One Mode

Single-machine deployment - forks proxy + worker processes.

```bash
$ lmdistill all-in-one --help

Run all components (proxy + workers) - forks processes

Usage: lmdistill all-in-one [OPTIONS]

Options:
  -b, --bind <BIND>              Bind address for proxy [default: 127.0.0.1:8000]
  -n, --num-workers <NUM_WORKERS>  Number of worker processes to fork [default: 2]
  -h, --help                     Print help
```

**Example:**
```bash
# Development setup
lmdistill all-in-one --bind 127.0.0.1:8000 --num-workers 4

# Production single-machine
lmdistill all-in-one --bind 0.0.0.0:8000 --num-workers 8
```

**Process Layout:**
```
Master Process (PID 1000)
├─ Proxy (PID 1001) - :8000
├─ Worker 0 (PID 1002) - Clustering
├─ Worker 1 (PID 1003) - Judge
├─ Worker 2 (PID 1004) - Fine-tuning
└─ Worker 3 (PID 1005) - Snapshots
```

### 4. Cluster Management

Manage discovered clusters and run analysis.

```bash
$ lmdistill cluster --help

Cluster management commands

Usage: lmdistill cluster <COMMAND>

Commands:
  list     List all clusters for a tenant
  show     Show cluster details
  analyze  Run clustering analysis
  delete   Delete a cluster
  help     Print this message or the help of the given subcommand(s)
```

**Examples:**
```bash
# List clusters
lmdistill cluster list --tenant default

# Show details
lmdistill cluster show --tenant default --cluster sentiment-classification

# Run clustering on recent data
lmdistill cluster analyze --tenant default

# Delete old cluster
lmdistill cluster delete --tenant default --cluster old-cluster-v1
```

### 5. Plugin Management

Manage Rhai plugin scripts for extensibility.

```bash
$ lmdistill plugin --help

Plugin management commands

Usage: lmdistill plugin <COMMAND>

Commands:
  list    List loaded plugins
  load    Load a plugin script
  reload  Reload a plugin (hot reload)
  unload  Unload a plugin
  help    Print this message or the help of the given subcommand(s)
```

**Examples:**
```bash
# List plugins
lmdistill plugin list

# Load new plugin
lmdistill plugin load \
  --name litellm-pricing \
  --path plugins/litellm_pricing.rhai \
  --hook model_switch_policy

# Hot reload (no restart needed)
lmdistill plugin reload --name litellm-pricing

# Unload plugin
lmdistill plugin unload --name litellm-pricing
```

## Deployment Patterns

### Pattern 1: Development (Laptop)

```bash
# Single command - everything in one
lmdistill all-in-one
```

### Pattern 2: Small Production (Single Server)

```bash
# systemd service
[Service]
ExecStart=/usr/local/bin/lmdistill all-in-one \
  --bind 0.0.0.0:8000 \
  --num-workers 4
```

### Pattern 3: Distributed (Multiple Servers)

```bash
# Load balancer → Multiple proxy instances
server1$ lmdistill proxy --bind 0.0.0.0:8000
server2$ lmdistill proxy --bind 0.0.0.0:8000

# Dedicated worker machines
worker1$ lmdistill worker --worker-type cluster --proxy lb.internal:8000
worker2$ lmdistill worker --worker-type judge --proxy lb.internal:8000
worker3$ lmdistill worker --worker-type finetune --proxy lb.internal:8000
```

### Pattern 4: Kubernetes

```yaml
# Proxy deployment (multiple replicas)
apiVersion: apps/v1
kind: Deployment
metadata:
  name: lmdistill-proxy
spec:
  replicas: 3
  template:
    spec:
      containers:
      - name: proxy
        image: lmdistill:latest
        args: ["proxy", "--bind", "0.0.0.0:8000"]

---
# Worker deployment (auto-scaling)
apiVersion: apps/v1
kind: Deployment
metadata:
  name: lmdistill-worker
spec:
  replicas: 2
  template:
    spec:
      containers:
      - name: worker
        image: lmdistill:latest
        args: ["worker", "--worker-type", "all", "--proxy", "lmdistill-proxy:8000"]
```

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `LMDISTILL_CONFIG` | Config file path | `config.yaml` |
| `RUST_LOG` | Log level | `info` |
| `OPENAI_API_KEY` | OpenAI API key | Required |
| `ANTHROPIC_API_KEY` | Anthropic API key | Optional |

## Configuration File

```yaml
# config.yaml
server:
  bind: "0.0.0.0:8000"

storage:
  metadata_path: "data/metadata"
  observations_path: "data/observations"

routing:
  enabled: true
  similarity_threshold: 0.85
  embedding_cache_size: 10000

plugins:
  enabled: true
  paths:
    - plugins/pricing.rhai
    - plugins/judge.rhai

tenants:
  default:
    mode: "observation"  # observation, analysis, ab_testing, production
    routing_enabled: false
    provider_credentials:
      openai:
        api_key: "${OPENAI_API_KEY}"
```

## Logging

Structured JSON logging to stdout:

```json
{
  "timestamp": "2024-10-10T12:34:56.789Z",
  "level": "INFO",
  "target": "lmdistill::modes::proxy",
  "fields": {
    "message": "Proxy mode started",
    "bind": "127.0.0.1:8000",
    "pid": 12345
  }
}
```

### Log Levels

- `error` - Critical errors only
- `warn` - Warnings + errors
- `info` - Normal operations (default)
- `debug` - Detailed diagnostics
- `trace` - Very verbose (development only)

## Metrics

Prometheus metrics exposed at `/metrics`:

```
# Request metrics
lmdistill_requests_total{model="gpt-4",tenant="default"} 1234
lmdistill_request_duration_seconds{model="gpt-4"} 0.234

# Routing metrics
lmdistill_routing_decisions_total{strategy="embedding",outcome="optimized"} 567
lmdistill_cache_hits_total 890

# Cost metrics
lmdistill_cost_saved_usd{tenant="default"} 45.67
lmdistill_cost_actual_usd{model="gpt-4o-mini-ft"} 12.34

# Worker metrics
lmdistill_background_jobs_inflight{worker="cluster"} 2
lmdistill_plugin_invocations_total{hook="pre_route"} 456
```

## Troubleshooting

### Check if running

```bash
# Check process
ps aux | grep lmdistill

# Check health endpoint
curl http://localhost:8000/health
```

### View logs

```bash
# Follow logs
RUST_LOG=debug lmdistill all-in-one 2>&1 | tee lmdistill.log

# Search logs
grep "ERROR" lmdistill.log
```

### Test API

```bash
# Basic test
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-LMDistill-Tenant: default" \
  -d '{
    "model": "gpt-4",
    "messages": [{"role": "user", "content": "Test"}]
  }'
```

### Debug worker issues

```bash
# Run single worker with debug logging
RUST_LOG=debug lmdistill worker --worker-type cluster
```
