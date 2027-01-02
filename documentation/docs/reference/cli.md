# CLI Reference

Complete reference for LMDistill command-line interface.

## Global Options

```bash
lmdistill [OPTIONS] <COMMAND>

Options:
  -c, --config <CONFIG>        Configuration file path [default: config.yaml]
  -l, --log-level <LOG_LEVEL>  Log level [default: info]
  -h, --help                   Print help
  -V, --version                Print version
```

## Commands

### proxy

Run HTTP proxy server only.

```bash
lmdistill proxy [OPTIONS]

Options:
  -b, --bind <BIND>  Bind address [default: 127.0.0.1:8000]
  -h, --help         Print help
```

**Examples:**

```bash
# Development
lmdistill proxy --bind 127.0.0.1:8000

# Production
lmdistill proxy --bind 0.0.0.0:8000

# Custom config
lmdistill proxy --config /etc/lmdistill/config.yaml
```

---

### worker

Run background worker only.

```bash
lmdistill worker [OPTIONS]

Options:
  -w, --worker-type <TYPE>  Worker type [default: all]
                            Values: cluster, judge, finetune, snapshot, all
  -p, --proxy <PROXY>       Proxy address [default: 127.0.0.1:8000]
  -h, --help                Print help
```

**Worker Types:**

| Type | Description |
|------|-------------|
| `cluster` | HDBSCAN clustering on embeddings |
| `judge` | LLM-as-Judge quality evaluation |
| `finetune` | Fine-tuning job orchestration |
| `snapshot` | Export data to object storage |
| `all` | Run all workers in single process |

**Examples:**

```bash
# Single worker type
lmdistill worker --worker-type cluster --proxy 10.0.1.100:8000

# All workers
lmdistill worker --worker-type all --proxy lb.internal:8000

# With specific config
lmdistill worker --worker-type judge \
  --proxy main-proxy:8000 \
  --config /etc/lmdistill/worker.yaml
```

---

### all-in-one

Run proxy and workers together (single machine deployment).

```bash
lmdistill all-in-one [OPTIONS]

Options:
  -b, --bind <BIND>                    Bind address for proxy [default: 127.0.0.1:8000]
  -n, --num-workers <NUM>              Number of workers to start, in order: cluster, judge, finetune, snapshot [default: 2]
      --cluster-interval <SECONDS>     Seconds between clustering runs (the first run starts immediately) [default: 300]
  -h, --help                           Print help
```

**Examples:**

```bash
# Development
lmdistill all-in-one

# Production single server
lmdistill all-in-one --bind 0.0.0.0:8000 --num-workers 4

# Debug mode
RUST_LOG=debug lmdistill all-in-one --num-workers 1
```

---

### cluster

Cluster management commands.

```bash
lmdistill cluster <SUBCOMMAND>

Subcommands:
  list     List all clusters for a tenant
  show     Show cluster details
  analyze  Run clustering analysis
  delete   Delete a cluster
  export   Export cluster data
  help     Print help
```

#### cluster list

```bash
lmdistill cluster list [OPTIONS]

Options:
  -t, --tenant <TENANT>  Tenant ID [required]
  --format <FORMAT>      Output format: table, json [default: table]
```

**Example:**

```bash
$ lmdistill cluster list --tenant default

ID                   LABEL                SIZE   COMPLEXITY  RECOMMENDED      SAVINGS
cluster_abc123       FAQ Questions        5000   0.2         gpt-4o-mini      95%
cluster_def456       Code Review          1200   0.7         gpt-4            10%
cluster_ghi789       Summarization        3000   0.4         gpt-4o-mini      85%
```

#### cluster show

```bash
lmdistill cluster show [OPTIONS]

Options:
  -t, --tenant <TENANT>    Tenant ID [required]
  -c, --cluster <ID>       Cluster ID [required]
  --format <FORMAT>        Output format: table, json [default: table]
```

#### cluster analyze

```bash
lmdistill cluster analyze [OPTIONS]

Options:
  -t, --tenant <TENANT>  Tenant ID [required]
  --force                Force re-clustering even if recent
```

#### cluster delete

```bash
lmdistill cluster delete [OPTIONS]

Options:
  -t, --tenant <TENANT>  Tenant ID [required]
  -c, --cluster <ID>     Cluster ID [required]
  --confirm              Skip confirmation prompt
```

#### cluster export

```bash
lmdistill cluster export [OPTIONS]

Options:
  -t, --tenant <TENANT>  Tenant ID [required]
  -c, --cluster <ID>     Cluster ID [required]
  --format <FORMAT>      Export format: jsonl, csv [default: jsonl]
  -o, --output <PATH>    Output file path
```

---

### plugin

Plugin management commands.

```bash
lmdistill plugin <SUBCOMMAND>

Subcommands:
  list     List loaded plugins
  load     Load a plugin script
  reload   Reload a plugin (hot reload)
  unload   Unload a plugin
  validate Validate a plugin script
  help     Print help
```

#### plugin list

```bash
lmdistill plugin list [OPTIONS]

Options:
  --format <FORMAT>  Output format: table, json [default: table]
```

**Example:**

```bash
$ lmdistill plugin list

NAME          HOOK                  LOADED  PATH
pricing       model_switch_policy   true    /etc/lmdistill/plugins/pricing.rhai
langfuse      post_route            true    /etc/lmdistill/plugins/langfuse.rhai
custom_judge  judge_override        true    /etc/lmdistill/plugins/judge.rhai
```

#### plugin load

```bash
lmdistill plugin load [OPTIONS]

Options:
  -n, --name <NAME>  Plugin name [required]
  -p, --path <PATH>  Script file path [required]
  --hook <HOOK>      Hook type [required]
                     Values: pre_route, post_route, model_switch_policy,
                             judge_override, synthetic_generator,
                             synthetic_guard, sanitize_override
```

**Example:**

```bash
lmdistill plugin load \
  --name my-pricing \
  --path /etc/lmdistill/plugins/pricing.rhai \
  --hook model_switch_policy
```

#### plugin reload

```bash
lmdistill plugin reload [OPTIONS]

Options:
  -n, --name <NAME>  Plugin name [required]
```

#### plugin unload

```bash
lmdistill plugin unload [OPTIONS]

Options:
  -n, --name <NAME>  Plugin name [required]
```

#### plugin validate

```bash
lmdistill plugin validate [OPTIONS]

Options:
  -p, --path <PATH>  Script file path [required]
```

**Example:**

```bash
$ lmdistill plugin validate --path plugins/my_plugin.rhai

✓ Syntax valid
✓ Hook function 'pre_route' found
✓ No forbidden operations detected
```

---

### finetune

Fine-tuning job management.

```bash
lmdistill finetune <SUBCOMMAND>

Subcommands:
  create   Create a fine-tuning job
  list     List fine-tuning jobs
  status   Check job status
  cancel   Cancel a running job
  help     Print help
```

#### finetune create

```bash
lmdistill finetune create [OPTIONS]

Options:
  -t, --tenant <TENANT>    Tenant ID [required]
  -c, --cluster <ID>       Cluster ID [required]
  --base-model <MODEL>     Base model [default: gpt-4o-mini]
  --force                  Override existing fine-tuned model
```

#### finetune list

```bash
lmdistill finetune list [OPTIONS]

Options:
  -t, --tenant <TENANT>  Tenant ID [required]
  --status <STATUS>      Filter by status
  --format <FORMAT>      Output format
```

#### finetune status

```bash
lmdistill finetune status [OPTIONS]

Options:
  --job-id <ID>     Job ID [required]
  --verbose         Show detailed status
  --show-error      Show error details if failed
```

#### finetune cancel

```bash
lmdistill finetune cancel [OPTIONS]

Options:
  --job-id <ID>  Job ID [required]
```

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `LMDISTILL_CONFIG` | Config file path | `config.yaml` |
| `RUST_LOG` | Log level | `info` |
| `OPENAI_API_KEY` | OpenAI API key | Required |
| `ANTHROPIC_API_KEY` | Anthropic API key | Optional |
| `GOOGLE_API_KEY` | Google API key | Optional |
| `AZURE_API_KEY` | Azure OpenAI key | Optional |
| `AZURE_ENDPOINT` | Azure endpoint | Optional |
| `AWS_REGION` | AWS Bedrock region | Optional |

## Exit Codes

| Code | Meaning |
|------|---------|
| 0 | Success |
| 1 | General error |
| 2 | Configuration error |
| 3 | Connection error |
| 4 | Resource not found |

## Examples

### Development Workflow

```bash
# Start everything locally
lmdistill all-in-one

# In another terminal, test the API
curl http://localhost:8000/health

# View clusters
lmdistill cluster list --tenant default

# Trigger analysis
lmdistill cluster analyze --tenant default
```

### Production Deployment

```bash
# Start proxy (multiple instances behind LB)
lmdistill proxy --bind 0.0.0.0:8000 --config /etc/lmdistill/config.yaml

# Start workers on dedicated machines
lmdistill worker --worker-type all --proxy lb.internal:8000
```

### Debug Session

```bash
# Verbose logging
RUST_LOG=debug lmdistill all-in-one --num-workers 1

# Validate config
lmdistill proxy --config config.yaml 2>&1 | head -20

# Check plugin
lmdistill plugin validate --path plugins/my_plugin.rhai
```
