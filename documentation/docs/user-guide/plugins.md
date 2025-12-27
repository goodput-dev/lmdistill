# Plugin System

LMDistill provides a sandboxed plugin system using [Rhai](https://rhai.rs) for extending functionality without modifying core code.

## Overview

Plugins are Rhai scripts that hook into the request lifecycle:

```
Request → [pre_route] → Router → Provider → [post_route] → Response
                ↓
         [model_switch_policy]
                ↓
         [judge_override]
```

## Plugin Hooks

| Hook | Timing | Use Case |
|------|--------|----------|
| `pre_route` | Before routing | Modify request, add headers, log |
| `post_route` | After response | Emit observability events, metrics |
| `model_switch_policy` | Advisor runs | Recommend model switches |
| `judge_override` | Judge evaluation | Override quality verdicts |
| `synthetic_generator` | Data generation | Create synthetic prompts |
| `synthetic_guard` | Data filtering | Validate synthetic data |
| `sanitize_override` | PII processing | Custom sanitization |

## Creating a Plugin

### Basic Structure

```rhai
// my_plugin.rhai

// Hook function - name must match hook type
fn pre_route(ctx) {
    // ctx contains request info
    print(`Processing request for model: ${ctx.model}`);

    // Return modified context or null
    ctx
}
```

### Available Context

The context object varies by hook:

```rhai
// pre_route context
ctx.model           // Requested model
ctx.tenant_id       // Tenant identifier
ctx.messages        // Chat messages (sanitized)
ctx.headers         // Request headers
ctx.metadata        // Request metadata

// post_route context
ctx.model           // Used model
ctx.latency_ms      // Response latency
ctx.tokens_in       // Input tokens
ctx.tokens_out      // Output tokens
ctx.cost_usd        // Estimated cost
ctx.response        // Response content
```

## Built-in Helpers

### HTTP Client

Make HTTP requests to whitelisted endpoints:

```rhai
fn post_route(ctx) {
    // Post to observability service
    let result = http_post(
        "https://api.langfuse.com/traces",
        #{
            "trace_id": ctx.request_id,
            "model": ctx.model,
            "latency_ms": ctx.latency_ms
        }
    );

    ctx
}
```

### JSON Parsing

```rhai
fn pre_route(ctx) {
    let data = parse_json(ctx.headers["X-Custom-Data"]);
    print(`Custom field: ${data.field}`);
    ctx
}
```

### Logging

```rhai
fn pre_route(ctx) {
    log_info(`Request for ${ctx.model}`);
    log_warn(`High token count: ${ctx.estimated_tokens}`);
    log_error(`Validation failed`);
    ctx
}
```

## Example Plugins

### Cost-Aware Routing

```rhai
// pricing.rhai - Override model based on cost

fn pre_route(ctx) {
    // Check if request can use cheaper model
    let content = ctx.messages.last().content;

    // Simple classification can use mini
    if content.len() < 100 && !content.contains("complex") {
        ctx.model = "gpt-4o-mini";
        ctx.metadata.routing_reason = "cost_optimization";
    }

    ctx
}
```

### Langfuse Integration

```rhai
// langfuse.rhai - Send traces to Langfuse

fn post_route(ctx) {
    http_post(
        "https://cloud.langfuse.com/api/public/traces",
        #{
            "id": ctx.request_id,
            "name": "chat_completion",
            "input": ctx.prompt_hash,
            "output": ctx.response_hash,
            "model": ctx.model,
            "metadata": #{
                "tenant_id": ctx.tenant_id,
                "latency_ms": ctx.latency_ms,
                "tokens": ctx.tokens_in + ctx.tokens_out,
                "cost_usd": ctx.cost_usd
            }
        }
    );

    ctx
}
```

### Custom Judge Logic

```rhai
// judge.rhai - Custom quality scoring

fn judge_override(ctx) {
    // Auto-approve if teacher and student match
    if ctx.teacher_output == ctx.student_output {
        return #{
            "verdict": "approve",
            "score": 1.0,
            "reason": "exact_match"
        };
    }

    // Check for critical content preservation
    let critical_terms = ["error", "warning", "important"];
    for term in critical_terms {
        if ctx.teacher_output.contains(term) && !ctx.student_output.contains(term) {
            return #{
                "verdict": "reject",
                "score": 0.0,
                "reason": "missing_critical_content"
            };
        }
    }

    // Let default judge handle
    null
}
```

### Rate Limiting

```rhai
// ratelimit.rhai - Per-tenant rate limiting

fn pre_route(ctx) {
    let key = `rate:${ctx.tenant_id}`;
    let count = get_state(key);

    if count > 1000 {
        return #{
            "error": "rate_limit_exceeded",
            "retry_after": 60
        };
    }

    set_state(key, count + 1);
    ctx
}
```

## Managing Plugins

### Load Plugin

Via CLI:

```bash
lmdistill plugin load \
  --name my-plugin \
  --path plugins/my_plugin.rhai \
  --hook pre_route
```

Via API:

```bash
curl -X POST http://localhost:8000/api/plugins \
  -H "Content-Type: application/json" \
  -d '{
    "name": "my-plugin",
    "path": "/etc/lmdistill/plugins/my_plugin.rhai",
    "hook": "pre_route"
  }'
```

### List Plugins

```bash
lmdistill plugin list
```

```
NAME          HOOK              LOADED
pricing       pre_route         true
langfuse      post_route        true
judge         judge_override    true
```

### Hot Reload

Reload without restart:

```bash
lmdistill plugin reload --name my-plugin
```

### Unload Plugin

```bash
lmdistill plugin unload --name my-plugin
```

## Configuration

Enable plugins in config:

```yaml
plugins:
  enabled: true
  paths:
    - plugins/pricing.rhai
    - plugins/langfuse.rhai
```

## Security

### Sandbox Restrictions

Plugins run in a restricted sandbox:

- No filesystem access
- No raw network access (use `http_post` helper)
- No eval or dynamic code execution
- Memory limits enforced
- Execution timeout (10ms sync, 250ms async)

### Whitelisted Endpoints

Configure allowed HTTP endpoints:

```yaml
plugins:
  http_whitelist:
    - "https://api.langfuse.com/*"
    - "https://cloud.honeyhive.ai/*"
    - "https://api.tensorzero.com/*"
```

### Audit Logging

All plugin executions are logged:

```json
{
  "timestamp": "2024-01-15T12:34:56Z",
  "plugin": "pricing",
  "hook": "pre_route",
  "duration_ms": 2,
  "result": "success"
}
```

## Metrics

Plugin metrics exposed at `/metrics`:

```
lmdistill_plugin_invocations_total{hook="pre_route",script="pricing"} 1234
lmdistill_plugin_failures_total{hook="pre_route",script="pricing"} 5
lmdistill_plugin_duration_seconds{hook="pre_route",script="pricing"} 0.002
```

## Troubleshooting

### Plugin Not Loading

Check syntax:

```bash
lmdistill plugin validate --path plugins/my_plugin.rhai
```

### Plugin Timing Out

Reduce complexity or use async hook:

```rhai
// Use async-safe operations
fn post_route(ctx) {
    // Async hooks have 250ms timeout
    http_post_async("https://api.example.com/log", ctx);
    ctx
}
```

### Debug Mode

Enable verbose plugin logging:

```bash
RUST_LOG=lmdistill_plugin=debug lmdistill proxy
```

## Best Practices

1. **Keep plugins simple**: Short, focused scripts
2. **Handle errors gracefully**: Return `null` to use defaults
3. **Use async hooks**: Don't block the request path
4. **Test thoroughly**: Validate before production
5. **Monitor metrics**: Watch for failures and latency

## Next Steps

- [Clustering](clustering.md): Pattern discovery
- [Fine-tuning](finetuning.md): Model distillation
- [API Reference](api.md): Endpoint details
