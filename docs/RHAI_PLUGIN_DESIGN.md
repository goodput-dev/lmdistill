# Rhai Plugin System – Design Proposal

## 1. Overview

To keep LMDistill interoperable with pricing gateways (LiteLLM), evaluation frameworks (TensorZero, Promptfoo, etc.), and observability stacks (Langfuse, HoneyHive, …) we will expose a lightweight, sandboxed scripting layer powered by [Rhai](https://rhai.rs). Operators can drop in scripts that react to high-value lifecycle events—routing decisions, synthetic augmentation, judge verdicts—without forking the proxy or forfeiting safety. This document lays out goals, scope, hook surface, security model, and rollout plan.

## 2. Goals

1. **Pluggable logic:** allow tenants and integrators to inject custom behavior at well-defined extension points (routing, judging, synthetic generation, redaction, model-switch advisories).
2. **Safety & observability:** sandbox execution (no filesystem/network by default), enforce timeouts, and emit metrics/logs per script.
3. **Easy integrations:** give scripts read-only access to internal context (sanitized prompts, cost deltas, cluster stats) plus helper APIs to talk to external systems (e.g., fetch LiteLLM pricing or post to Langfuse) via whitelisted clients.
4. **Operational friendliness:** enable hot reloads, version pinning, audit trails, and deterministic fallbacks on failure.

## 3. Non-goals

- Building a full workflow engine. Scripts should be short decision helpers, not long-running jobs.
- Allowing arbitrary system access. Plugins stay sandboxed; any privileged IO must go through approved adapters.
- Replacing existing features (e.g., synthetic generator) – these remain defaults when no plugin overrides exist.

## 4. Core Use Cases

| Use Case | Description |
|----------|-------------|
| **Cost-aware overrides** | Leverage LiteLLM pricing JSON + tenant heuristics to fine-tune routing or issue model-switch requests. |
| **Judge augmentation** | Call TensorZero or custom scoring heuristics and override LLM-as-judge verdicts for special cases. |
| **Synthetic generation policies** | Provide tenant-specific prompt templates (multi-lingual, adversarial) or rejection rules. |
| **Redaction extensions** | Plug in enterprise PII services (e.g., AWS Macie) before data persistence. |
| **Observability hooks** | Send enriched events to Langfuse/HoneyHive, add trace annotations, or trigger alerts. |

## 5. Hook Surface

We expose strongly typed contexts to Rhai scripts. Each hook runs synchronously or asynchronously depending on impact to request latency.

| Hook | Trigger | Execution | Context | Typical Outcome |
|------|---------|-----------|---------|-----------------|
| `pre_route(request)` | Before routing decision | Sync (critical path) | Sanitized prompt, headers, tenant config, pricing snapshot | Mutate request metadata (e.g., add override or tracing tag) |
| `post_route(request, response)` | After upstream response | Async | Routed model, latency, judge verdict | Emit observability events |
| `model_switch_policy(cluster_stats)` | Advisor run | Async | Cluster volumes, teacher cost/latency, judge health | Return list of recommended mappings |
| `judge_override(candidate)` | Before persisting judge verdict | Async | Teacher/student outputs, sanitized prompt, existing verdict | Replace verdict, enqueue human review, or tag as escalation |
| `synthetic_generator(seed)` | Synthetic builder needs more data | Async | Sanitized prompt, scenario metadata | Return list of new prompts to evaluate with teacher |
| `synthetic_guard(candidate)` | After teacher response | Async | Synthetic prompt+response, judge score | Approve/reject/modify example |
| `sanitize_override(text, meta)` | During PII processing | Sync | Raw text (if allowed), tenant policy | Return sanitized text (or error) |

All contexts are serialized/deserialized between Rust ↔ Rhai and include only sanitized content unless tenant explicitly permits raw access.

## 6. Execution Model

1. **Compilation:** on startup (or hot reload) we load Rhai scripts defined in configuration. Each script registers hook functions by name.
2. **Sandbox:** Rhai `Engine` runs with custom `ModuleResolver` allowing only whitelisted functions (math, string ops, JSON). No direct filesystem or `eval`.
3. **Timeouts:** per-hook execution limit (e.g., 10 ms for sync, 250 ms for async). Exceeding the limit triggers fallback and emits `lmdistill_plugin_timeout_total`.
4. **Fallback policy:** on error/timeout we log the failure, increment metrics, and run default behavior. Optionally, tenants can choose to fail closed (reject request) for certain hooks.
5. **State:** scripts can access a small key/value store (per tenant) persisted via the storage backend under `tenants/{id}/plugins/{script}/state` for lightweight counters.

## 7. Security & Permissions

- **Isolation:** sandbox prevents system IO. For integrations (e.g., call TensorZero API) we expose explicit helper functions like `http_post_safe(url, payload)` that run through our async executor with allow-lists and request signing if needed.
- **Resource caps:** limit memory footprint per script (Rhai AST size + context objects). Large payloads remain truncated/sanitized.
- **Audit trail:** each invocation logs script name, hook, execution time, result hash, and whether fallback was used. We store these for compliance and debugging.
- **Versioning:** scripts have `id`, `version`, and `sha256` fields. Config changes require checksum updates to prevent tampering.

## 8. Configuration & Deployment

Example config fragment (`config.yaml`):

```yaml
plugins:
  enabled: true
  paths:
    - plugins/common.rhai
    - plugins/tenant_acme.rhai
  hooks:
    pre_route: ["common::pre_route"]
    model_switch_policy: ["pricing::advisor"]
    synthetic_generator:
      - name: "acme::multilingual"
        scenarios: ["cluster:support"]
```

Hot reload command:

```bash
lmdctl plugins reload --tenant acme --path plugins/tenant_acme.rhai
```

Failures revert to last known good version. Scripts live alongside config or in S3/consul buckets with signature checks.

## 9. Metrics & Logging

| Metric | Meaning |
|--------|---------|
| `lmdistill_plugin_invocations_total{hook,script,tenant}` | Total executions. |
| `lmdistill_plugin_failures_total{hook,script}` | Errors/timeouts. |
| `lmdistill_plugin_duration_seconds{hook,script}` | Execution time histogram. |
| `lmdistill_plugin_fallback_total{hook}` | Fallbacks triggered. |

Logs include structured entries with script name, tenant, hook, context checksum, and result summary (e.g., “model_switch recommendation count=2”).

## 10. Roadmap Phasing

1. **MVP (routing & advisor):**
   - Implement runtime, sandbox, and config loader.
   - Support `pre_route`, `model_switch_policy`, and `post_route`.
   - Provide helper modules for LiteLLM pricing lookups and structured logging.
2. **Quality hooks:**
   - Add `judge_override` and `synthetic_guard`, integrating with evaluation pipelines.
   - Ship default scripts demonstrating TensorZero integration and adversarial guardrails.
3. **Data pipeline hooks:**
   - Enable `synthetic_generator` plus PII `sanitize_override`.
   - Extend dataset builder to respect synthetic provenance from scripts.
4. **Ecosystem integrations:**
   - Ship pre-baked modules:
     - `lite_llm::pricing` – cached pricing/context helpers, fallback to local catalog.
     - `tensorzero::evaluate` – submit candidate pairs and fetch verdicts.
     - `langfuse::events` / `honeyhive::events` – emit traces and annotations.
   - Publish reference scripts in a `plugins/` repository and keep them versioned with the core release.

## 11. Open Questions

1. **Deterministic execution:** do we need deterministic outcomes across runs (important for audits)? If yes, enforce seeded RNG ops within scripts.
2. **External network access approvals:** which endpoints are allowed? Provide per-tenant allowlists or require signed HTTP adapters?
3. **Debug tooling:** provide dry-run mode to simulate hook outputs without impacting requests?
4. **Script chain limits:** allow multiple scripts per hook; decide merge semantics (e.g., first-success, priority order).
5. **Pre-baked module lifecycle:** how do we ship updates for LiteLLM/TensorZero/Langfuse adapters (semver, auto-update notifications)?

## 12. Next Steps

1. Finalize hook context structs and Rust traits; publish crate `lmdistill_plugin`.
2. Implement sandboxed Rhai runtime with metrics/logging stubs.
3. Build sample scripts for routing, model switch, and judge override, demonstrating integration with LiteLLM pricing and TensorZero.
4. Add documentation/tutorials for operators plus CLI commands (`lmdctl plugins list/deploy/reload`).
