# Routing Logic - How LMDistill Decides Which Model to Use

This document explains in detail how LMDistill routes requests to the appropriate model.

## Table of Contents

1. [The Core Challenge](#the-core-challenge)
2. [Multi-Tier Routing Strategy](#multi-tier-routing-strategy)
3. [Semantic Similarity Matching](#semantic-similarity-matching)
4. [Pattern Matching](#pattern-matching)
5. [Confidence Thresholds](#confidence-thresholds)
6. [Edge Cases & Challenges](#edge-cases--challenges)
7. [Provider Interoperability](#provider-interoperability)
8. [User Control](#user-control)
9. [Monitoring Routing Decisions](#monitoring-routing-decisions)

---

## The Core Challenge

### The Problem

From the proxy's perspective, every request looks identical:

```json
POST /v1/chat/completions
{
  "model": "gpt-4",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant"},
    {"role": "user", "content": "Is this review positive: I love this product!"}
  ]
}
```

**Question:** Should this go to:
- Original `gpt-4` ($0.0025/req)?
- Fine-tuned `gpt-4o-mini-ft-sentiment` ($0.0003/req)?
- Fine-tuned `gpt-4o-nano-ft-summarization` ($0.0001/req)?

**Answer:** We need to understand **what the prompt is asking for** by analyzing the content, not just the model name.

---

## Multi-Tier Routing Strategy

LMDistill uses a **waterfall strategy** with multiple routing layers, from fastest to slowest:

```
Request
  ↓
┌─────────────────────────────────────────┐
│ Layer 1: User Hint Header               │ (~0ms)
│   "X-LMDistill-Cluster: sentiment"      │
└─────────────────────────────────────────┘
  ↓ (if no hint)
┌─────────────────────────────────────────┐
│ Layer 2: Optimization Mode Check        │ (~0ms)
│   "X-LMDistill-Mode: fast/balanced/opt" │
└─────────────────────────────────────────┘
  ↓ (if not fast mode)
┌─────────────────────────────────────────┐
│ Layer 3: Pattern Matching               │ (~2ms)
│   Regex on system/user prompts          │
└─────────────────────────────────────────┘
  ↓ (if no pattern match)
┌─────────────────────────────────────────┐
│ Layer 4: Embedding Similarity           │ (~3ms avg; 12-15ms miss)
│   fastembed + usearch nearest neighbor  │
└─────────────────────────────────────────┘
  ↓ (if confidence < threshold)
┌─────────────────────────────────────────┐
│ Layer 5: Fallback to Original Model     │ (~0ms)
└─────────────────────────────────────────┘
```

Each tenant owns its own pattern registry, embedding cache, and `usearch` index. Router configuration lives in sled, enabling hot reloads when tenants adjust thresholds or add provider-specific overrides.

---

## Layer 1: User Hint Header

### Explicit Cluster Specification

Users can explicitly tell the proxy which cluster to use:

```python
response = client.chat.completions.create(
    model="gpt-4",
    messages=[...],
    extra_headers={
        "X-LMDistill-Cluster": "sentiment-classification"
    }
)
```

**Proxy logic:**
```rust
if let Some(cluster_id) = headers.get("X-LMDistill-Cluster") {
    if let Some(cluster) = self.get_cluster(cluster_id) {
        return cluster.optimized_model;
    }
}
```

**Use cases:**
- User knows the task category
- Critical path where routing must be deterministic
- Testing specific fine-tuned models

---

## Layer 2: Optimization Mode

### Three Modes

| Mode | Behavior | Latency | Cost Savings |
|------|----------|---------|--------------|
| `fast` | Skip all routing, passthrough | +0ms | 0% |
| `balanced` | Pattern matching only | +~1-2ms | 40-60% |
| `optimize` | Full routing (patterns + embeddings) | +~3ms avg (≤15ms miss) | 60-80% |

**Header:**
```python
extra_headers={"X-LMDistill-Mode": "optimize"}
```

**Proxy logic:**
```rust
let mode = headers.get("X-LMDistill-Mode").unwrap_or("balanced");

match mode {
    "fast" => return requested_model,  // Bypass entirely
    "balanced" => {
        // Try pattern matching only
        if let Some(cluster) = pattern_match(tenant_id, messages) {
            return cluster.optimized_model;
        }
        return requested_model;
    }
    "optimize" => {
        // Try patterns first, then embeddings
        // (full routing logic)
    }
}
```

---

## Layer 3: Pattern Matching

### Fast Regex-Based Routing

**Idea:** Many prompts follow templates or contain obvious keywords.

**Example patterns:**
```rust
const PATTERNS: &[(&str, &str)] = &[
    ("sentiment", r"(?i)(sentiment|positive or negative|classify.*feeling)"),
    ("summarization", r"(?i)(summarize|summary|tldr|brief overview)"),
    ("translation", r"(?i)(translate|translation).*to (french|spanish|german)"),
    ("extraction", r"(?i)(extract|parse).*from"),
];
```

**Matching logic:**
```rust
fn pattern_match(&self, tenant: TenantId, messages: &[Message]) -> Option<&Cluster> {
    let text = self.extract_prompt_text(tenant, messages);

    for (cluster_id, pattern_regex) in PATTERNS {
        if pattern_regex.is_match(&text) {
            return self.get_cluster(cluster_id);
        }
    }

    None
}
```

**Examples:**

| Prompt (pre-sanitization) | Match | Cluster |
|---------------------------|-------|---------|
| "Classify sentiment: I love this!" | ✅ `sentiment` | sentiment-classification |
| "Summarize this article: ..." | ✅ `summarize` | summarization |
| "Translate to French: Hello" | ✅ `translate.*to french` | translation |
| "What's the capital of France?" | ❌ No match | (fallback to embedding) |

> Matching runs on sanitized text per tenant policy; examples above show raw prompts for clarity.

**Performance:** ~1-2ms (regex is very fast)

---

## Layer 4: Embedding Similarity

### Semantic Matching

When pattern matching fails, use **semantic similarity**.

### Step-by-Step Process

#### Step 1: Extract Relevant Text

```rust
fn extract_prompt_text(&self, tenant: TenantId, messages: &[Message]) -> String {
    let system = messages.iter()
        .find(|m| m.role == "system")
        .map(|m| m.content.as_str())
        .unwrap_or("");

    let user = messages.last()
        .filter(|m| m.role == "user")
        .map(|m| m.content.as_str())
        .unwrap_or("");

    let combined = format!("{}\n\n{}", system, user);
    sanitizer::apply(&combined, tenant.redaction_mode)
        .unwrap_or(combined)
}
```

**Example:**
```
Input messages:
[
  {"role": "system", "content": "You are a sentiment analyzer"},
  {"role": "user", "content": "Is this negative: Awful service"}
]

Extracted text:
"You are a sentiment analyzer\n\nIs this negative: Awful service"
```

---

#### Step 2: Embed the Prompt

```rust
async fn embed_cached(&self, tenant: TenantId, text: &str) -> Arc<Vec<f32>> {
    let key = xxhash64(text.as_bytes());

    if let Some(hit) = self
        .embedding_cache
        .get(&tenant)
        .and_then(|cache| cache.get(&key))
    {
        return Arc::clone(hit);
    }

    let vector = self.fastembed.embed_async([text]).await?.swap_remove(0);
    let arc = Arc::new(vector);

    self.embedding_cache
        .entry(tenant)
        .or_default()
        .put(key, Arc::clone(&arc));

    arc
}
```

**Backend:** `fastembed-rs` (MiniLM/MPNet, CPU or GPU)
- Dimension: 384-768
- Latency: 8-12ms (CPU) / 2-4ms (GPU), batched
- Warm cache hit: <0.2ms

---

#### Step 3: Find Nearest Cluster

```rust
fn find_nearest_cluster(
    &self,
    tenant: TenantId,
    embedding: &[f32],
) -> Option<(ClusterHandle, f32)> {
    let index = self.usearch.get(tenant)?;
    let hit = index
        .search(embedding, /*k=*/3)?
        .into_iter()
        .find(|hit| hit.distance <= self.thresholds.max_distance)?;

    let cluster = self.cluster_lookup.get(&hit.label)?.clone();
    Some((cluster, 1.0 - hit.distance))
}
```

`usearch` returns the nearest neighbors alongside their distance metrics; we convert distance into a similarity score (`1.0 - distance`) for thresholding. Each tenant owns their own index file on disk, allowing isolation and custom tuning.

---

#### Step 4: Check Confidence Threshold

```rust
if let Some((cluster, score)) = find_nearest_cluster(embedding) {
    if score > 0.90 {
        // Very high confidence → use optimized model
        return cluster.optimized_model;
    } else if score > 0.80 {
        // Medium confidence → A/B test (shadow execution)
        return ab_test(cluster.optimized_model, requested_model);
    } else {
        // Low confidence → fallback to original
        return requested_model;
    }
}
```

Background recomputation not only reruns HDBSCAN (Rust crate or C++ helper) on stored embeddings but also summarises requested-model usage and teacher costs per cluster; vector centroids go back into the tenant's `usearch` index while cost/pricing metadata lives in sled so prioritisation and routing thresholds stay up to date without blocking inference.

---

### Example: Semantic Matching in Action

**Historical data (what proxy learned):**
```
Cluster: sentiment-classification
Prompts:
  - "Is this positive: I love this!"
  - "Classify sentiment: Great product"
  - "What's the feeling: Terrible service"
  - ... (15,000 more)

Centroid embedding: [0.123, -0.456, 0.789, ...]
```

**New request arrives:**
```
"Is this review negative: Awful experience"
```

**Routing process:**
```rust
// 1. Extract text
text = "Is this review negative: Awful experience"

// 2. Embed
embedding = embed(text)
// → [0.134, -0.445, 0.801, ...]

// 3. Query usearch index (k = 3)
hits = usearch.search(tenant_index, embedding, 3)
// → [
//      Hit { label: "sentiment-classification", distance: 0.08 },
//      Hit { label: "summarization", distance: 0.57 },
//      ...
//    ]

// 4. Convert distance → similarity (1 - d)
similarity_to_sentiment = 1.0 - 0.08   // 0.92 (very similar!)
similarity_to_summarization = 1.0 - 0.57 // 0.43 (not similar)

// 5. Best match: sentiment (0.92 > 0.90 threshold)
// 6. Route to gpt-4o-mini-ft-sentiment ✓
```

---

## Confidence Thresholds

### Why Thresholds Matter

**Conservative routing** ensures quality is maintained.

### Threshold Levels

| Similarity | Action | Rationale |
|-----------|--------|-----------|
| > 0.90 | Use optimized model | Very confident match |
| 0.80 - 0.90 | A/B test (50/50 split) | Medium confidence, validate first |
| 0.75 - 0.80 | Shadow execution + judge | Low confidence, need validation |
| < 0.75 | Fallback to original model | Too risky, stay safe |

> Similarity is defined as `1.0 - distance` from the tenant's `usearch` index (lower distance → higher similarity).

### A/B Testing vs Shadow Execution

**A/B Testing (0.80–0.90):**
```rust
let take_student = bernoulli(0.5);
let (teacher_res, student_res) = join!(
    call_model(original_model, messages.clone()),
    call_model(optimized_model, messages),
);

let served = if take_student { &student_res } else { &teacher_res };
return served.clone();
```
- Real user sees either teacher or student (50/50 by default).
- Student responses always evaluated by judge; judge sample rate adapts with quality signals (e.g., shrink to 20 % when verdicts are >95 % pass).

**Shadow Execution (0.75–0.80):**
```rust
let teacher_res = call_model(original_model, messages.clone()).await?;

if should_shadow(percent=0.10, budget) {
    let student_res = call_model(optimized_model, messages).await?;
    judge_worker.enqueue(
        sanitize_for_judge(&teacher_res, tenant.redaction_mode),
        sanitize_for_judge(&student_res, tenant.redaction_mode),
    );
}

return teacher_res;
```
- User gets the trusted teacher response.
- Student + judge only run on a sampled subset (baseline 10 %, automatically throttled when tenants hit cost caps or boosted when confidence drops).
- Ensures we gather quality data without doubling cost for every request.

---

## Edge Cases & Challenges

### Challenge 1: Ambiguous Prompts

**Prompt:** "Summarize this review and tell me if it's positive"

This matches BOTH summarization AND sentiment clusters.

**Solution:**
```rust
// Get top 2 matches
let matches = find_all_clusters(embedding);
let top1 = matches[0];
let top2 = matches[1];

if top1.score - top2.score < 0.1 {
    // Too close, ambiguous → use original model (safe)
    return requested_model;
} else {
    // Clear winner
    return top1.cluster.optimized_model;
}
```

**Example:**
```
Similarity to summarization: 0.88
Similarity to sentiment: 0.86
Difference: 0.02 (< 0.1 threshold)
→ Ambiguous, fallback to original model
```

---

### Challenge 2: Novel/Outlier Prompts

**Prompt:** "Translate this to Klingon: Hello world"

No cluster matches (you've never done Klingon translation).

**Solution:**
```rust
let (best_cluster, best_score) = find_nearest_cluster(embedding);

if best_score < 0.75 {
    // Outlier → use original model
    // Optionally: flag for new cluster analysis
    log_outlier(embedding, prompt);
    return requested_model;
}
```

---

### Challenge 3: Multi-Turn Conversations

**Conversation:**
```json
[
  {"role": "user", "content": "What's 2+2?"},
  {"role": "assistant", "content": "4"},
  {"role": "user", "content": "And what about 2+3?"}
]
```

**Question:** How to route this?

**Option A: Latest message only**
```rust
let latest = messages.iter()
    .filter(|m| m.role == "user")
    .last()
    .unwrap();

embed(&latest.content)
```

**Option B: Full conversation context**
```rust
let context = messages.iter()
    .map(|m| m.content)
    .join("\n");

embed(&context)
```

**Recommendation:** Latest user message + system prompt
- Preserves task intent
- Avoids diluting signal with long conversations

---

### Challenge 4: System Prompts

**With system prompt:**
```json
[
  {"role": "system", "content": "You are a sentiment analyzer"},
  {"role": "user", "content": "I love this!"}
]
```

**Without system prompt:**
```json
[
  {"role": "user", "content": "Is this positive: I love this!"}
]
```

**Solution:** Include system prompt in embedding
```rust
let text = format!(
    "{}\n\n{}",
    system_message.unwrap_or(""),
    user_message
);

embed(&text)
```

This provides **stronger signal** for matching.

---

## Layer 5: Fallback

### When to Fallback

- No pattern match
- No cluster match (similarity < 0.75)
- Ambiguous (multiple clusters similar)
- User explicitly requests (`mode: fast`)
- Error in routing logic

**Logic:**
```rust
// Always have a safe fallback
requested_model
```

---

## Provider Interoperability

Routing decisions return a logical target (`tenant/model-alias`). The runtime resolves that alias via a provider registry:
- **InferenceProvider** implementations wrap upstream APIs (OpenAI, Anthropic, vertex AI, self-hosted) and expose a uniform `infer` interface.
- **TrainingProvider** handles fine-tuning lifecycle and publishes new deployment handles back into the registry.
- Tenant configuration in sled binds clusters to provider/model pairs, so routing can mix providers transparently (e.g., sentiment cluster → OpenAI fine-tune, fallback → Anthropic model).
- Tenant configuration in sled binds clusters to provider/model pairs, so routing can mix providers transparently (e.g., sentiment cluster → OpenAI fine-tune, fallback → Anthropic model); cost heuristics pull from the cached LiteLLM pricing table to favour cheaper equivalents when confidence is high.
- For tenants who want to switch base models without fine-tuning, the routing service can ingest advisor outputs (e.g., "map GPT-4 requests in cluster X to GPT-4o") and apply them as overrides once approved.

When the router selects a cluster, it retrieves the provider handle, attaches tenant-scoped credentials, and forwards the call. Provider selection is logged with every observation so background workers can correlate cost, latency, and quality across vendors.

---

## User Control

### Per-Request Control

```python
# Latency-critical: bypass routing
response = client.call(
    messages=[...],
    extra_headers={"X-LMDistill-Mode": "fast"}
)

# Cost-critical: full optimization
response = client.call(
    messages=[...],
    extra_headers={"X-LMDistill-Mode": "optimize"}
)

# Explicit cluster
response = client.call(
    messages=[...],
    extra_headers={"X-LMDistill-Cluster": "sentiment-classification"}
)
```

### Global Configuration

```yaml
# config.yaml
routing:
  default_mode: balanced
  confidence_thresholds:
    high: 0.90
    medium: 0.80
    low: 0.75
  enable_pattern_matching: true
  enable_embedding_matching: true
  embedding_cache_size: 10000
```

---

## Monitoring Routing Decisions

### Metrics to Track

```rust
// Routing strategy used
lmdistill_routing_strategy_total{strategy="pattern"} 1500
lmdistill_routing_strategy_total{strategy="embedding"} 800
lmdistill_routing_strategy_total{strategy="fallback"} 200

// Confidence distribution
lmdistill_routing_confidence{bucket="0.9-1.0"} 600
lmdistill_routing_confidence{bucket="0.8-0.9"} 400
lmdistill_routing_confidence{bucket="0.75-0.8"} 200
lmdistill_routing_confidence{bucket="0.0-0.75"} 300

// Cluster distribution
lmdistill_cluster_requests_total{cluster="sentiment"} 1500
lmdistill_cluster_requests_total{cluster="summarization"} 800
```

### Logging

```json
{
  "level": "info",
  "request_id": "abc123",
  "routing_strategy": "embedding",
  "cluster_id": "sentiment-classification",
  "confidence": 0.92,
  "requested_model": "gpt-4",
  "actual_model": "gpt-4o-mini-ft-sentiment",
  "fallback": false,
  "latency_ms": 12
}
```

### Alerts

**Alert on:**
- Fallback rate > 30% (too many unmatched prompts)
- Low confidence rate > 20% (clusters not well-defined)
- Routing latency > 30ms (performance degradation)

---

## Complete Routing Algorithm

### Pseudocode

```rust
async fn route(mut request: ChatRequest) -> ProviderResponse {
    let sampler = SamplingPlan::for_tenant(request.tenant_id);
    // Layer 1: User hint
    if let Some(cluster_id) = request.headers.get("X-LMDistill-Cluster") {
        if let Some(cluster) = db.get_cluster(cluster_id) {
            return providers.resolve(&cluster.optimized_model)?.infer(&mut request).await?;
        }
    }

    // Layer 2: Mode check
    let mode = request.headers.get("X-LMDistill-Mode").unwrap_or("balanced");
    if mode == "fast" {
        return providers.resolve(&request.model)?.infer(&mut request).await?;
    }

    // Layer 3: Pattern matching
    if let Some(cluster) = pattern_match(request.tenant_id, &request.messages) {
        return providers.resolve(&cluster.optimized_model)?.infer(&mut request).await?;
    }

    if mode == "balanced" {
        return providers.resolve(&request.model)?.infer(&mut request).await?;
    }

    // Layer 4: Embedding similarity
    if mode == "optimize" {
        let sanitized = extract_prompt_text(request.tenant_id, &request.messages);
        let embedding = embed_cached(request.tenant_id, &sanitized).await;
        if let Some((cluster, score)) = find_nearest_cluster(&embedding) {
            let student = &cluster.optimized_model;
            let teacher = &request.model;

            // price-awareness: prefer cheaper student when confidence high & savings positive
            let savings = pricing.delta_per_call(teacher, student);

            if score > 0.90 && savings > 0.0 {
                return providers.resolve(student)?.infer(&mut request).await?;
            } else if score > 0.80 {
                return ab_test(student, teacher, &providers, &mut request, sampler.clone()).await?; // returns whichever model served the user
            } else if score > 0.75 {
                shadow_execute(student, teacher, &providers, &request, sampler.clone()).await?; // async judge; user still gets teacher
                return providers.resolve(teacher)?.infer(&mut request).await?;
            }
        }
    }

    // Layer 5: Fallback
    providers.resolve(&request.model)?.infer(&mut request).await?
}
```

---

## Summary

**Routing is the heart of LMDistill.** It must be:
- ✅ **Fast** - Multi-tier strategy minimizes latency
- ✅ **Accurate** - Semantic matching finds the right cluster
- ✅ **Safe** - Conservative thresholds + fallback to original model
- ✅ **Flexible** - User can control with headers
- ✅ **Observable** - Comprehensive metrics and logging

**Key insight:** Routing is **probabilistic**, not deterministic. Safety comes from conservative thresholds and fallback mechanisms.

---

## Related Documentation

- [Architecture](ARCHITECTURE.md) - Overall system design
- [Latency Analysis](LATENCY.md) - Performance considerations
- [Original Motivation](ORIGINAL_MOTIVATION.md) - Why we built this
