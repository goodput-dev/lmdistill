# Pipeline Guide - End-to-End Distillation Workflow

This document describes the complete end-to-end pipeline for automated model distillation.

## Overview

The LMDistill pipeline consists of 7 stages:

```
1. Collection  →  2. Discovery  →  3. Dataset  →  4. Fine-Tuning
       ↓                                               ↓
7. Analysis  ←  6. Deployment  ←  5. Evaluation
```

Each stage is modular and can be run independently or as part of an automated workflow.

---

## Stage 1: Data Collection

**Purpose:** Capture LLM request/response pairs

**Input:** Production traffic or dataset

**Output:** Structured database of prompts and responses

### Example

```python
from lmdistill.collector import TrafficCollector, StorageBackend

# Initialize collector
collector = TrafficCollector(
    storage=StorageBackend.duckdb("data/traffic.db"),
    sample_rate=1.0  # 100% for research
)

# Record traffic
collector.record(
    prompt="Classify sentiment: I love this product!",
    response="positive",
    metadata={
        "model": "gpt-4",
        "latency_ms": 234,
        "cost": 0.0025
    }
)

# Query collected data
data = collector.query(
    date_range=("2024-10-01", "2024-10-07"),
    min_samples=1000
)

print(f"Collected {len(data)} samples")
```

### Data Format

```json
{
  "id": "req_123",
  "timestamp": "2024-10-09T12:34:56Z",
  "prompt": "Classify sentiment: I love this!",
  "response": "positive",
  "model": "gpt-4",
  "latency_ms": 234,
  "cost": 0.0025,
  "metadata": {...}
}
```

---

## Stage 2: Semantic Discovery

**Purpose:** Discover task clusters in traffic

**Input:** Prompts from collection stage

**Output:** Labeled clusters with statistics

### Example

```python
from lmdistill.discovery import SemanticClusterer, EmbeddingModel

# Initialize clusterer
clusterer = SemanticClusterer(
    embedding_model=EmbeddingModel.sentence_transformer("all-MiniLM-L6-v2"),
    clustering_algorithm="hdbscan",
    min_cluster_size=100,
    labeling_model="gpt-4o-mini"
)

# Discover clusters
clusters = clusterer.fit(data.prompts)

# Inspect results
for cluster in clusters:
    print(f"\nCluster: {cluster.label}")
    print(f"  Size: {cluster.size}")
    print(f"  Sample prompts:")
    for prompt in cluster.sample_prompts[:3]:
        print(f"    - {prompt}")
    print(f"  Recommended model: {cluster.recommended_model}")
    print(f"  Est. savings: ${cluster.estimated_savings:.2f}/month")
```

### Output Format

```json
{
  "cluster_id": "cluster_0",
  "label": "Sentiment Classification",
  "size": 15000,
  "centroid_embedding": [...],
  "sample_prompts": ["...", "..."],
  "keywords": ["sentiment", "positive", "negative"],
  "complexity_score": 0.2,
  "recommended_model": "gpt-4o-mini-ft",
  "estimated_savings": 675.00
}
```

---

## Stage 3: Dataset Generation

**Purpose:** Create fine-tuning datasets from clusters

**Input:** Cluster + original data

**Output:** Train/validation JSONL files

### Example

```python
from lmdistill.dataset import DatasetGenerator, SamplingStrategy

# Initialize generator
generator = DatasetGenerator(
    sampling_strategy=SamplingStrategy.diverse,
    max_samples=1000,
    validation_split=0.2,
    format="openai"
)

# Generate dataset
dataset = generator.generate(
    cluster=clusters[0],
    data=data
)

# Save
dataset.train.save("datasets/sentiment_train.jsonl")
dataset.validation.save("datasets/sentiment_val.jsonl")

print(f"Training samples: {len(dataset.train)}")
print(f"Validation samples: {len(dataset.validation)}")
```

### Dataset Format (OpenAI)

```jsonl
{"messages": [{"role": "system", "content": "You are a sentiment analyzer"}, {"role": "user", "content": "I love this!"}, {"role": "assistant", "content": "positive"}]}
{"messages": [{"role": "user", "content": "Terrible service"}, {"role": "assistant", "content": "negative"}]}
```

---

## Stage 4: Fine-Tuning

**Purpose:** Train cheaper models on cluster-specific data

**Input:** Training dataset

**Output:** Fine-tuned model

### Example

```python
from lmdistill.finetuning import FineTuningManager, Provider

# Initialize manager
manager = FineTuningManager(
    provider=Provider.openai(api_key="sk-...")
)

# Submit job
job = manager.submit(
    base_model="gpt-4o-mini-2024-07-18",
    training_file=dataset.train,
    validation_file=dataset.validation,
    hyperparameters={
        "n_epochs": 3,
        "learning_rate_multiplier": 1.0
    },
    metadata={"cluster_id": "sentiment_classification"}
)

# Wait for completion
model = manager.wait_for_completion(job.id)

print(f"Fine-tuned model: {model.model_id}")
print(f"Training time: {model.training_time_seconds}s")
print(f"Training cost: ${model.training_cost}")
```

---

## Stage 5: Evaluation

**Purpose:** Validate fine-tuned model quality

**Input:** Fine-tuned model + test set

**Output:** Quality metrics

### Example

```python
from lmdistill.evaluation import LLMJudge, JudgingCriteria

# Initialize judge
judge = LLMJudge(
    judge_model="gpt-4o-mini",
    criteria=JudgingCriteria(
        correctness=True,
        completeness=True,
        format=True
    )
)

# Evaluate
results = judge.evaluate_batch(
    test_set=dataset.validation,
    teacher_model="gpt-4",
    student_model=model.model_id,
    n_samples=200
)

print(f"Pass rate: {results.pass_rate:.1%}")
print(f"Average score: {results.avg_score:.2f}")
print(f"Cost reduction: {results.cost_reduction:.1%}")
print(f"Quality retained: {results.quality_retention:.1%}")
```

### Evaluation Output

```json
{
  "pass_rate": 0.96,
  "avg_score": 0.94,
  "scores": {
    "correctness": 0.95,
    "completeness": 0.93,
    "format": 0.97
  },
  "cost_reduction": 0.88,
  "total_judgments": 200,
  "failed_samples": [...]
}
```

---

## Stage 6: Deployment (A/B Testing)

**Purpose:** Safe gradual rollout with monitoring

**Input:** Fine-tuned model + quality metrics

**Output:** Deployment statistics

### Example

```python
from lmdistill.deployment import ABTest, Router

# Create A/B test
ab_test = ABTest(
    name="sentiment_v1",
    baseline_model="gpt-4",
    variant_model=model.model_id,
    traffic_split=0.1,  # Start at 10%
    duration_days=7
)

# Router
router = Router.from_ab_test(ab_test)

# In production (simulated)
for user_id, prompt in test_requests:
    selected_model = router.select_model(user_id, prompt)
    response = llm_call(selected_model, prompt)
    ab_test.record_outcome(user_id, selected_model, prompt, response)

# Check results
stats = ab_test.get_statistics()
print(f"Statistical significance: p={stats.p_value:.3f}")
print(f"Should promote: {stats.should_promote()}")

# Promote if good
if stats.should_promote():
    ab_test.promote()  # 10% → 50% → 100%
```

---

## Stage 7: Analysis

**Purpose:** Analyze results and generate reports

**Input:** All experiment artifacts

**Output:** Plots, tables, paper-ready exports

### Example

```python
from lmdistill.analysis import ExperimentAnalyzer

# Load experiment
analyzer = ExperimentAnalyzer.load("experiments/results/sentiment_v1/")

# Generate plots
analyzer.plot_cluster_distribution()
analyzer.plot_cost_vs_quality()
analyzer.plot_learning_curves()
analyzer.plot_ab_test_timeline()

# Statistical tests
analyzer.significance_test()

# Export
analyzer.to_latex("results/tables.tex")
analyzer.to_markdown("results/summary.md")
```

---

## End-to-End Automation

Run all stages with one command:

```python
from lmdistill.experiments import ExperimentRunner

runner = ExperimentRunner.from_config("experiments/configs/sentiment.yaml")
results = runner.run()  # Runs all 7 stages

# Access results
print(results.clusters)
print(results.evaluation)
print(results.deployment_stats)
```

### Config Example

```yaml
name: sentiment_distillation
version: 1.0

pipeline:
  - collect
  - discover
  - generate_dataset
  - finetune
  - evaluate
  - deploy
  - analyze

data:
  source: production_traffic.db
  date_range: [2024-10-01, 2024-10-07]

discovery:
  embedding_model: all-MiniLM-L6-v2
  clustering: hdbscan

finetuning:
  provider: openai
  base_model: gpt-4o-mini-2024-07-18

evaluation:
  judge_model: gpt-4o-mini
  n_samples: 200

deployment:
  traffic_split: 0.1
  promotion_criteria:
    min_pass_rate: 0.95
```

---

## Next Steps

- See [MODULES.md](MODULES.md) for detailed API documentation
- See [EXPERIMENTS.md](EXPERIMENTS.md) for running experiments
- See [RESEARCH_OVERVIEW.md](../research/RESEARCH_OVERVIEW.md) for research questions
