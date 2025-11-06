# LMDistill - Automated Model Distillation Research Library

**A modular, composable library for researching automated LLM model distillation.**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## Research Question

> **Can we automate end-to-end model distillation (discovery → fine-tuning → validation → deployment) with minimal human intervention while maintaining quality?**

This library provides modular, composable components to investigate:
- Automatic task discovery through semantic clustering
- Dataset generation strategies for fine-tuning
- LLM-as-Judge quality validation frameworks
- A/B testing and safe deployment protocols
- Cost/quality/time trade-offs at scale

---

## Overview

LMDistill is a **research toolkit** for studying automated model distillation. It is designed to be:

- **Modular** - Each component (clustering, evaluation, deployment) is standalone
- **Composable** - Mix and match components for different experiments
- **Framework-agnostic** - Works with OpenAI, Anthropic, HuggingFace, etc.
- **Reproducible** - Config-driven experiments with versioning
- **Extensible** - Easy to implement new algorithms and strategies

**Target users:** ML researchers, academic labs, industry research teams

---

## Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/lmdistill-rs.git
cd lmdistill-rs

# Build the binary
cargo build --release

# Binary located at: ./target/release/lmdistill
```

### Basic Usage

#### Single Machine (Development)

```bash
# Set API key
export OPENAI_API_KEY=sk-...

# Run in all-in-one mode (proxy + workers)
./target/release/lmdistill all-in-one --bind 127.0.0.1:8000 --num-workers 4
```

#### Distributed Deployment

```bash
# Machine 1: Proxy
./target/release/lmdistill proxy --bind 0.0.0.0:8000

# Machine 2: Clustering worker
./target/release/lmdistill worker --worker-type cluster --proxy 10.0.1.100:8000

# Machine 3: Judge worker
./target/release/lmdistill worker --worker-type judge --proxy 10.0.1.100:8000
```

#### Use with OpenAI SDK

```python
import openai

# Point to LMDistill proxy
client = openai.OpenAI(
    api_key="sk-...",
    base_url="http://localhost:8000/v1"  # LMDistill proxy
)

# Use as normal - LMDistill transparently optimizes
response = client.chat.completions.create(
    model="gpt-4",
    messages=[{"role": "user", "content": "Classify sentiment: I love this!"}]
)
```

### Module-by-Module Usage

```python
# 1. Collect data
from lmdistill.collector import TrafficCollector

collector = TrafficCollector(storage="data.db")
collector.record(prompt="Classify: I love this!", response="positive")

# 2. Discover clusters
from lmdistill.discovery import SemanticClusterer

clusterer = SemanticClusterer(algorithm="hdbscan")
clusters = clusterer.fit(collector.get_prompts())

# 3. Generate datasets
from lmdistill.dataset import DatasetGenerator

generator = DatasetGenerator(max_samples=1000)
dataset = generator.generate(cluster=clusters[0])

# 4. Fine-tune
from lmdistill.finetuning import FineTuningManager

manager = FineTuningManager(provider="openai")
job = manager.submit(base_model="gpt-4o-mini", training_file=dataset)

# 5. Evaluate
from lmdistill.evaluation import LLMJudge

judge = LLMJudge(judge_model="gpt-4o-mini")
results = judge.evaluate_batch(
    test_set=dataset.validation,
    teacher_model="gpt-4",
    student_model=job.model_id
)

print(f"Pass rate: {results.pass_rate:.1%}")
print(f"Cost savings: {results.cost_reduction:.1%}")
```

---

## Architecture

### Modular Pipeline

```
┌────────────────────────────────────────────────────┐
│                  LMDistill Pipeline                │
└────────────────────────────────────────────────────┘

1. Collector          →  Capture LLM traffic
   ├─ Storage backends (DuckDB, Postgres, SQLite)
   └─ Sampling strategies

2. Discovery          →  Semantic clustering
   ├─ Embedding models (Sentence-BERT, OpenAI, etc.)
   ├─ Clustering (HDBSCAN, K-means, DBSCAN)
   └─ LLM-based labeling

3. Dataset Generator  →  Training data
   ├─ Sampling strategies (diverse, random, representative)
   ├─ Format conversion (OpenAI, Anthropic, HF)
   └─ Validation splits

4. Fine-Tuning        →  Model training
   ├─ Provider adapters (OpenAI, Anthropic, Together, etc.)
   ├─ Hyperparameter sweeps
   └─ Job monitoring

5. Evaluation         →  Quality validation
   ├─ LLM-as-Judge
   ├─ Human evaluation interface
   └─ Metrics (pass rate, scores, confidence)

6. Deployment         →  A/B testing
   ├─ Traffic routing
   ├─ Statistical testing
   └─ Auto-promotion

7. Analysis           →  Results & visualization
   ├─ Cost/quality plots
   ├─ Statistical significance
   └─ LaTeX/Markdown exports
```

---

## Core Modules

| Module | Purpose | Key Features |
|--------|---------|--------------|
| **collector** | Traffic collection | Multiple storage backends, sampling |
| **discovery** | Semantic clustering | Multiple algorithms, LLM labeling |
| **dataset** | Dataset generation | Smart sampling, format conversion |
| **finetuning** | Fine-tuning orchestration | Provider-agnostic, hyperparameter tuning |
| **evaluation** | Quality validation | LLM-as-Judge, human eval interface |
| **deployment** | A/B testing | Traffic routing, statistical tests |
| **experiments** | Experiment runner | Config-driven, reproducible |
| **analysis** | Results analysis | Plots, stats, paper exports |

See [docs/MODULES.md](docs/MODULES.md) for detailed API documentation.

---

## Research Contributions

### 1. Automatic Task Discovery

**Novel contribution:** Unsupervised clustering of LLM prompts without manual labeling

**Experiments:**
- Compare clustering algorithms (HDBSCAN vs K-means vs DBSCAN)
- Evaluate embedding models (Sentence-BERT vs OpenAI vs domain-specific)
- Human evaluation: cluster coherence vs automated labels

### 2. LLM-as-Judge Framework

**Novel contribution:** Structured evaluation protocol with calibrated confidence

**Experiments:**
- LLM judge vs human annotation agreement
- Multi-judge consensus strategies
- Cost reduction through adaptive sampling

### 3. Automated Distillation Pipeline

**Novel contribution:** End-to-end automation with quality guarantees

**Experiments:**
- Case studies: real production workloads
- Measure: quality retention, cost reduction, time savings
- Long-term: model drift over weeks/months

### 4. Cost-Quality Frontiers

**Novel contribution:** Empirical characterization across task types

**Experiments:**
- Benchmark suite across complexity levels
- Identify breaking points (when quality degrades)
- Decision framework: given task, recommend model

See [docs/research/RESEARCH_OVERVIEW.md](docs/research/RESEARCH_OVERVIEW.md) for details.

---

## Example Experiments

### Experiment 1: Clustering Algorithm Comparison

```yaml
# experiments/configs/clustering_comparison.yaml
name: clustering_comparison
data:
  source: sharegpt_dataset
  n_samples: 10000

discovery:
  embedding_model: all-MiniLM-L6-v2
  algorithms:
    - hdbscan
    - kmeans
    - dbscan

evaluation:
  metrics:
    - silhouette_score
    - davies_bouldin_index
    - human_coherence
```

**Run:**
```bash
python -m lmdistill.experiments run experiments/configs/clustering_comparison.yaml
```

### Experiment 2: Dataset Size Ablation

```yaml
# experiments/configs/dataset_size_ablation.yaml
name: dataset_size_ablation
finetuning:
  base_model: gpt-4o-mini-2024-07-18
  dataset_sizes: [100, 500, 1000, 5000]

evaluation:
  test_set_size: 200
  judge_model: gpt-4o-mini
```

### Experiment 3: End-to-End Pipeline

```yaml
# experiments/configs/end_to_end.yaml
name: sentiment_classification_distillation
pipeline:
  - collect
  - discover
  - generate_dataset
  - finetune
  - evaluate
  - deploy
```

See [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) for more examples.

---

## Datasets

LMDistill works with public and custom datasets:

### Supported Public Datasets

- **ShareGPT** - User conversations with ChatGPT
- **Anthropic HH** - Helpful and harmless assistant conversations
- **OpenAssistant** - Multilingual assistant conversations
- **Dolly-15K** - Instruction-following dataset
- **Custom** - Bring your own production data

See [docs/DATASETS.md](docs/DATASETS.md) for data preparation guides.

---

## Reproducibility

### Config-Driven Experiments

All experiments are defined in YAML configs:

```yaml
# experiments/configs/my_experiment.yaml
name: my_experiment
version: 1.0
seed: 42

data:
  source: collected_data.db
  date_range: [2024-10-01, 2024-10-07]

discovery:
  embedding_model: all-MiniLM-L6-v2
  clustering: hdbscan

# ... (full config)
```

**Version control:** Commit configs to track experiments

**Reproducibility:** Same config → same results (with seed)

---

## Results & Analysis

### Automated Reports

Each experiment generates:
- `clusters.json` - Discovered clusters
- `evaluation_results.json` - Quality metrics
- `ab_test_stats.json` - Deployment stats
- `final_report.md` - Human-readable summary

### Visualization

```python
from lmdistill.analysis import ExperimentAnalyzer

analyzer = ExperimentAnalyzer.load("experiments/results/my_experiment_v1/")

# Generate plots
analyzer.plot_cluster_distribution()
analyzer.plot_cost_vs_quality()
analyzer.plot_ab_test_timeline()

# Statistical tests
analyzer.significance_test()

# Export for paper
analyzer.to_latex("results.tex")
```

---

## Documentation

- **[Documentation Index](docs/README.md)** - Complete documentation guide
- **[Research Overview](docs/research/RESEARCH_OVERVIEW.md)** - Research questions & contributions
- **[Pipeline Guide](docs/architecture/PIPELINE.md)** - End-to-end workflow
- **[Usage Guide](docs/getting-started/USAGE.md)** - How to use LMDistill-rs
- **[Implementation Guide](docs/development/IMPLEMENTATION.md)** - Implementation details
- **[Architecture Notes](docs/archive/ARCHITECTURE.md)** - Original proxy design (archived)

---

## Directory Structure

```
lmdistill-rs/
├── crates/                      # Rust workspace
│   ├── lmdistill-core/         # Core types and errors
│   ├── lmdistill-storage/      # Storage layer (sled + rkyv)
│   ├── lmdistill-router/       # Semantic routing (fastembed + usearch)
│   ├── lmdistill-plugin/       # Rhai plugin system
│   ├── lmdistill-worker/       # Background workers
│   └── lmdistill-proxy/        # Main binary
│       └── src/
│           ├── main.rs         # Entry point
│           ├── cli.rs          # CLI argument parsing
│           └── modes/          # Operational modes
│               ├── proxy.rs    # HTTP server mode
│               ├── worker.rs   # Background processing mode
│               └── all_in_one.rs # Single-machine mode (forking)
│
├── experiments/                 # Experiment artifacts
│   ├── configs/                # Experiment configs (YAML)
│   ├── notebooks/              # Analysis notebooks
│   └── results/                # Experiment outputs
│
├── docs/                           # Documentation
│   ├── README.md                  # Documentation index
│   ├── getting-started/           # User guides
│   │   └── USAGE.md              # How to use LMDistill-rs
│   ├── development/               # Development docs
│   │   ├── IMPLEMENTATION.md     # Implementation guide
│   │   ├── PROJECT_STATUS.md     # Project status
│   │   ├── TEST_SUMMARY.md       # Test coverage
│   │   └── CHANGELOG.md          # Version history
│   ├── architecture/              # System design
│   │   ├── ARCHITECTURE_NOTES.md # Single binary design
│   │   ├── PIPELINE.md           # Pipeline guide
│   │   └── RHAI_PLUGIN_DESIGN.md # Plugin system
│   ├── features/                  # Feature docs
│   │   ├── FINETUNING_WORKER.md  # Fine-tuning worker
│   │   └── UPGRADE_SUMMARY.md    # Recent upgrades
│   ├── research/                  # Research docs
│   │   └── RESEARCH_OVERVIEW.md  # Research questions
│   └── archive/                   # Historical docs
│       └── ARCHITECTURE.md       # Original architecture
│
└── Cargo.toml                     # Workspace manifest
```

---

## Contributing

We welcome contributions from the research community!

### Areas for Contribution

- **New clustering algorithms** - Implement in `lmdistill/discovery/`
- **Alternative evaluation methods** - Beyond LLM-as-Judge
- **New datasets** - Add loaders in `lmdistill/datasets/`
- **Experiment configs** - Share interesting experiments
- **Analysis methods** - New plots, statistical tests

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

---

## Citation

If you use LMDistill in your research, please cite:

```bibtex
@software{lmdistill2024,
  title={LMDistill: Automated Model Distillation Research Library},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/lmdistill-rs}
}
```

---

## License

MIT License - see [LICENSE](LICENSE) for details.

---

## Related Work

### Model Distillation
- Hinton et al. (2015) - Distilling the Knowledge in a Neural Network
- Sanh et al. (2019) - DistilBERT
- FrugalGPT (2023) - Cascade-based model selection

### LLM Evaluation
- Zheng et al. (2023) - Judging LLM-as-a-Judge
- AlpacaEval, MT-Bench
- G-Eval, PromptBench

### Clustering & Topic Modeling
- McInnes et al. (2017) - HDBSCAN
- Grootendorst (2022) - BERTopic
- Reimers & Gurevych (2019) - Sentence-BERT

---

## Acknowledgments

This research builds on insights from:
- OpenAI's fine-tuning research
- Model distillation literature (Hinton et al.)
- LLM evaluation frameworks (AlpacaEval, MT-Bench)
- Production ML systems research

---

## Contact

- **Issues:** [GitHub Issues](https://github.com/yourusername/lmdistill-rs/issues)
- **Discussions:** [GitHub Discussions](https://github.com/yourusername/lmdistill-rs/discussions)
- **Email:** your.email@university.edu

---

**LMDistill: Making automated model distillation research accessible and reproducible.**
