<div align="center">

# lmdistill

**Research automated LLM distillation end to end: capture real traffic, discover the tasks worth distilling, and test whether a smaller model can take them over.**

[![CI](https://github.com/goodput-dev/lmdistill/actions/workflows/ci.yml/badge.svg)](https://github.com/goodput-dev/lmdistill/actions/workflows/ci.yml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-lmdistill.goodput.dev-c6ef3a.svg)](https://lmdistill.goodput.dev)

[Website](https://lmdistill.goodput.dev) · [Docs](https://lmdistill.goodput.dev/docs/) · [Install](#install) · [Quickstart](#quickstart-in-60-seconds) · [Part of Goodput OSS](https://github.com/goodput-dev)

</div>

lmdistill is a research framework for one question:

> **Can end-to-end model distillation (discovery, dataset generation, fine-tuning, validation, deployment) run with minimal human intervention while keeping quality?**

Today the repository is a Rust workspace that implements the front half of that pipeline: an OpenAI-compatible capture proxy that records every request and response, a task-discovery job that embeds captured prompts and clusters them, and worker modules for LLM-as-judge scoring and fine-tuning orchestration. The [Roadmap](#roadmap) describes where the framework is going.

<p align="center">
  <img src="docs/assets/hero.png" alt="Terminal: lmdistill proxy starts with a config whose OpenAI credentials point at a local simllm server, creates the default tenant in observation mode and loads the fastembed embedding model; a curl chat completion for gpt-4 goes through the proxy and returns token usage, and the Prometheus metric lmdistill_observations_recorded for the default tenant reads 1" width="860">
</p>

## Why lmdistill

- **Study real workloads, not benchmarks:** put the proxy in front of an application and every chat completion is stored as an observation (request, response, model, latency, tenant) in an embedded sled database.
- **Find candidate tasks without labelling:** the discovery job embeds captured prompts with `all-MiniLM-L6-v2` and clusters them with hierarchical DBSCAN, giving each cluster keywords, a size and a priority score.
- **Run experiments offline:** point the proxy's upstream at [simllm](https://github.com/goodput-dev/simllm) and generate traffic with the bundled simulator, so experiments need no API keys and cost nothing.
- **Extend it where the research is:** hooks for routing, judging and synthetic data are scriptable in Rhai, and each stage is a separate crate you can swap or call directly.

## Install

```bash
# Prebuilt binary (Linux x86_64/aarch64 with glibc 2.35+, macOS x86_64/arm64), checksum-verified
curl -fsSL https://raw.githubusercontent.com/goodput-dev/lmdistill/main/install.sh | sh

# Homebrew
brew install goodput-dev/tap/lmdistill

# Docker (runs all-in-one on port 8000)
docker pull ghcr.io/goodput-dev/lmdistill:latest

# From source (needs Rust, cmake and OpenSSL headers)
cargo install --locked --git https://github.com/goodput-dev/lmdistill lmdistill
```

Release archives and their `.sha256` files are on the [releases page](https://github.com/goodput-dev/lmdistill/releases). The first start downloads the `all-MiniLM-L6-v2` embedding model (about 90 MB) into `.fastembed_cache/`, or into `$FASTEMBED_CACHE_DIR` when set. Full guide: [lmdistill.goodput.dev/docs/install/](https://lmdistill.goodput.dev/docs/install/).

## Quickstart in 60 seconds

You need Rust (stable), Python 3 with `requests`, and an upstream that speaks the OpenAI API. The commands below use simllm so no key is needed; to use OpenAI instead, drop `base_url` and set `api_key: "${OPENAI_API_KEY}"`.

```bash
# 1. Build lmdistill and simllm
git clone https://github.com/goodput-dev/lmdistill.git
git clone https://github.com/goodput-dev/simllm.git
(cd simllm && cargo build --release -p simllm-server)
cd lmdistill && cargo build --release

# 2. Start simllm as the upstream (127.0.0.1:39080)
../simllm/target/release/simllm serve --config scripts/screenshots/simllm.yaml &

# 3. Start the capture proxy (127.0.0.1:39000); its config points the "openai" upstream at simllm
mkdir -p conf && cp scripts/screenshots/lmdistill.yaml conf/
./target/release/lmdistill --config conf/lmdistill.yaml proxy --bind 127.0.0.1:39000 &

# 4. Send traffic through it, as any OpenAI client would
curl -s localhost:39000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"gpt-4","messages":[{"role":"user","content":"Translate good morning to French"}]}'
python3 demo/simulate_traffic.py --url http://127.0.0.1:39000 --requests 300 --delay 0
```

The first start downloads the embedding model into `.fastembed_cache/`. The simulator sends five task families (FAQ, code, translation, summarisation, creative writing) through the proxy:

<p align="center">
  <img src="docs/assets/traffic.png" alt="Terminal: demo/simulate_traffic.py sends 300 requests through the lmdistill proxy at 127.0.0.1:39000; all 300 succeed with a median latency of about 125 ms, and the pattern distribution shows faq, code, translation, summarization and creative prompts" width="760">
</p>

Then run task discovery over what was captured and list the clusters:

```bash
./target/release/lmdistill -l error -a http://127.0.0.1:39000 cluster analyze --tenant default
./target/release/lmdistill -l error -a http://127.0.0.1:39000 cluster list --tenant default
```

<p align="center">
  <img src="docs/assets/discovery.png" alt="Terminal: lmdistill cluster analyze triggers a background clustering job; the proxy log shows 301 observations loaded, 301 embeddings of dimension 384, hierarchical DBSCAN finding two clusters of which one meets the minimum size of 50, and the router index updated; lmdistill cluster list then shows a single cluster of 301 samples with keywords and a priority score" width="860">
</p>

This capture shows a real limitation of the current discovery job: with its default settings it merges the five simulated task families into a single cluster. Separating them reliably is one of the open research questions below.

Stop both servers with `kill %1 %2` when you are done. The captures are regenerated by [`scripts/screenshots/run.sh`](scripts/screenshots/run.sh).

## Features

What runs today:

| Area | What exists | Where |
|---|---|---|
| Capture proxy | OpenAI-compatible `POST /v1/chat/completions` (streaming and non-streaming) and `GET /v1/models`; per-tenant routing via the `X-LMDistill-Tenant` header; upstream chosen by model name and translated to OpenAI, Anthropic, Azure OpenAI or Google Gemini; per-provider `base_url` | `crates/lmdistill-proxy` |
| Storage | Observations, tenants, clusters and fine-tuning jobs in an embedded sled database, JSON-encoded | `crates/lmdistill-storage` |
| Task discovery | fastembed `all-MiniLM-L6-v2` embeddings, hierarchical DBSCAN, keyword labels, size and priority scores; triggered with `lmdistill cluster analyze` or `POST /api/clusters/trigger` | `crates/lmdistill-worker`, `crates/lmdistill-router` |
| Semantic routing | Regex patterns and a usearch nearest-cluster index that can rewrite the requested model when a tenant enables routing | `crates/lmdistill-router` |
| LLM-as-judge | Teacher/student comparison with a structured verdict, using the OpenAI API when `OPENAI_API_KEY` is set and a text-similarity fallback otherwise | `crates/lmdistill-worker/src/judge.rs` |
| Fine-tuning orchestration | Builds JSONL from a cluster's observations and submits, polls and cancels OpenAI fine-tuning jobs | `crates/lmdistill-worker/src/finetuning.rs` |
| Hosted training (Python) | `lmdistill train`: turns captured traffic into a canonical dataset and trains students on Tinker, Fireworks, OpenAI, Together, Amazon Bedrock, Vertex AI, Azure OpenAI and Nebius. SFT on every backend, on-policy distillation on Tinker and Fireworks, DPO where the provider offers it; exports an ultrallm `model_list` entry and scores to LMStore. See [docs/hosted-training.md](docs/hosted-training.md) | `python/` |
| Plugins | Rhai scripts on hooks (`pre_route`, `post_route`, `model_switch_policy`, `judge_override`, synthetic data generation and guard), loaded and reloaded through `lmdistill plugin` or `/api/plugins` | `crates/lmdistill-plugin` |
| Operations | `/health`, Prometheus `/metrics`, management API for tenants and clusters, config hot reload | `crates/lmdistill-proxy` |
| Demo | `demo/simulate_traffic.py` sends real traffic through the proxy; `demo/demo.py` is a scripted terminal walkthrough of the intended pipeline (its numbers are illustrative, not measured) | `demo/` |
| Experiments | `experiments/discovery.py` runs a seeded grid (request count x seed) of capture-then-discover runs against fresh proxies and plots families sent vs clusters found, latency and discovery time | `experiments/` |

Known limitations, measured while preparing this README:

- `lmdistill all-in-one` runs the proxy and workers as tasks in one process. A standalone `lmdistill worker` opens the sled database itself, and sled allows one process per database, so run it only against storage no proxy is using (for example, to cluster a captured database offline).
- The fine-tuning worker requires `OPENAI_API_KEY` and only starts with `all-in-one --num-workers 3` or more, or `worker -w finetune`.
- The judge worker has no student model to compare against yet: it scores each captured response against itself, so its verdicts are a pipeline smoke test, not a quality measurement.
- With the default settings, discovery merges the five simulated task families into one cluster (see `experiments/discovery.py`); separating them is an open research question.
- Streaming requests are forwarded but not stored as observations.
- Each tenant has a `redaction_policy` setting, but it is stored only; prompts are captured in full.
- `experiments/configs/example.yaml` documents the intended experiment format; the runners today are `experiments/discovery.py` and, for hosted training, the files under `python/examples/`.
- Hosted training is tested against mocks, a fake Tinker client and simllm only. No live provider run has been made from this repository; live runs need your own provider keys and are billed by the provider.

## Hosted training

```bash
pip install './python[tinker]'        # or [bedrock], [vertex], [fireworks], [all]
lmdistill export --tenant default -o captures.jsonl
lmdistill train dataset import captures.jsonl -o canonical.jsonl
export TINKER_API_KEY=...            # keys come from env vars only and are never logged
lmdistill train --backend tinker --config python/examples/tinker-on-policy.yaml --dry-run
lmdistill train --backend tinker --config python/examples/tinker-on-policy.yaml
lmdistill train export-ultrallm-config <job>
```

The usage guide is [docs/hosted-training.md](docs/hosted-training.md); the provider survey, capability matrix and design are in [docs/design/hosted-training.md](docs/design/hosted-training.md).

## Roadmap

The project is moving to a Python research core, with the Rust proxy kept as an optional capture sidecar:

- Hosted training backends and recipes landed in `python/` (see Hosted training above); next: a `goodput` backend for Goodput's `/v1/fine-tunes`, judge-gated promotion, and more on-policy teachers.
- Merge [lmdistill-py](https://github.com/goodput-dev/lmdistill-py) into this repository as the core framework: data collection, discovery, dataset generation, fine-tuning, LLM-as-judge evaluation and staged rollout as composable Python modules.
- A config-driven experiment runner for files like `experiments/configs/example.yaml`, with seeded, reproducible runs and result exports.
- Discovery that separates task families reliably, with clustering and embedding-model comparisons as experiments (silhouette, Davies-Bouldin, human coherence).
- Judge calibration against human labels, and multi-judge agreement.
- Reading traces from LMStore as an alternative to the capture proxy.

Research questions the framework is built to answer are in [docs/research/RESEARCH_OVERVIEW.md](docs/research/RESEARCH_OVERVIEW.md).

## How it fits

lmdistill is part of Goodput OSS, an open-source toolkit for running, testing, observing and shrinking LLM workloads.

| tool | what it does |
|---|---|
| **[ultrallm](https://github.com/goodput-dev/ultrallm)** | Run every LLM provider behind one gateway your security team will approve. |
| **[LMStore](https://github.com/goodput-dev/lmstore)** | Store every trace over OTLP and query it with LMQL. |
| **[simllm](https://github.com/goodput-dev/simllm)** | Test your LLM stack without paying for tokens. |
| **lmdistill** | Research automated distillation end to end. |
| **[route-switch](https://github.com/goodput-dev/route-switch)** | Route across providers and let prompts improve themselves. |
| **`goodput` CLI** | Use Goodput's outcome router from the terminal. |

lmdistill turns traffic from proven workloads into candidates for smaller student models; simllm stands in for real providers in its experiments, and the resulting students are served back through ultrallm.

## Docs and configuration

- Documentation: [lmdistill.goodput.dev/docs](https://lmdistill.goodput.dev/docs/) (install, guides, configuration and CLI reference). Older MkDocs pages live in [`documentation/docs/`](documentation/docs/index.md).
- Full configuration reference: [`config.example.yaml`](config.example.yaml) and [`documentation/docs/getting-started/configuration.md`](documentation/docs/getting-started/configuration.md).
- CLI reference: `lmdistill --help`, `lmdistill <command> --help`, and [`documentation/docs/reference/cli.md`](documentation/docs/reference/cli.md).
- Design notes: [`docs/`](docs/README.md).
- Hosted training: [`docs/hosted-training.md`](docs/hosted-training.md) and [`docs/design/hosted-training.md`](docs/design/hosted-training.md).

A minimal tenant that captures traffic and forwards it to an OpenAI-compatible upstream:

```yaml
tenants:
  default:
    name: "Default Tenant"
    mode: "observation"            # observation, analysis, ab_testing, production
    routing_enabled: false
    redaction_policy: "redacted"   # full, redacted, embeddings_only, hashed
    provider_credentials:
      openai:
        api_key: "${OPENAI_API_KEY}"
        base_url: "https://api.openai.com/v1"
```

For Anthropic, Azure or Google credentials set `provider_type` on the entry (`anthropic`, `azure`, `google`); without it an entry is treated as OpenAI-compatible.

## Contributing, security, licence

Issues and pull requests are welcome. Before opening a PR, run what CI runs:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

To release, add a `## [X.Y.Z] - YYYY-MM-DD` section to `CHANGELOG.md` and set the workspace version in `Cargo.toml`, merge to `main`, then tag and push `vX.Y.Z`. The release workflow uses that changelog section as the release notes; without it the GitHub Release and the crates.io publish don't run.

Please report security issues privately through [GitHub security advisories](https://github.com/goodput-dev/lmdistill/security/advisories/new) rather than in public issues.

MIT licence, © Goodput. See [LICENSE](LICENSE).
