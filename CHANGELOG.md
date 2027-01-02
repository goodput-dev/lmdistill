# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- `--dry-run` now honors individual pricing overrides, merging each field; unknown pricing keys are a config error (#47).

## [0.1.0] - 2026-12-15

### Added

- `lmdistill` single binary with `proxy`, `worker` and `all-in-one` modes. `all-in-one` runs the capture proxy and workers in one process.
- OpenAI-compatible capture proxy (`/v1/chat/completions`, streaming and non-streaming, and `/v1/models`) with per-tenant routing and upstream translation to OpenAI, Anthropic, Azure OpenAI and Google Gemini.
- Task discovery: local embeddings, hierarchical DBSCAN clustering, keyword labels and priority scores (`lmdistill cluster analyze`).
- LLM-as-judge and OpenAI fine-tuning orchestration workers, Rhai plugins on routing and judging hooks, Prometheus metrics and a management API.
- `lmdistill train` (Python): hosted training of student models on Tinker, Fireworks, OpenAI, Together, Amazon Bedrock, Vertex AI, Azure OpenAI and Nebius (#7).
- Prebuilt binaries for Linux and macOS (x86_64 and arm64), `install.sh`, and a multi-arch image at `ghcr.io/goodput-dev/lmdistill` (#5).
- `experiments/discovery.py`, a seeded experiment that measures how well discovery separates task families (#5).

### Security

- Updated `lru` to 0.16.3 in `lmdistill-router` (GHSA-rhfx-m35p-ff5j) (#1).

[Unreleased]: https://github.com/goodput-dev/lmdistill/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/goodput-dev/lmdistill/releases/tag/v0.1.0
