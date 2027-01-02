# Installation

This guide covers how to install LMDistill on your system.

## Prerequisites

- **Rust 1.89+**: LMDistill is written in Rust. The workspace declares `rust-version = "1.89"`
- **OpenSSL**: Required for HTTPS connections
- **pkg-config**: For native dependency linking

### Installing Rust

If you don't have Rust installed:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source ~/.cargo/env
```

Verify the installation:

```bash
rustc --version  # Should be 1.89.0 or later
cargo --version
```

## Building from Source

### Clone the Repository

```bash
git clone https://github.com/goodput-dev/lmdistill.git
cd lmdistill
```

### Build Release Binary

```bash
cargo build --release
```

The binary will be at `target/release/lmdistill`.

### Install Globally (Optional)

```bash
cargo install --path crates/lmdistill-proxy
```

This installs `lmdistill` to `~/.cargo/bin/`.

## Verify Installation

```bash
lmdistill --version
lmdistill --help
```

Expected output:

```
LMDistill - Automated LLM Model Distillation

Usage: lmdistill [OPTIONS] <COMMAND>

Commands:
  proxy       Run proxy server only
  worker      Run worker only
  all-in-one  Run all components (proxy + workers)
  cluster     Cluster management commands
  plugin      Plugin management commands
  help        Print this message or the help of the given subcommand(s)

Options:
  -c, --config <CONFIG>        Configuration file path [default: config.yaml]
  -l, --log-level <LOG_LEVEL>  Log level [default: info]
  -h, --help                   Print help
  -V, --version                Print version
```

## System Requirements

### Minimum Requirements

| Resource | Requirement |
|----------|-------------|
| CPU | 2 cores |
| RAM | 4 GB |
| Disk | 10 GB (for observations) |
| OS | Linux, macOS |

### Recommended for Production

| Resource | Requirement |
|----------|-------------|
| CPU | 4+ cores |
| RAM | 8+ GB |
| Disk | 100+ GB SSD |
| OS | Linux (Ubuntu 22.04+, Debian 12+) |

## Dependencies

LMDistill uses these Rust crates:

| Crate | Purpose |
|-------|---------|
| actix-web | HTTP server |
| tokio | Async runtime |
| sled | Embedded storage |
| fastembed | Local embeddings |
| usearch | Vector similarity search |
| rhai | Plugin scripting |

All dependencies are managed through Cargo and built automatically.

## Troubleshooting

### OpenSSL Not Found

```bash
# Ubuntu/Debian
sudo apt-get install libssl-dev pkg-config

# macOS
brew install openssl
export OPENSSL_DIR=$(brew --prefix openssl)
```

### Build Fails with Memory Error

The embedding model requires significant memory during build:

```bash
# Limit parallel jobs
cargo build --release -j 2
```

### fastembed Download Fails

The embedding model is downloaded on first run. Ensure you have internet access:

```bash
# Pre-download the model
curl -L https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/model.onnx -o ~/.cache/fastembed/model.onnx
```

## Next Steps

Once installed, proceed to the [Quickstart Guide](quickstart.md) to run LMDistill for the first time.
