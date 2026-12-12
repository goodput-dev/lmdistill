# lmdistill: capture proxy, task discovery and workers in one binary.
#
#   docker run --rm -p 8000:8000 -v lmdistill-data:/data \
#     -v "$PWD/config.yaml:/etc/lmdistill/config.yaml:ro" ghcr.io/goodput-dev/lmdistill
#
# The default command runs `all-in-one` (proxy + clustering + judge workers) on 0.0.0.0:8000.

FROM rust:1-bookworm AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    cmake clang libssl-dev pkg-config \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
# numkong (via usearch) has int8 dot-product kernels GCC rejects on arm64; they are
# off here (the env vars are ignored on amd64). Search uses the NEON f32 kernels.
ENV NK_TARGET_NEONSDOT=0 NK_TARGET_SVESDOT=0
RUN cargo build --release --locked -p lmdistill --bin lmdistill

FROM debian:bookworm-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libssl3 curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 -s /usr/sbin/nologin lmdistill \
    && mkdir -p /data /etc/lmdistill \
    && chown lmdistill:lmdistill /data

COPY --from=builder /app/target/release/lmdistill /usr/local/bin/lmdistill
COPY config.example.yaml /etc/lmdistill/config.example.yaml

USER lmdistill
WORKDIR /data

# Storage paths in the config are relative to /data; the embedding model
# (all-MiniLM-L6-v2, about 90 MB) is downloaded on first start into the cache below.
ENV LMDISTILL_CONFIG=/etc/lmdistill/config.yaml \
    FASTEMBED_CACHE_DIR=/data/.fastembed_cache \
    RUST_LOG=info

VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

ENTRYPOINT ["lmdistill"]
CMD ["all-in-one", "--bind", "0.0.0.0:8000"]
