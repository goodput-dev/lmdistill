#!/usr/bin/env bash
# Regenerate the README screenshots in docs/assets/.
#
# Fully offline: simllm (https://github.com/goodput-dev/simllm) stands in for the OpenAI API,
# so no API keys are needed. The embedding model (all-MiniLM-L6-v2) is downloaded by fastembed
# on first run and cached in .fastembed_cache.
#
# Requires: cargo, curl, jq, python3 with `requests`, a headless Chromium (see termshot.py),
# and a simllm binary (SIMLLM=/path/to/simllm, default: ../simllm/target/release/simllm).
# Ports: simllm on 127.0.0.1:39080, lmdistill on 127.0.0.1:39000.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SHOTS="$ROOT/scripts/screenshots"
ASSETS="$ROOT/docs/assets"
SIMLLM=${SIMLLM:-$ROOT/../simllm/target/release/simllm}
PORT=39000
WORK=$(mktemp -d)
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done; rm -rf "$WORK"; }
trap cleanup EXIT

mkdir -p "$ASSETS"
(cd "$ROOT" && cargo build --release --quiet)
mkdir -p "$WORK/bin"
cp "$ROOT/target/release/lmdistill" "$WORK/bin/"
# Keep the config in its own directory: the hot-reload watcher watches the whole directory.
mkdir -p "$WORK/conf"
cp "$SHOTS/lmdistill.yaml" "$WORK/conf/lmdistill.yaml"
[ -d "$ROOT/.fastembed_cache" ] && ln -s "$ROOT/.fastembed_cache" "$WORK/.fastembed_cache"
export PATH="$WORK/bin:$PATH"
cd "$WORK"

shot() { python3 "$SHOTS/termshot.py" --cwd "$WORK" "$@"; }
prompt() { printf '\033[1;92m$ \033[0;1m%s\033[0m\n' "$1"; }
show() { prompt "$1"; script -qefc "$1" /dev/null; }
wait_http() { for _ in $(seq 1 120); do curl -sf -m1 "$1" >/dev/null && return 0; sleep 0.5; done; return 1; }

# Upstream: simllm, an OpenAI-compatible synthetic provider.
"$SIMLLM" serve --config "$SHOTS/simllm.yaml" --storage "$WORK/simllm-data" > simllm.log 2>&1 &
PIDS+=($!)
wait_http "http://127.0.0.1:39080/health"

# 1. Hero: start the capture proxy, send traffic through it, see it recorded.
PROXY_CMD="lmdistill --config conf/lmdistill.yaml proxy --bind 127.0.0.1:$PORT"
RUST_LOG=info,actix_server=warn lmdistill --config conf/lmdistill.yaml proxy --bind "127.0.0.1:$PORT" > proxy.log 2>&1 &
PIDS+=($!)
wait_http "http://127.0.0.1:$PORT/health"

REQ="curl -s localhost:$PORT/v1/chat/completions -H 'content-type: application/json' -d '{\"model\":\"gpt-4\",\"messages\":[{\"role\":\"user\",\"content\":\"Translate good morning to French\"}]}' | jq '{model, usage}'"
{
  prompt "$PROXY_CMD &"
  grep -v 'config_watcher\|GET /health' proxy.log
  echo
  show "$REQ"
  sleep 1
  show "curl -s localhost:$PORT/metrics | grep '^lmdistill_observations_recorded'"
  echo
} > hero.ansi
shot -o "$ASSETS/hero.png" -t "lmdistill proxy (upstream: simllm)" --cols 120 --max-lines 60 --ansi hero.ansi

# 2. Demo traffic: the simulator sends five task families through the proxy.
{
  prompt "python3 demo/simulate_traffic.py --url http://127.0.0.1:$PORT --requests 300 --delay 0"
  python3 "$ROOT/demo/simulate_traffic.py" --url "http://127.0.0.1:$PORT" --requests 300 --delay 0 \
    | sed 's/.*\r//'
} > traffic.ansi
shot -o "$ASSETS/traffic.png" -t "demo/simulate_traffic.py" --cols 100 --max-lines 45 --ansi traffic.ansi

# 3. Task discovery: embed captured prompts, cluster them, list what was found.
LINES_BEFORE=$(wc -l < proxy.log)
{
  show "lmdistill -l error -a http://127.0.0.1:$PORT cluster analyze --tenant default"
  sleep 3
  echo
  printf '\033[2m# proxy log while the clustering job runs\033[0m\n'
  tail -n +"$((LINES_BEFORE + 1))" proxy.log | grep -E 'clustering|dbscan|router'
  echo
  show "lmdistill -l error -a http://127.0.0.1:$PORT cluster list --tenant default"
  echo
} > discovery.ansi
shot -o "$ASSETS/discovery.png" -t "lmdistill cluster analyze" --cols 120 --max-lines 50 --ansi discovery.ansi

echo "screenshots written to $ASSETS"
