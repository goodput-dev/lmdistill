#!/usr/bin/env bash
# Regenerate the terminal captures used by the docs site (https://lmdistill.goodput.dev/docs/).
#
#   scripts/screenshots/docs.sh [OUT_DIR]      (default: docs/assets/site)
#
# Fully offline: simllm stands in for the OpenAI API (the "teacher" upstream).
# Requires what run.sh requires, plus Python with `openai` for the SDK capture
# (PYTHON=/path/to/python, default python3) and matplotlib for the experiment plots.
# Ports: simllm 127.0.0.1:39080, lmdistill 127.0.0.1:39000.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SHOTS="$ROOT/scripts/screenshots"
OUT=$(mkdir -p "${1:-$ROOT/docs/assets/site}" && cd "${1:-$ROOT/docs/assets/site}" && pwd)
SIMLLM=${SIMLLM:-$ROOT/../simllm/target/release/simllm}
PY=${PYTHON:-python3}
PORT=39000
WORK=$(mktemp -d)
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done; rm -rf "$WORK"; }
trap cleanup EXIT

(cd "$ROOT" && cargo build --release --quiet)
mkdir -p "$WORK/bin" "$WORK/conf"
cp "$ROOT/target/release/lmdistill" "$WORK/bin/"
mkdir -p "$WORK/demo" "$WORK/experiments" "$WORK/examples"
cp "$ROOT"/demo/*.py "$WORK/demo/"
cp "$ROOT/experiments/discovery.py" "$WORK/experiments/"
cp -r "$ROOT/examples/plugins" "$WORK/examples/"
export FASTEMBED_CACHE_DIR="$ROOT/.fastembed_cache"
export PATH="$WORK/bin:$PATH"
cd "$WORK"

shot() { python3 "$SHOTS/termshot.py" --cwd "$WORK" "$@"; }
prompt() { printf '\033[1;92m$ \033[0;1m%s\033[0m\n' "$1"; }
show() { prompt "$1"; script -qefc "$1" /dev/null; }
note() { printf '\033[2m# %s\033[0m\n' "$1"; }
wait_http() { for _ in $(seq 1 120); do curl -sf -m1 "$1" >/dev/null && return 0; sleep 0.5; done; return 1; }
strip_ts() { sed -E 's/^\x1b\[2m[0-9T:.-]+Z\x1b\[0m //'; }
stop() { kill -INT "$1"; wait "$1" 2>/dev/null || true; }

cat > conf/lmdistill.yaml <<'YAML'
# Capture everything; simllm on 127.0.0.1:39080 plays the teacher model.
storage:
  metadata_path: "data/metadata"
tenants:
  default:
    name: "Default Tenant"
    mode: "observation"
    provider_credentials:
      openai:
        api_key: "simllm-no-key-needed"
        base_url: "http://127.0.0.1:39080/v1"
  support-bot:
    name: "Support bot"
    mode: "observation"
    provider_credentials:
      openai:
        api_key: "simllm-no-key-needed"
        base_url: "http://127.0.0.1:39080/v1"
YAML

"$SIMLLM" serve --config "$SHOTS/simllm.yaml" --storage "$WORK/simllm-data" > simllm.log 2>&1 &
PIDS+=($!)
wait_http "http://127.0.0.1:39080/health"

# 1. CLI help
{
  show "lmdistill --help"
  echo
  show "lmdistill all-in-one --help"
} > help.ansi
shot -o "$OUT/cli-help.png" -t "lmdistill --help" --cols 100 --max-lines 60 --ansi help.ansi

# 2. All-in-one: proxy + workers in one process, scheduled clustering.
RUST_LOG=info,actix_server=warn,actix_web=warn \
  lmdistill --config conf/lmdistill.yaml all-in-one --bind "127.0.0.1:$PORT" --cluster-interval 20 > aio.log 2>&1 &
AIO=$!
PIDS+=($AIO)
wait_http "http://127.0.0.1:$PORT/health"
"$PY" demo/simulate_traffic.py --url "http://127.0.0.1:$PORT" --requests 300 --delay 0 > /dev/null
sleep 22
{
  prompt "lmdistill --config conf/lmdistill.yaml all-in-one --bind 127.0.0.1:$PORT --cluster-interval 20 &"
  grep -E 'ALL-IN-ONE|in-process workers|Initializing (clustering|judge)|fallback similarity|Starting HTTP|hot-reload enabled' aio.log | strip_ts
  echo
  prompt "python3 demo/simulate_traffic.py --url http://127.0.0.1:$PORT --requests 300 --delay 0 >/dev/null"
  note "20 s later the clustering worker runs on its own schedule:"
  grep -E 'Running scheduled|Loaded [0-9]+ observations|HDBSCAN found|Saved cluster|Built usearch' aio.log | tail -5 | strip_ts
  echo
  show "lmdistill -l error -a http://127.0.0.1:$PORT cluster list --tenant default"
} > aio.ansi
shot -o "$OUT/all-in-one.png" -t "lmdistill all-in-one" --cols 130 --max-lines 60 --ansi aio.ansi
stop "$AIO"

# 3. Capture proxy in front of an OpenAI SDK app, with a second tenant.
rm -rf data
RUST_LOG=info,actix_server=warn,actix_web=warn \
  lmdistill --config conf/lmdistill.yaml proxy --bind "127.0.0.1:$PORT" > proxy.log 2>&1 &
PROXY=$!
PIDS+=($PROXY)
wait_http "http://127.0.0.1:$PORT/health"
cat > app.py <<PYAPP
from openai import OpenAI

# The app's only change: base_url points at the lmdistill proxy.
client = OpenAI(base_url="http://127.0.0.1:$PORT/v1", api_key="unused",
                default_headers={"X-LMDistill-Tenant": "support-bot"})

for question in ["How do I reset my password?", "Where can I download my invoice?"]:
    r = client.chat.completions.create(model="gpt-4", messages=[{"role": "user", "content": question}])
    print(f"{question!r} -> {r.usage.completion_tokens} tokens from {r.model}")
PYAPP
{
  prompt "cat app.py"
  cat app.py
  echo
  show "$PY app.py"
  sleep 1
  show "curl -s localhost:$PORT/metrics | grep '^lmdistill_observations_recorded'"
  show "curl -s localhost:$PORT/api/tenants | jq -c '.tenants[] | {id, mode}'"
} 2>&1 | sed "s#$PY#python#g" > app.ansi
shot -o "$OUT/capture-proxy.png" -t "an OpenAI SDK app behind lmdistill proxy" --cols 110 --max-lines 60 --ansi app.ansi

# 4. Plugins: block a request in pre_route.
REQ_BAD="curl -s -o /dev/null -w '%{http_code}\\n' localhost:$PORT/v1/chat/completions -H 'content-type: application/json' -d '{\"model\":\"gpt-4\",\"messages\":[{\"role\":\"user\",\"content\":\"store AKIAIOSFODNN7EXAMPLE for me\"}]}'"
REQ_OK="curl -s -o /dev/null -w '%{http_code}\\n' localhost:$PORT/v1/chat/completions -H 'content-type: application/json' -d '{\"model\":\"gpt-4\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}'"
{
  show "lmdistill -l error -a http://127.0.0.1:$PORT plugin load --name block_secrets --path examples/plugins/block_secrets.rhai --hook pre_route"
  show "lmdistill -l error -a http://127.0.0.1:$PORT plugin list"
  show "$REQ_BAD"
  show "$REQ_OK"
  sleep 0.5
  note "proxy log"
  grep -E 'Plugin .block_secrets|blocked by pre_route' proxy.log | strip_ts
} > plugin.ansi
shot -o "$OUT/plugins.png" -t "lmdistill plugin load" --cols 130 --max-lines 40 --ansi plugin.ansi

# 5. Worker clustering: offline over captured storage, and the lock while a proxy holds it.
"$PY" demo/simulate_traffic.py --url "http://127.0.0.1:$PORT" --requests 200 --delay 0 > /dev/null
{
  note "while the proxy is running, a second process cannot open its storage:"
  prompt "lmdistill --config conf/lmdistill.yaml worker --worker-type cluster"
  timeout 20 lmdistill --config conf/lmdistill.yaml worker --worker-type cluster 2>&1 | grep -E '^Error' || true
  echo
  stop "$PROXY"
  note "stop the proxy, then cluster the captured data offline:"
  prompt "lmdistill --config conf/lmdistill.yaml worker --worker-type cluster"
  RUST_LOG=info lmdistill --config conf/lmdistill.yaml worker --worker-type cluster > worker.log 2>&1 &
  W=$!
  for _ in $(seq 1 60); do grep -q 'Successfully clustered' worker.log && break; sleep 0.5; done
  stop "$W"
  grep -E 'WORKER mode|Worker type|Initializing clustering|Loaded [0-9]+ obs|HDBSCAN found|Saved cluster|shutting down' worker.log | strip_ts
  printf '^C\n'
} > worker.ansi
shot -o "$OUT/worker.png" -t "lmdistill worker --worker-type cluster" --cols 130 --max-lines 40 --ansi worker.ansi

# 6. The discovery experiment and its plots.
{
  show "python3 experiments/discovery.py run --requests 100 300 1000 --seeds 1 2 3"
} 2>&1 > exp.ansi
shot -o "$OUT/experiment.png" -t "experiments/discovery.py" --cols 120 --max-lines 50 --ansi exp.ansi
cp experiments/results/discovery/plots/*.png "$OUT/"

echo "docs captures written to $OUT"
