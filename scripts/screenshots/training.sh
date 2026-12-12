#!/usr/bin/env bash
# Regenerate the hosted-training screenshots in docs/assets/train-*.png.
#
# Fully offline and free: simllm stands in for the teacher API, the capture proxy records
# traffic, the bundled fake Tinker client stands in for Tinker, and the bundled mock
# fine-tuning API stands in for OpenAI. No provider is called and no key is needed.
#
# Requires: cargo, curl, uv (or python3 3.10+ with venv), a headless Chromium (see termshot.py),
# and a simllm binary (SIMLLM=/path/to/simllm, default: ../simllm/target/release/simllm).
# Ports: simllm 39080, lmdistill proxy 39000, mock fine-tuning API 39799.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SHOTS="$ROOT/scripts/screenshots"
ASSETS="$ROOT/docs/assets"
SIMLLM=${SIMLLM:-$ROOT/../simllm/target/release/simllm}
PORT=39000
MOCK_PORT=39799
WORK=$(mktemp -d)
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done; rm -rf "$WORK"; }
trap cleanup EXIT

mkdir -p "$ASSETS" "$WORK/bin" "$WORK/conf"
(cd "$ROOT" && cargo build --release --quiet -p lmdistill-proxy)
cp "$ROOT/target/release/lmdistill" "$WORK/bin/"
cp "$SHOTS/lmdistill.yaml" "$WORK/conf/lmdistill.yaml"
[ -d "$ROOT/.fastembed_cache" ] && ln -s "$ROOT/.fastembed_cache" "$WORK/.fastembed_cache"

# The Python training CLI, in a throwaway venv; `lmdistill train` finds it on PATH.
if command -v uv >/dev/null; then
  uv venv --quiet --python 3.12 "$WORK/venv"
  VIRTUAL_ENV="$WORK/venv" uv pip install --quiet -e "$ROOT/python"
else
  python3 -m venv "$WORK/venv"
  "$WORK/venv/bin/pip" install --quiet -e "$ROOT/python"
fi
ln -s "$WORK/venv/bin/lmdistill-train" "$WORK/bin/lmdistill-train"
export PATH="$WORK/bin:$PATH" LMDISTILL_HOME="$WORK/home" RUST_LOG=error
cd "$WORK"

shot() { python3 "$SHOTS/termshot.py" --cwd "$WORK" "$@"; }
prompt() { printf '\033[1;92m$ \033[0;1m%s\033[0m\n' "$1"; }
show() { prompt "$1"; script -qefc "$1" /dev/null; }
wait_http() { for _ in $(seq 1 120); do curl -sf -m1 "$1" >/dev/null && return 0; sleep 0.5; done; return 1; }

"$SIMLLM" serve --config "$SHOTS/simllm.yaml" --storage "$WORK/simllm-data" > simllm.log 2>&1 &
PIDS+=($!)
wait_http "http://127.0.0.1:39080/health"
lmdistill --config conf/lmdistill.yaml proxy --bind "127.0.0.1:$PORT" > proxy.log 2>&1 &
PIDS+=($!)
wait_http "http://127.0.0.1:$PORT/health"
"$WORK/venv/bin/python" -m lmdistill.testing.mock_server --port "$MOCK_PORT" > mock.log 2>&1 &
PIDS+=($!)
sleep 1

# Teacher traffic through the capture proxy: 24 support questions, a few asked twice.
for i in $(seq 1 24); do
  q="Where is my order $((1000 + i % 20))? It was due on day $((i % 20))."
  curl -s "localhost:$PORT/v1/chat/completions" -H 'content-type: application/json' \
    -d "{\"model\":\"gpt-4\",\"messages\":[{\"role\":\"system\",\"content\":\"You are a support agent.\"},{\"role\":\"user\",\"content\":\"$q\"}]}" > /dev/null
done
sleep 1

# 1. Capability matrix.
{ show "lmdistill train backends"; } > backends.ansi
shot -o "$ASSETS/train-backends.png" -t "lmdistill train backends" --cols 112 --max-lines 30 --ansi backends.ansi

# 2. Capture -> canonical dataset.
{
  show "lmdistill -a http://127.0.0.1:$PORT export --tenant default -o captures.jsonl"
  show "lmdistill train dataset import captures.jsonl -o canonical.jsonl"
  show "lmdistill train dataset stats canonical.jsonl"
} > import.ansi
shot -o "$ASSETS/train-import.png" -t "capture -> canonical dataset" --cols 112 --max-lines 40 --ansi import.ansi

# 3. On-policy distillation on the fake Tinker client.
cat > opd.yaml <<'EOF'
name: support-opd
recipe: on_policy_distill
base_model: Qwen/Qwen3-8B
dataset: {path: canonical.jsonl}
hyperparameters: {learning_rate: 0.0005}
distill:
  teacher: {kind: service, model: Qwen/Qwen3-32B}
  steps: 8
  prompts_per_step: 4
  group_size: 2
  max_tokens: 32
EOF
{
  printf '\033[2m# offline: the fake Tinker client stands in for Tinker (no key, no cost)\033[0m\n'
  show "export LMDISTILL_TINKER_CLIENT=lmdistill.testing.fake_tinker:FakeServiceClient"
  export LMDISTILL_TINKER_CLIENT=lmdistill.testing.fake_tinker:FakeServiceClient
  show "lmdistill train --backend tinker --config opd.yaml"
  unset LMDISTILL_TINKER_CLIENT
} > opd.ansi
shot -o "$ASSETS/train-tinker-opd.png" -t "lmdistill train: on-policy distillation (fake Tinker client)" --cols 112 --max-lines 45 --ansi opd.ansi

# 4. Hosted job on the OpenAI-shaped API (local mock), then the ultrallm entry.
cat > sft.yaml <<'EOF'
name: support-small
recipe: sft
base_model: gpt-4.1-mini-2025-04-14
dataset: {path: canonical.jsonl}
hyperparameters: {epochs: 3}
output: {suffix: support}
EOF
{
  printf '\033[2m# offline: OPENAI_BASE_URL points at the bundled mock fine-tuning API\033[0m\n'
  show "export OPENAI_BASE_URL=http://127.0.0.1:$MOCK_PORT/v1 OPENAI_API_KEY=sk-mock"
  export OPENAI_BASE_URL="http://127.0.0.1:$MOCK_PORT/v1" OPENAI_API_KEY=sk-mock
  show "lmdistill train --backend openai --config sft.yaml --interval 1"
  JOB=$(lmdistill-train jobs | awk '$2 == "openai" {print $1; exit}')
  show "lmdistill train export-ultrallm-config $JOB"
} > openai.ansi
shot -o "$ASSETS/train-openai-mock.png" -t "lmdistill train: hosted job (mock OpenAI API)" --cols 112 --max-lines 60 --ansi openai.ansi

echo "screenshots written to $ASSETS"
