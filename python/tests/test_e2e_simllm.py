"""End to end without keys: simllm is the OpenAI-compatible teacher, the fake Tinker
client and the local mock fine-tuning API stand in for the training services.

Runs when ``SIMLLM_BIN`` points at a simllm binary (or ``simllm`` is on PATH);
CI downloads the release binary. Skipped otherwise.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from lmdistill.cli import main
from lmdistill.jobs import JobStore
from lmdistill.testing import mock_server

from .conftest import write_config

SIMLLM = os.environ.get("SIMLLM_BIN") or shutil.which("simllm")
pytestmark = pytest.mark.skipif(not SIMLLM, reason="simllm binary not available (set SIMLLM_BIN)")

SIMLLM_CONFIG = """
server: {{listen: 127.0.0.1:{port}, seed: 7}}
storage: {{path: {data}}}
profiles:
  - name: gpt-4
    protocol: openai
    model_family: chat
    latency:
      ttft_ms: {{dist: lognormal, p50: 5, p95: 10}}
      itl_ms: {{dist: normal_pos, mean: 0.2, jitter_pct: 20}}
    tokens:
      input_overhead_tokens: 12
      output_len_tokens: {{dist: negbin, mean: 30, dispersion: 0.4}}
observability:
  otel: {{enabled: false, endpoint: http://127.0.0.1:1}}
  prometheus: {{enabled: false, listen: 127.0.0.1:0}}
bots:
  - {{name: default, weight: 1.0, prompt_set: helpdesk}}
"""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture
def simllm(tmp_path: Path) -> Iterator[str]:
    port = free_port()
    cfg = tmp_path / "simllm.yaml"
    cfg.write_text(SIMLLM_CONFIG.format(port=port, data=tmp_path / "simllm-data"))
    assert SIMLLM is not None
    log = (tmp_path / "simllm.log").open("w")
    proc = subprocess.Popen(
        [SIMLLM, "serve", "--config", str(cfg)], stdout=log, stderr=subprocess.STDOUT
    )
    base = f"http://127.0.0.1:{port}/v1"
    try:
        for _ in range(100):
            if proc.poll() is not None:
                raise RuntimeError("simllm exited: " + (tmp_path / "simllm.log").read_text()[-500:])
            try:
                httpx.get(f"{base}/models", timeout=0.5)
                break
            except httpx.HTTPError:
                time.sleep(0.1)
        yield base
    finally:
        proc.terminate()
        proc.wait(timeout=10)
        log.close()


@pytest.fixture
def mock_api() -> Iterator[str]:
    server = mock_server.serve("127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    finally:
        server.shutdown()
        server.server_close()


def test_generate_train_export_eval(
    tmp_path: Path,
    simllm: str,
    mock_api: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    prompts = tmp_path / "prompts.jsonl"
    questions = [f"Customer question {i}: where is order {1000 + i}?" for i in range(16)]
    prompts.write_text(
        "".join(
            json.dumps({"messages": [{"role": "user", "content": q}]}) + "\n" for q in questions
        )
    )
    canonical = tmp_path / "canonical.jsonl"

    # 1. the teacher (simllm) answers every prompt
    assert (
        main(
            [
                "dataset",
                "generate",
                "--prompts",
                str(prompts),
                "--base-url",
                simllm,
                "--model",
                "gpt-4",
                "-o",
                str(canonical),
            ]
        )
        == 0
    )
    assert "answered 16/16" in capsys.readouterr().out

    # 2. off-policy SFT on the fake Tinker client
    monkeypatch.setenv("LMDISTILL_TINKER_CLIENT", "lmdistill.testing.fake_tinker:FakeServiceClient")
    cfg = write_config(
        tmp_path,
        f"""
name: orders-sft
base_model: Qwen/Qwen3-8B
dataset: {{path: {canonical}, validation_fraction: 0.25}}
hyperparameters: {{epochs: 2, batch_size: 4}}
""",
    )
    assert main(["--backend", "tinker", "--config", str(cfg)]) == 0
    tinker_job = JobStore().list()[0]
    assert tinker_job.state.value == "succeeded"

    # 3. the same dataset through the OpenAI-shaped job API (local mock)
    monkeypatch.setenv("OPENAI_BASE_URL", mock_api)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-mock")
    cfg2 = write_config(
        tmp_path,
        f"""
name: orders-openai
base_model: gpt-4.1-mini-2025-04-14
dataset: {{path: {canonical}}}
output: {{suffix: orders}}
""",
    )
    assert main(["--backend", "openai", "--config", str(cfg2), "--interval", "0"]) == 0
    out = capsys.readouterr().out
    assert "ft:gpt-4.1-mini-2025-04-14:org-mock:orders" in out
    openai_job = next(j for j in JobStore().list() if j.backend == "openai")

    # 4. ultrallm config for both
    assert main(["export-ultrallm-config", tinker_job.id]) == 0
    assert main(["export-ultrallm-config", openai_job.id]) == 0
    exported = capsys.readouterr().out
    assert "tinker://fake-run-1/sampler_weights/final" in exported and "openai/ft:" in exported

    # 5. eval with simllm standing in for the served student
    code = main(
        [
            "eval",
            openai_job.id,
            "--dataset",
            str(canonical),
            "--base-url",
            simllm,
            "--model",
            "gpt-4",
            "--min-samples",
            "5",
        ]
    )
    assert code in (0, 2)
    assert "evaluated gpt-4 on 16 held-out prompts" in capsys.readouterr().out
