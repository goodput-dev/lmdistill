from __future__ import annotations

import json
import logging
from pathlib import Path

import httpx
import pytest
import respx

from lmdistill.cli import main
from lmdistill.jobs import JobStore, home

from .conftest import write_config

DRY = {
    "tinker": ("Qwen/Qwen3-8B", "create_lora_training_client"),
    "fireworks": ("accounts/fireworks/models/qwen3p6-35b-a3b", "cross_entropy"),
    "openai": ("gpt-4.1-mini-2025-04-14", "/fine_tuning/jobs"),
    "azure": ("gpt-4.1-mini", "$AZURE_OPENAI_ENDPOINT/openai/v1/fine_tuning/jobs"),
    "nebius": ("Qwen/Qwen3-8B", "api.tokenfactory.nebius.com/v1/fine_tuning/jobs"),
    "together": (
        "meta-llama/Meta-Llama-3.1-8B-Instruct-Reference",
        "/v1/fine-tunes/estimate-price",
    ),
    "bedrock": ("amazon.nova-micro-v1:0:128k", "create_model_customization_job"),
    "vertex": ("gemini-2.5-flash", "client.tunings.tune"),
}


@pytest.mark.parametrize("backend", sorted(DRY))
def test_dry_run_every_backend(
    backend: str, tmp_path: Path, canonical: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base, marker = DRY[backend]
    cfg = write_config(
        tmp_path,
        f"""
name: support
base_model: {base}
dataset: {{path: {canonical}, validation_fraction: 0.2}}
hyperparameters: {{epochs: 2}}
""",
    )
    with respx.mock(assert_all_called=False) as router:
        assert (
            main(
                [
                    "--backend",
                    backend,
                    "--config",
                    str(cfg),
                    "--dry-run",
                    "--workdir",
                    str(tmp_path / "out"),
                ]
            )
            == 0
        )
        assert not router.calls  # no network in a dry run
    out = capsys.readouterr().out
    assert "dry run: nothing was uploaded or submitted" in out
    assert marker in out
    assert not (home() / "jobs").exists()


def test_backends_and_jobs(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["backends"]) == 0
    out = capsys.readouterr().out
    assert "tinker" in out and "ON-POLICY" in out
    assert main(["jobs"]) == 0
    assert "no jobs" in capsys.readouterr().out


def test_unknown_job_and_missing_backend(
    tmp_path: Path, canonical: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["status", "nope"]) == 1
    assert "no job 'nope'" in capsys.readouterr().err
    cfg = write_config(tmp_path, f"name: x\nbase_model: m\ndataset: {{path: {canonical}}}\n")
    assert main(["--config", str(cfg)]) == 1
    assert "choose a backend" in capsys.readouterr().err


def test_dataset_import_stats_convert(
    tmp_path: Path, captures: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_file = tmp_path / "canonical.jsonl"
    assert main(["dataset", "import", str(captures), "-o", str(out_file)]) == 0
    assert "4 records (1 multimodal, 1 truncated dropped)" in capsys.readouterr().out
    assert len(out_file.read_text().splitlines()) == 3  # one duplicate prompt removed
    assert main(["dataset", "stats", str(out_file)]) == 0
    stats = capsys.readouterr().out
    assert "teacher logprobs 1" in stats and "clusters" in stats
    assert (
        main(
            [
                "dataset",
                "convert",
                str(out_file),
                "--backend",
                "vertex",
                "--base-model",
                "gemini-2.5-flash",
                "-o",
                str(tmp_path / "v"),
            ]
        )
        == 0
    )
    row = json.loads((tmp_path / "v" / "vertex-train.jsonl").read_text().splitlines()[0])
    assert "contents" in row


def test_dataset_import_from_proxy(
    tmp_path: Path, captures: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with respx.mock:
        route = respx.get("http://127.0.0.1:8000/api/observations/export").mock(
            return_value=httpx.Response(200, content=captures.read_bytes())
        )
        assert (
            main(
                [
                    "dataset",
                    "import",
                    "--from-proxy",
                    "http://127.0.0.1:8000",
                    "--tenant",
                    "acme",
                    "-o",
                    str(tmp_path / "c.jsonl"),
                ]
            )
            == 0
        )
    assert route.calls.last.request.url.params["tenant_id"] == "acme"
    assert "wrote 3 records" in capsys.readouterr().out


@respx.mock
def test_secret_never_printed_or_stored(
    tmp_path: Path,
    canonical: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "sk-test-SECRET-value-123"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    respx.post("https://api.openai.com/v1/files").mock(
        return_value=httpx.Response(200, json={"id": "file-1"})
    )
    respx.post("https://api.openai.com/v1/fine_tuning/jobs").mock(
        return_value=httpx.Response(
            401, json={"error": {"message": f"Incorrect API key provided: {secret}"}}
        )
    )
    cfg = write_config(
        tmp_path, f"name: s\nbase_model: gpt-4.1-mini-2025-04-14\ndataset: {{path: {canonical}}}\n"
    )
    caplog.set_level(logging.DEBUG)
    assert main(["-v", "--backend", "openai", "--config", str(cfg), "--no-wait"]) == 1
    captured = capsys.readouterr()
    assert secret not in captured.out and secret not in captured.err
    assert "Incorrect API key provided: ***" in captured.err
    assert secret not in caplog.text
    for p in (home() / "jobs").glob("*"):
        assert secret not in p.read_text()


@respx.mock
def test_status_cancel_and_export_for_openai_job(
    tmp_path: Path,
    canonical: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    api = "https://api.openai.com/v1"
    respx.post(f"{api}/files").mock(return_value=httpx.Response(200, json={"id": "file-1"}))
    respx.post(f"{api}/fine_tuning/jobs").mock(
        return_value=httpx.Response(200, json={"id": "ftjob-1", "status": "queued"})
    )
    respx.get(f"{api}/fine_tuning/jobs/ftjob-1").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "ftjob-1",
                "status": "succeeded",
                "fine_tuned_model": "ft:gpt-4.1-mini-2025-04-14:acme::xyz",
            },
        )
    )
    respx.get(f"{api}/fine_tuning/jobs/ftjob-1/events").mock(
        return_value=httpx.Response(200, json={"data": []})
    )
    cfg = write_config(
        tmp_path,
        f"name: support bot\nbase_model: gpt-4.1-mini-2025-04-14\ndataset: {{path: {canonical}}}\n",
    )
    assert main(["--backend", "openai", "--config", str(cfg), "--no-wait"]) == 0
    job_id = JobStore().list()[0].id
    capsys.readouterr()
    assert main(["status", job_id]) == 0
    assert "succeeded" in capsys.readouterr().out
    assert main(["export-ultrallm-config", job_id]) == 0
    exported = capsys.readouterr().out
    assert "model_name: support-bot" in exported
    assert "model: openai/ft:gpt-4.1-mini-2025-04-14:acme::xyz" in exported
    assert main(["cancel", job_id]) == 0
    assert "already succeeded" in capsys.readouterr().out
