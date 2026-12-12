"""OpenAI-shaped fine-tuning APIs, mocked with respx. Fixtures follow the documented
``file`` and ``fine_tuning.job`` objects (developers.openai.com/api/reference/resources/fine_tuning)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from lmdistill import config, dataset
from lmdistill.backends.openai_ft import AzureOpenAIBackend, NebiusBackend, OpenAIFineTuningBackend
from lmdistill.errors import BackendError, ConfigError
from lmdistill.jobs import JobRecord, JobState, JobStore

from .conftest import write_config

API = "https://api.openai.com/v1"


def ft_job(status: str, **extra: Any) -> dict[str, Any]:
    job = {
        "object": "fine_tuning.job",
        "id": "ftjob-abc123",
        "model": "gpt-4.1-mini-2025-04-14",
        "created_at": 1765533600,
        "finished_at": None,
        "fine_tuned_model": None,
        "organization_id": "org-123",
        "result_files": [],
        "status": status,
        "validation_file": None,
        "training_file": "file-train",
        "trained_tokens": None,
        "error": None,
        "seed": 7,
        "method": {"type": "supervised", "supervised": {"hyperparameters": {"n_epochs": 3}}},
        "metadata": {"lmdistill_job": "x"},
    }
    job.update(extra)
    return job


def file_obj(file_id: str, name: str) -> dict[str, Any]:
    return {
        "id": file_id,
        "object": "file",
        "bytes": 1200,
        "created_at": 1765533600,
        "filename": name,
        "purpose": "fine-tune",
    }


def make_cfg(tmp_path: Path, canonical: Path, recipe: str = "sft") -> config.ExperimentConfig:
    return config.load(
        write_config(
            tmp_path,
            f"""
name: support
recipe: {recipe}
base_model: gpt-4.1-mini-2025-04-14
dataset: {{path: {canonical}, validation_fraction: 0.25}}
hyperparameters: {{epochs: 3, beta: 0.1, learning_rate_multiplier: 1.5, seed: 7}}
output: {{suffix: support}}
""",
        )
    )


def new_job(backend: str, cfg: config.ExperimentConfig) -> JobRecord:
    store = JobStore()
    return store.save(
        JobRecord(
            id=store.new_id(backend),
            backend=backend,
            name=cfg.name,
            recipe=cfg.recipe,
            base_model=cfg.base_model,
        )
    )


@respx.mock
def test_openai_sft_lifecycle(
    tmp_path: Path, canonical: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    uploads: list[bytes] = []

    def upload(request: httpx.Request) -> httpx.Response:
        uploads.append(request.content)
        assert request.headers["authorization"] == "Bearer sk-test-not-real"
        assert b'name="purpose"\r\n\r\nfine-tune' in request.content
        return httpx.Response(200, json=file_obj(f"file-{len(uploads)}", "x.jsonl"))

    respx.post(f"{API}/files").mock(side_effect=upload)
    create = respx.post(f"{API}/fine_tuning/jobs").mock(
        return_value=httpx.Response(200, json=ft_job("validating_files"))
    )
    states = iter(
        [
            ft_job("running", trained_tokens=1000),
            ft_job(
                "succeeded",
                trained_tokens=4200,
                fine_tuned_model="ft:gpt-4.1-mini-2025-04-14:org:support:abc123",
            ),
        ]
    )
    respx.get(f"{API}/fine_tuning/jobs/ftjob-abc123").mock(
        side_effect=lambda r: httpx.Response(200, json=next(states))
    )
    respx.get(f"{API}/fine_tuning/jobs/ftjob-abc123/events").mock(
        return_value=httpx.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {"object": "fine_tuning.job.event", "message": "Step 10/30: training loss=0.42"}
                ],
                "has_more": False,
            },
        )
    )

    cfg = make_cfg(tmp_path, canonical)
    backend = OpenAIFineTuningBackend(options={})
    prepared = backend.prepare_dataset(cfg, dataset.load(canonical), tmp_path)
    assert set(prepared.files) == {"train", "validation"}
    job = backend.submit(cfg, prepared, new_job("openai", cfg))
    assert len(uploads) == 2
    body = json.loads(create.calls.last.request.content)
    assert body["model"] == "gpt-4.1-mini-2025-04-14"
    assert body["training_file"] == "file-1" and body["validation_file"] == "file-2"
    assert body["method"] == {
        "type": "supervised",
        "supervised": {"hyperparameters": {"n_epochs": 3, "learning_rate_multiplier": 1.5}},
    }
    assert body["suffix"] == "support" and body["seed"] == 7
    assert job.remote_id == "ftjob-abc123" and job.state is JobState.PENDING

    job = backend.refresh(job)
    assert job.state is JobState.RUNNING and job.progress["trained_tokens"] == 1000
    assert job.progress["last_event"].startswith("Step 10/30")
    job = backend.refresh(job)
    assert job.state is JobState.SUCCEEDED
    assert job.result is not None and job.result.model_id.startswith("ft:gpt-4.1-mini")
    assert job.result.serving_base_url == API


@respx.mock
def test_openai_dpo_body_and_cancel(
    tmp_path: Path, canonical: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    respx.post(f"{API}/files").mock(return_value=httpx.Response(200, json=file_obj("file-1", "x")))
    create = respx.post(f"{API}/fine_tuning/jobs").mock(
        return_value=httpx.Response(200, json=ft_job("queued"))
    )
    respx.post(f"{API}/fine_tuning/jobs/ftjob-abc123/cancel").mock(
        return_value=httpx.Response(200, json=ft_job("cancelled"))
    )
    cfg = make_cfg(tmp_path, canonical, "dpo")
    backend = OpenAIFineTuningBackend(options={})
    prepared = backend.prepare_dataset(cfg, dataset.load(canonical), tmp_path)
    rows = [json.loads(line) for line in prepared.files["train"].read_text().splitlines()]
    assert rows and set(rows[0]) == {"input", "preferred_output", "non_preferred_output"}
    assert prepared.report.dropped.get("no preference pair")
    job = backend.submit(cfg, prepared, new_job("openai", cfg))
    method = json.loads(create.calls.last.request.content)["method"]
    assert method["type"] == "dpo" and method["dpo"]["hyperparameters"]["beta"] == 0.1
    job = backend.cancel(job)
    assert job.state is JobState.CANCELLED


@respx.mock
def test_openai_error_message_is_reported_without_key(
    tmp_path: Path, canonical: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    respx.post(f"{API}/files").mock(return_value=httpx.Response(200, json=file_obj("file-1", "x")))
    respx.post(f"{API}/fine_tuning/jobs").mock(
        return_value=httpx.Response(
            400,
            json={
                "error": {
                    "message": "Model gpt-4.1-mini is not available for fine-tuning",
                    "type": "invalid_request_error",
                }
            },
        )
    )
    cfg = make_cfg(tmp_path, canonical)
    backend = OpenAIFineTuningBackend(options={})
    prepared = backend.prepare_dataset(cfg, dataset.load(canonical), tmp_path)
    with pytest.raises(BackendError) as err:
        backend.submit(cfg, prepared, new_job("openai", cfg))
    assert "not available for fine-tuning" in str(err.value) and "400" in str(err.value)
    assert "sk-test-not-real" not in str(err.value)


def test_openai_missing_key(tmp_path: Path, canonical: Path) -> None:
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        OpenAIFineTuningBackend().http()


@respx.mock
def test_azure_uses_v1_path_and_api_key_header(
    tmp_path: Path, canonical: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://acme.openai.azure.com")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "azure-test-key")
    base = "https://acme.openai.azure.com/openai/v1"
    files = respx.post(f"{base}/files").mock(
        return_value=httpx.Response(200, json=file_obj("file-1", "x"))
    )
    create = respx.post(f"{base}/fine_tuning/jobs").mock(
        return_value=httpx.Response(200, json=ft_job("pending"))
    )
    respx.get(f"{base}/fine_tuning/jobs/ftjob-abc123").mock(
        return_value=httpx.Response(
            200, json=ft_job("succeeded", fine_tuned_model="gpt-4.1-mini.ft-abc")
        )
    )
    respx.get(f"{base}/fine_tuning/jobs/ftjob-abc123/events").mock(
        return_value=httpx.Response(200, json={"data": []})
    )
    cfg = make_cfg(tmp_path, canonical)
    backend = AzureOpenAIBackend(options={"training_type": "GlobalStandard"})
    prepared = backend.prepare_dataset(cfg, dataset.load(canonical), tmp_path)
    job = backend.submit(cfg, prepared, new_job("azure", cfg))
    req = files.calls.last.request
    assert req.headers["api-key"] == "azure-test-key" and "authorization" not in req.headers
    body = json.loads(create.calls.last.request.content)
    assert body["trainingType"] == "GlobalStandard" and "metadata" not in body
    job = backend.refresh(job)
    assert job.result is not None and job.result.serving_model is None
    assert any("deployment" in n for n in job.result.notes)


@respx.mock
def test_nebius_lora_hyperparameters(
    tmp_path: Path, canonical: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEBIUS_API_KEY", "nebius-test-key")
    base = "https://api.tokenfactory.nebius.com/v1"
    respx.post(f"{base}/files").mock(return_value=httpx.Response(200, json=file_obj("file-1", "x")))
    create = respx.post(f"{base}/fine_tuning/jobs").mock(
        return_value=httpx.Response(200, json=ft_job("validating_files"))
    )
    cfg = config.load(
        write_config(
            tmp_path,
            f"""
name: n
base_model: Qwen/Qwen3-8B
dataset: {{path: {canonical}}}
hyperparameters: {{epochs: 2, learning_rate: 0.0001, lora_rank: 16, lora_alpha: 32}}
""",
        )
    )
    backend = NebiusBackend(options={})
    prepared = backend.prepare_dataset(cfg, dataset.load(canonical), tmp_path)
    backend.submit(cfg, prepared, new_job("nebius", cfg))
    body = json.loads(create.calls.last.request.content)
    assert body["hyperparameters"] == {
        "n_epochs": 2,
        "lora": True,
        "learning_rate": 0.0001,
        "lora_r": 16,
        "lora_alpha": 32,
    }
