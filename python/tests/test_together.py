"""Together AI fine-tuning, mocked with respx; fixtures follow docs.together.ai/reference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from lmdistill import config, dataset
from lmdistill.backends.together import TogetherBackend
from lmdistill.errors import BackendError
from lmdistill.jobs import JobRecord, JobState, JobStore

from .conftest import write_config

API = "https://api.together.ai"


def ft(status: str, **extra: Any) -> dict[str, Any]:
    body = {
        "id": "ft-01234567890123456789",
        "status": status,
        "created_at": "2026-12-12T10:00:00.000Z",
        "updated_at": "2026-12-12T10:05:00.000Z",
        "model": "meta-llama/Meta-Llama-3.1-8B-Instruct-Reference",
        "model_output_name": None,
        "n_epochs": 3,
        "training_file": "file-train",
        "events": [],
        "token_count": 850000,
        "total_price": 0,
    }
    body.update(extra)
    return body


def cfg_for(tmp_path: Path, canonical: Path, extra: str = "") -> config.ExperimentConfig:
    return config.load(
        write_config(
            tmp_path,
            f"""
name: support
base_model: meta-llama/Meta-Llama-3.1-8B-Instruct-Reference
dataset: {{path: {canonical}}}
hyperparameters: {{epochs: 3, learning_rate: 0.00001, lora_rank: 8, lora_alpha: 16}}
output: {{suffix: support}}
{extra}
""",
        )
    )


def new_job(cfg: config.ExperimentConfig) -> JobRecord:
    store = JobStore()
    return store.save(
        JobRecord(
            id=store.new_id("together"),
            backend="together",
            name=cfg.name,
            recipe=cfg.recipe,
            base_model=cfg.base_model,
        )
    )


@respx.mock
def test_together_lifecycle(
    tmp_path: Path, canonical: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TOGETHER_API_KEY", "tg-test-key")
    upload = respx.post(f"{API}/v1/files/upload").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "file-abc",
                "object": "file",
                "filename": "together-train.jsonl",
                "purpose": "fine-tune",
                "processing_status": "PENDING",
            },
        )
    )
    polls = iter(
        [
            {"id": "file-abc", "processing_status": "RUNNING"},
            {
                "id": "file-abc",
                "processing_status": "COMPLETED",
                "validation_report": {"valid": True},
            },
        ]
    )
    respx.get(f"{API}/v1/files/file-abc").mock(
        side_effect=lambda r: httpx.Response(200, json=next(polls))
    )
    respx.post(f"{API}/v1/fine-tunes/estimate-price").mock(
        return_value=httpx.Response(
            200,
            json={
                "estimation_available": True,
                "estimated_total_price": 4.0,
                "allowed_to_proceed": True,
                "user_limit": 1000,
                "estimated_train_token_count": 12000,
                "estimated_eval_token_count": 0,
            },
        )
    )
    create = respx.post(f"{API}/v1/fine-tunes").mock(
        return_value=httpx.Response(200, json=ft("pending"))
    )
    states = iter(
        [
            ft(
                "running",
                steps_completed=5,
                events=[{"message": "Training started", "type": "job_start"}],
            ),
            ft(
                "completed",
                model_output_name="acme/Meta-Llama-3.1-8B-Instruct-Reference-support-1a2b",
                model_object_name="ml_123",
            ),
        ]
    )
    respx.get(f"{API}/v1/fine-tunes/ft-01234567890123456789").mock(
        side_effect=lambda r: httpx.Response(200, json=next(states))
    )

    cfg = cfg_for(tmp_path, canonical)
    backend = TogetherBackend(options={"file_poll_seconds": 0})
    prepared = backend.prepare_dataset(cfg, dataset.load(canonical), tmp_path)
    job = backend.submit(cfg, prepared, new_job(cfg))
    form = upload.calls.last.request.content
    for field in (
        b'name="purpose"\r\n\r\nfine-tune',
        b'name="file_name"',
        b'name="file_type"\r\n\r\njsonl',
    ):
        assert field in form
    body = json.loads(create.calls.last.request.content)
    assert body == {
        "model": "meta-llama/Meta-Llama-3.1-8B-Instruct-Reference",
        "training_file": "file-abc",
        "n_epochs": 3,
        "learning_rate": 1e-05,
        "suffix": "support",
        "training_method": {"method": "sft"},
        "training_type": {"type": "Lora", "lora_r": 8, "lora_alpha": 16},
    }
    assert job.estimate is not None and job.estimate.usd == 4.0
    job = backend.refresh(job)
    assert job.state is JobState.RUNNING and job.progress["last_event"] == "Training started"
    job = backend.refresh(job)
    assert job.state is JobState.SUCCEEDED
    assert job.result is not None
    assert job.result.model_id.startswith("acme/")
    assert job.result.weights_uri == f"{API}/v1/finetune/download?ft_id=ft-01234567890123456789"
    assert any("ml_123" in n for n in job.result.notes)


@respx.mock
def test_together_refuses_over_budget(
    tmp_path: Path, canonical: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TOGETHER_API_KEY", "tg-test-key")
    respx.post(f"{API}/v1/files/upload").mock(
        return_value=httpx.Response(200, json={"id": "file-abc", "processing_status": "COMPLETED"})
    )
    respx.post(f"{API}/v1/fine-tunes/estimate-price").mock(
        return_value=httpx.Response(
            200,
            json={
                "estimation_available": True,
                "estimated_total_price": 55.0,
                "allowed_to_proceed": True,
            },
        )
    )
    create = respx.post(f"{API}/v1/fine-tunes")
    cfg = cfg_for(tmp_path, canonical, "max_cost_usd: 10")
    backend = TogetherBackend(options={})
    prepared = backend.prepare_dataset(cfg, dataset.load(canonical), tmp_path)
    with pytest.raises(BackendError, match="above max_cost_usd"):
        backend.submit(cfg, prepared, new_job(cfg))
    assert not create.called


@respx.mock
def test_together_invalid_file_and_dpo_body(
    tmp_path: Path, canonical: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TOGETHER_API_KEY", "tg-test-key")
    respx.post(f"{API}/v1/files/upload").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "file-bad",
                "processing_status": "INVALID_FORMAT",
                "validation_report": {"valid": False, "error": "line 3: missing messages"},
            },
        )
    )
    cfg = cfg_for(tmp_path, canonical, "recipe: dpo")
    backend = TogetherBackend(options={})
    prepared = backend.prepare_dataset(cfg, dataset.load(canonical), tmp_path)
    assert backend.job_body(cfg, {"train": "f"})["training_method"] == {"method": "dpo"}
    with pytest.raises(BackendError, match="INVALID_FORMAT line 3"):
        backend.submit(cfg, prepared, new_job(cfg))


@respx.mock
def test_together_cancel(tmp_path: Path, canonical: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TOGETHER_API_KEY", "tg-test-key")
    respx.post(f"{API}/v1/fine-tunes/ft-1/cancel").mock(
        return_value=httpx.Response(200, json=ft("cancel_requested", id="ft-1"))
    )
    cfg = cfg_for(tmp_path, canonical)
    job = new_job(cfg)
    job.remote_id = "ft-1"
    job = TogetherBackend(options={}).cancel(job)
    assert job.state is JobState.CANCELLING and job.provider_state == "cancel_requested"
