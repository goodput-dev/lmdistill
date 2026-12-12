"""Vertex AI Gemini tuning with a fake google-genai client. The request config is built
with the real ``google.genai.types`` models, so field names are validated."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from lmdistill import config, dataset
from lmdistill.backends.vertex import VertexBackend
from lmdistill.errors import ConfigError
from lmdistill.jobs import JobRecord, JobState, JobStore

from .conftest import write_config

genai_types = pytest.importorskip("google.genai.types")

NAME = "projects/acme/locations/us-central1/tuningJobs/123"


class FakeTunings:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.states = ["JOB_STATE_PENDING"]

    def _job(self, state: str) -> Any:
        tuned = None
        if state == "JOB_STATE_SUCCEEDED":
            tuned = SimpleNamespace(
                model="projects/acme/locations/us-central1/models/456@1",
                endpoint="projects/acme/locations/us-central1/endpoints/789",
            )
        return SimpleNamespace(
            name=NAME,
            state=genai_types.JobState(state),
            tuned_model=tuned,
            error=None,
            base_model="gemini-2.5-flash",
        )

    def tune(self, **kw: Any) -> Any:
        self.calls.append(("tune", kw))
        return self._job("JOB_STATE_PENDING")

    def get(self, *, name: str) -> Any:
        self.calls.append(("get", {"name": name}))
        return self._job(self.states.pop(0))

    def cancel(self, *, name: str) -> Any:
        self.calls.append(("cancel", {"name": name}))
        return SimpleNamespace()

    def list(self) -> list[Any]:
        return [self._job("JOB_STATE_SUCCEEDED")]


class FakeStorage:
    def __init__(self) -> None:
        self.uploads: list[str] = []

    def bucket(self, name: str) -> Any:
        storage = self

        class Blob:
            def __init__(self, key: str) -> None:
                self.key = key

            def upload_from_filename(self, filename: str) -> None:
                storage.uploads.append(f"gs://{name}/{self.key}")

        return SimpleNamespace(blob=Blob)


def cfg_for(tmp_path: Path, canonical: Path, recipe: str = "sft") -> config.ExperimentConfig:
    return config.load(
        write_config(
            tmp_path,
            f"""
name: support
recipe: {recipe}
base_model: gemini-2.5-flash
dataset: {{path: {canonical}, validation_fraction: 0.25}}
hyperparameters: {{epochs: 3, learning_rate_multiplier: 1.0, lora_rank: 4, beta: 0.1}}
backend_options:
  vertex: {{project: acme, location: us-central1, gcs_bucket: acme-tuning}}
""",
        )
    )


def new_job(cfg: config.ExperimentConfig) -> JobRecord:
    store = JobStore()
    return store.save(
        JobRecord(
            id=store.new_id("vertex"),
            backend="vertex",
            name=cfg.name,
            recipe=cfg.recipe,
            base_model=cfg.base_model,
        )
    )


def test_vertex_sft_lifecycle(tmp_path: Path, canonical: Path) -> None:
    cfg = cfg_for(tmp_path, canonical)
    tunings = FakeTunings()
    storage = FakeStorage()
    backend = VertexBackend(
        options=cfg.options("vertex"),
        genai_client=SimpleNamespace(tunings=tunings),
        storage_client=storage,
    )
    prepared = backend.prepare_dataset(cfg, dataset.load(canonical), tmp_path)
    row = json.loads(prepared.files["train"].read_text().splitlines()[0])
    assert row["contents"][-1]["role"] == "model" and "systemInstruction" in row
    job = backend.submit(cfg, prepared, new_job(cfg))
    assert storage.uploads == [
        f"gs://acme-tuning/lmdistill/{job.id}/vertex-train.jsonl",
        f"gs://acme-tuning/lmdistill/{job.id}/vertex-validation.jsonl",
    ]
    _, kw = tunings.calls[0]
    assert kw["base_model"] == "gemini-2.5-flash"
    assert isinstance(kw["training_dataset"], genai_types.TuningDataset)
    assert kw["training_dataset"].gcs_uri == storage.uploads[0]
    c = kw["config"]
    assert isinstance(c, genai_types.CreateTuningJobConfig)
    assert c.epoch_count == 3 and c.learning_rate_multiplier == 1.0
    assert str(c.adapter_size).endswith("ADAPTER_SIZE_FOUR")
    assert c.validation_dataset is not None and c.validation_dataset.gcs_uri == storage.uploads[1]
    assert job.remote_id == NAME and job.state is JobState.PENDING
    tunings.states = ["JOB_STATE_RUNNING", "JOB_STATE_SUCCEEDED"]
    assert backend.refresh(job).state is JobState.RUNNING
    job = backend.refresh(job)
    assert job.state is JobState.SUCCEEDED
    assert (
        job.result is not None
        and job.result.serving_model == "projects/acme/locations/us-central1/endpoints/789"
    )


def test_vertex_preference_tuning(tmp_path: Path, canonical: Path) -> None:
    cfg = cfg_for(tmp_path, canonical, "dpo")
    tunings = FakeTunings()
    backend = VertexBackend(
        options=cfg.options("vertex"),
        genai_client=SimpleNamespace(tunings=tunings),
        storage_client=FakeStorage(),
    )
    prepared = backend.prepare_dataset(cfg, dataset.load(canonical), tmp_path)
    row = json.loads(prepared.files["train"].read_text().splitlines()[0])
    assert [c["score"] for c in row["completions"]] == [1, 0]
    backend.submit(cfg, prepared, new_job(cfg))
    c = tunings.calls[0][1]["config"]
    assert str(c.method).endswith("PREFERENCE_TUNING") and c.beta == 0.1


def test_vertex_cancel_list_and_bad_adapter(tmp_path: Path, canonical: Path) -> None:
    cfg = cfg_for(tmp_path, canonical)
    tunings = FakeTunings()
    backend = VertexBackend(
        options=cfg.options("vertex"),
        genai_client=SimpleNamespace(tunings=tunings),
        storage_client=FakeStorage(),
    )
    job = new_job(cfg)
    job.remote_id = NAME
    assert backend.cancel(job).state is JobState.CANCELLING
    assert backend.list_models()[0].id.endswith("/endpoints/789")
    bad = cfg.model_copy(
        update={"hyperparameters": cfg.hyperparameters.model_copy(update={"lora_rank": 3})}
    )
    with pytest.raises(ConfigError, match="adapter sizes"):
        backend.config_kwargs(bad)
