"""Local job records, one JSON file per job under ``$LMDISTILL_HOME/jobs``."""

from __future__ import annotations

import os
import secrets
import time
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from lmdistill.errors import LmdistillError


def fmt_metric(value: Any) -> str:
    """Format a progress metric: whole numbers without decimals, other floats to 4 places."""
    if isinstance(value, float):
        return f"{value:,.0f}" if value.is_integer() else f"{value:.4f}"
    return str(value)


class JobState(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLING = "cancelling"
    CANCELLED = "cancelled"

    @property
    def terminal(self) -> bool:
        return self in (JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED)


class TrainedModel(BaseModel):
    """Where the trained model lives and how to call it."""

    model_id: str
    base_model: str
    checkpoint: str | None = None
    weights_uri: str | None = None
    serving_base_url: str | None = None
    serving_model: str | None = None
    notes: list[str] = Field(default_factory=list)


class CostEstimate(BaseModel):
    usd: float | None
    basis: str
    train_tokens: int | None = None


class JobRecord(BaseModel):
    id: str
    backend: str
    name: str
    recipe: str
    base_model: str
    state: JobState = JobState.PENDING
    provider_state: str | None = None
    remote_id: str | None = None
    created_at: str = Field(default_factory=lambda: _now())
    updated_at: str = Field(default_factory=lambda: _now())
    config_path: str | None = None
    message: str | None = None
    progress: dict[str, Any] = Field(default_factory=dict)
    estimate: CostEstimate | None = None
    result: TrainedModel | None = None
    extra: dict[str, Any] = Field(default_factory=dict)

    def touch(self) -> None:
        self.updated_at = _now()


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def home() -> Path:
    return Path(os.environ.get("LMDISTILL_HOME") or Path.home() / ".lmdistill")


class JobStore:
    def __init__(self, root: Path | None = None) -> None:
        self.root = (root or home()) / "jobs"

    def new_id(self, backend: str) -> str:
        return f"ld-{backend}-{time.strftime('%Y%m%d')}-{secrets.token_hex(3)}"

    def path(self, job_id: str) -> Path:
        return self.root / f"{job_id}.json"

    def save(self, job: JobRecord) -> JobRecord:
        job.touch()
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.path(job.id).with_suffix(".tmp")
        tmp.write_text(job.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(self.path(job.id))
        return job

    def get(self, job_id: str) -> JobRecord:
        p = self.path(job_id)
        if not p.exists():
            matches = sorted(self.root.glob(f"*{job_id}*.json")) if self.root.exists() else []
            if len(matches) == 1:
                p = matches[0]
            else:
                raise LmdistillError(f"no job {job_id!r} in {self.root}")
        return JobRecord.model_validate_json(p.read_text(encoding="utf-8"))

    def list(self) -> list[JobRecord]:
        if not self.root.exists():
            return []
        jobs = [
            JobRecord.model_validate_json(p.read_text(encoding="utf-8"))
            for p in self.root.glob("*.json")
        ]
        return sorted(jobs, key=lambda j: j.created_at, reverse=True)

    # Cancel markers let `lmdistill train cancel` stop a loop running in another process.
    def request_cancel(self, job_id: str) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / f"{job_id}.cancel").touch()

    def cancel_requested(self, job_id: str) -> bool:
        return (self.root / f"{job_id}.cancel").exists()
