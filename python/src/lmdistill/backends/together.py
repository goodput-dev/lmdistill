"""Together AI fine-tuning (https://docs.together.ai/reference/post-fine-tunes)."""

from __future__ import annotations

import time
from typing import Any

from lmdistill import formats
from lmdistill.backends.base import (
    Capabilities,
    Converter,
    ModelInfo,
    PreparedDataset,
    TrainingBackend,
)
from lmdistill.config import ExperimentConfig
from lmdistill.errors import BackendError
from lmdistill.http import Http
from lmdistill.jobs import CostEstimate, JobRecord, JobState, TrainedModel
from lmdistill.secrets import optional_env, require_env

STATE_MAP = {
    "pending": JobState.PENDING,
    "queued": JobState.PENDING,
    "running": JobState.RUNNING,
    "compressing": JobState.RUNNING,
    "uploading": JobState.RUNNING,
    "cancel_requested": JobState.CANCELLING,
    "cancelled": JobState.CANCELLED,
    "error": JobState.FAILED,
    "completed": JobState.SUCCEEDED,
}

INFERENCE_BASE_URL = "https://api-inference.together.ai/v1"


class TogetherBackend(TrainingBackend):
    name = "together"
    title = "Together AI fine-tuning"
    env_vars = ("TOGETHER_API_KEY",)
    capabilities = Capabilities(
        sft=True,
        dpo=True,
        lora=True,
        full_weights=True,
        download_weights=True,
        serving="dedicated endpoint",
        openai_compatible_serving="yes",
        notes="$4 minimum per job; estimate-price API",
    )

    def __init__(self, *args: Any, options: dict[str, Any] | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.options = options or {}
        self._http: Http | None = None
        self.file_poll_seconds = float(self.options.get("file_poll_seconds", 2.0))

    def base_url(self) -> str:
        return str(
            self.options.get("base_url")
            or optional_env("TOGETHER_BASE_URL")
            or "https://api.together.ai"
        )

    def http(self) -> Http:
        if self._http is None:
            key = require_env(self.options.get("api_key_env", "TOGETHER_API_KEY"), self.title)
            self._http = Http(
                self.base_url(), {"authorization": f"Bearer {key}"}, provider=self.name
            )
        return self._http

    def converter(self, cfg: ExperimentConfig) -> Converter | None:
        return formats.openai_dpo if cfg.recipe == "dpo" else formats.openai_sft

    def job_body(self, cfg: ExperimentConfig, files: dict[str, str]) -> dict[str, Any]:
        hp = cfg.hyperparameters
        body: dict[str, Any] = {
            "model": cfg.base_model,
            "training_file": files.get("train", "<uploaded train file id>"),
            "n_epochs": hp.epochs,
        }
        if "validation" in files:
            body["validation_file"] = files["validation"]
            body["n_evals"] = int(self.options.get("n_evals", 1))
        if hp.learning_rate is not None:
            body["learning_rate"] = hp.learning_rate
        if hp.batch_size is not None:
            body["batch_size"] = hp.batch_size
        if hp.seed is not None:
            body["random_seed"] = hp.seed
        if cfg.output.suffix:
            body["suffix"] = cfg.output.suffix[:64]
        if cfg.recipe == "dpo":
            method: dict[str, Any] = {"method": "dpo"}
            if hp.beta is not None:
                method["dpo_beta"] = hp.beta
            body["training_method"] = method
        else:
            body["training_method"] = {"method": "sft"}
        if hp.full_weights:
            body["training_type"] = {"type": "Full"}
        else:
            tt: dict[str, Any] = {"type": "Lora"}
            if hp.lora_rank is not None:
                tt["lora_r"] = hp.lora_rank
            if hp.lora_alpha is not None:
                tt["lora_alpha"] = hp.lora_alpha
            body["training_type"] = tt
        return body

    def describe_submission(
        self, cfg: ExperimentConfig, prepared: PreparedDataset
    ) -> dict[str, Any]:
        files = {k: f"<file id for {v.name}>" for k, v in prepared.files.items()}
        return {
            "upload": [
                f"POST {self.base_url()}/v1/files/upload purpose=fine-tune {p.name}"
                for p in prepared.files.values()
            ],
            "estimate": f"POST {self.base_url()}/v1/fine-tunes/estimate-price",
            "create": f"POST {self.base_url()}/v1/fine-tunes",
            "body": self.job_body(cfg, files),
        }

    def _upload(self, path: Any) -> str:
        http = self.http()
        uploaded = http.upload(
            "v1/files/upload",
            path,
            {"purpose": "fine-tune", "file_name": path.name, "file_type": "jsonl"},
        )
        file_id = str(uploaded["id"])
        status = uploaded.get("processing_status")
        deadline = time.monotonic() + float(self.options.get("file_timeout_seconds", 600))
        while status not in (None, "COMPLETED"):
            if status in ("FAILED", "INVALID_FORMAT"):
                report = uploaded.get("validation_report") or {}
                raise BackendError(
                    f"together rejected {path.name}: {status} {report.get('error', '')}".strip()
                )
            if time.monotonic() > deadline:
                raise BackendError(f"together: {path.name} still {status} after upload")
            time.sleep(self.file_poll_seconds)
            uploaded = http.json("GET", f"v1/files/{file_id}")
            status = uploaded.get("processing_status")
        return file_id

    def submit(self, cfg: ExperimentConfig, prepared: PreparedDataset, job: JobRecord) -> JobRecord:
        file_ids = {split: self._upload(path) for split, path in prepared.files.items()}
        job.extra["files"] = file_ids
        body = self.job_body(cfg, file_ids)
        estimate = self.http().json("POST", "v1/fine-tunes/estimate-price", json=body)
        if estimate.get("estimation_available"):
            job.estimate = CostEstimate(
                usd=float(estimate.get("estimated_total_price", 0.0)),
                basis="Together estimate-price API",
                train_tokens=estimate.get("estimated_train_token_count"),
            )
            if (
                cfg.max_cost_usd is not None
                and job.estimate.usd
                and job.estimate.usd > cfg.max_cost_usd
            ):
                raise BackendError(
                    f"together estimates ${job.estimate.usd:.2f}, above max_cost_usd ${cfg.max_cost_usd:.2f}"
                )
            if estimate.get("allowed_to_proceed") is False:
                raise BackendError(
                    "together: estimate-price says this account is not allowed to proceed"
                )
        self.store.save(job)
        created = self.http().json("POST", "v1/fine-tunes", json=body)
        job.remote_id = str(created["id"])
        return self.store.save(self._apply(job, created))

    def _apply(self, job: JobRecord, data: dict[str, Any]) -> JobRecord:
        status = str(data.get("status", ""))
        job.provider_state = status
        job.state = STATE_MAP.get(status, JobState.RUNNING)
        for key in ("steps_completed", "epochs_completed", "token_count", "total_price"):
            if data.get(key) is not None:
                job.progress[key] = data[key]
        events = data.get("events") or []
        if events and isinstance(events[-1], dict) and events[-1].get("message"):
            job.progress["last_event"] = events[-1]["message"]
            if job.state is JobState.FAILED:
                job.message = str(events[-1]["message"])
        if job.state is JobState.SUCCEEDED:
            output = data.get("model_output_name") or data.get("output_name")
            if output:
                deploy = data.get("model_object_name") or output
                job.result = TrainedModel(
                    model_id=str(output),
                    base_model=job.base_model,
                    weights_uri=f"{self.base_url()}/v1/finetune/download?ft_id={job.remote_id}",
                    serving_base_url=INFERENCE_BASE_URL,
                    serving_model=self.options.get("endpoint"),
                    notes=[
                        f"Together serves fine-tuned models on a dedicated endpoint: deploy {deploy} "
                        "(tg endpoints deploy, billed per replica-minute), then set "
                        "backend_options.together.endpoint"
                    ],
                )
        return job

    def refresh(self, job: JobRecord) -> JobRecord:
        if not job.remote_id:
            return job
        data = self.http().json("GET", f"v1/fine-tunes/{job.remote_id}")
        return self.store.save(self._apply(job, data))

    def cancel(self, job: JobRecord) -> JobRecord:
        if not job.remote_id:
            job.state = JobState.CANCELLED
            return self.store.save(job)
        data = self.http().json("POST", f"v1/fine-tunes/{job.remote_id}/cancel")
        return self.store.save(self._apply(job, data))

    def list_models(self) -> list[ModelInfo]:
        data = self.http().json("GET", "v1/fine-tunes/models/supported")
        models = data.get("models", data.get("data", data)) if isinstance(data, dict) else data
        out: list[ModelInfo] = []
        for m in models or []:
            if isinstance(m, str):
                out.append(ModelInfo(id=m))
            elif isinstance(m, dict) and (m.get("name") or m.get("id")):
                out.append(ModelInfo(id=str(m.get("name") or m.get("id"))))
        return out
