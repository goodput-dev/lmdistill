"""OpenAI-shaped fine-tuning job APIs: OpenAI, Azure OpenAI / Foundry, Nebius Token Factory.

All three speak ``POST /files`` (``purpose=fine-tune``), ``POST /fine_tuning/jobs``,
``GET /fine_tuning/jobs/{id}``, ``.../events`` and ``POST .../cancel``.

OpenAI stops accepting new self-serve fine-tuning jobs on 2026-12-15
(https://developers.openai.com/api/docs/deprecations); on that date job lookups
through the API end too. Fine-tuned model ids keep serving until their base
model retires.
"""

from __future__ import annotations

import datetime as _dt
from typing import Any, ClassVar

from lmdistill import formats, pricing
from lmdistill.backends.base import (
    Capabilities,
    Converter,
    ModelInfo,
    PreparedDataset,
    TrainingBackend,
)
from lmdistill.config import ExperimentConfig
from lmdistill.errors import ConfigError
from lmdistill.http import Http
from lmdistill.jobs import CostEstimate, JobRecord, JobState, TrainedModel
from lmdistill.secrets import optional_env, require_env

STATE_MAP = {
    "validating_files": JobState.PENDING,
    "queued": JobState.PENDING,
    "paused": JobState.PENDING,
    "running": JobState.RUNNING,
    "pausing": JobState.CANCELLING,
    "succeeded": JobState.SUCCEEDED,
    "failed": JobState.FAILED,
    "cancelled": JobState.CANCELLED,
}

OPENAI_NEW_JOBS_END = _dt.date(2026, 12, 15)


class OpenAIFineTuningBackend(TrainingBackend):
    name = "openai"
    title = "OpenAI fine-tuning"
    env_vars: ClassVar[tuple[str, ...]] = ("OPENAI_API_KEY",)
    default_base_url: ClassVar[str] = "https://api.openai.com/v1"
    base_url_env: ClassVar[str] = "OPENAI_BASE_URL"
    capabilities = Capabilities(
        sft=True,
        dpo=True,
        serving="yes (ft: model id)",
        openai_compatible_serving="yes",
        notes="new jobs end 2026-12-15; weights not downloadable",
    )

    def __init__(self, *args: Any, options: dict[str, Any] | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.options = options or {}
        self._http: Http | None = None

    # -- connection ------------------------------------------------------
    def base_url(self) -> str:
        return str(
            self.options.get("base_url") or optional_env(self.base_url_env) or self.default_base_url
        )

    def auth_headers(self) -> dict[str, str]:
        key = require_env(self.options.get("api_key_env", self.env_vars[0]), self.title)
        return {"authorization": f"Bearer {key}"}

    def http(self) -> Http:
        if self._http is None:
            self._http = Http(self.base_url(), self.auth_headers(), provider=self.name)
        return self._http

    # -- dataset ---------------------------------------------------------
    def converter(self, cfg: ExperimentConfig) -> Converter | None:
        return formats.openai_dpo if cfg.recipe == "dpo" else formats.openai_sft

    def estimate_cost(
        self, cfg: ExperimentConfig, prepared: PreparedDataset
    ) -> CostEstimate | None:
        prices = pricing.lookup({}, cfg.base_model, cfg.pricing)
        tokens = prepared.train_tokens * cfg.hyperparameters.epochs
        if prices is None:
            return CostEstimate(
                usd=None,
                basis=f"~{tokens:,} training tokens; set pricing.train_per_mtok for a USD estimate",
                train_tokens=tokens,
            )
        return CostEstimate(
            usd=pricing.usd(tokens, prices.train),
            basis=f"~{tokens:,} training tokens x ${prices.train}/1M (from config)",
            train_tokens=tokens,
        )

    def hyperparameters(self, cfg: ExperimentConfig) -> dict[str, Any]:
        hp = cfg.hyperparameters
        out: dict[str, Any] = {"n_epochs": hp.epochs}
        if hp.batch_size is not None:
            out["batch_size"] = hp.batch_size
        if hp.learning_rate_multiplier is not None:
            out["learning_rate_multiplier"] = hp.learning_rate_multiplier
        if cfg.recipe == "dpo" and hp.beta is not None:
            out["beta"] = hp.beta
        return out

    def job_body(
        self, cfg: ExperimentConfig, job: JobRecord, files: dict[str, str]
    ) -> dict[str, Any]:
        method_type = "dpo" if cfg.recipe == "dpo" else "supervised"
        body: dict[str, Any] = {
            "model": cfg.base_model,
            "training_file": files.get("train", "<uploaded train file id>"),
            "method": {
                "type": method_type,
                method_type: {"hyperparameters": self.hyperparameters(cfg)},
            },
            "metadata": {"lmdistill_job": job.id},
        }
        if "validation" in files:
            body["validation_file"] = files["validation"]
        if cfg.output.suffix:
            body["suffix"] = cfg.output.suffix[:64]
        if cfg.hyperparameters.seed is not None:
            body["seed"] = cfg.hyperparameters.seed
        return body

    def describe_submission(
        self, cfg: ExperimentConfig, prepared: PreparedDataset
    ) -> dict[str, Any]:
        dummy = JobRecord(
            id="<job>",
            backend=self.name,
            name=cfg.name,
            recipe=cfg.recipe,
            base_model=cfg.base_model,
        )
        files = {k: f"<file id for {v.name}>" for k, v in prepared.files.items()}
        return {
            "upload": [
                f"POST {self.base_url()}/files purpose=fine-tune {p.name}"
                for p in prepared.files.values()
            ],
            "create": f"POST {self.base_url()}/fine_tuning/jobs",
            "body": self.job_body(cfg, dummy, files),
        }

    # -- lifecycle -------------------------------------------------------
    def validate(self, cfg: ExperimentConfig) -> None:
        if cfg.hyperparameters.full_weights:
            raise ConfigError(
                f"{self.title} does not expose a LoRA/full choice; remove full_weights"
            )

    def warnings(self) -> list[str]:
        if self.name == "openai" and _dt.date.today() >= OPENAI_NEW_JOBS_END:
            return ["OpenAI stopped accepting new self-serve fine-tuning jobs on 2026-12-15"]
        return []

    def submit(self, cfg: ExperimentConfig, prepared: PreparedDataset, job: JobRecord) -> JobRecord:
        self.validate(cfg)
        http = self.http()
        file_ids: dict[str, str] = {}
        for split_name, path in prepared.files.items():
            uploaded = http.upload("files", path, {"purpose": "fine-tune"})
            file_ids[split_name] = str(uploaded["id"])
        job.extra["files"] = file_ids
        self.store.save(job)
        created = http.json("POST", "fine_tuning/jobs", json=self.job_body(cfg, job, file_ids))
        job.remote_id = str(created["id"])
        return self.store.save(self._apply(job, created))

    def _apply(self, job: JobRecord, data: dict[str, Any]) -> JobRecord:
        status = str(data.get("status", ""))
        job.provider_state = status
        job.state = STATE_MAP.get(status, JobState.RUNNING)
        if data.get("trained_tokens") is not None:
            job.progress["trained_tokens"] = data["trained_tokens"]
        if data.get("estimated_finish"):
            job.progress["estimated_finish"] = data["estimated_finish"]
        err = data.get("error") or {}
        if isinstance(err, dict) and err.get("message"):
            job.message = str(err["message"])
        model = data.get("fine_tuned_model")
        if job.state is JobState.SUCCEEDED and model:
            job.result = self.trained_model(job, str(model))
        return job

    def trained_model(self, job: JobRecord, model: str) -> TrainedModel:
        return TrainedModel(
            model_id=model,
            base_model=job.base_model,
            serving_base_url=self.base_url(),
            serving_model=model,
        )

    def refresh(self, job: JobRecord) -> JobRecord:
        if not job.remote_id:
            return job
        data = self.http().json("GET", f"fine_tuning/jobs/{job.remote_id}")
        job = self._apply(job, data)
        try:
            events = self.http().json(
                "GET", f"fine_tuning/jobs/{job.remote_id}/events", params={"limit": 5}
            )
            msgs = [str(e.get("message")) for e in events.get("data", []) if e.get("message")]
            if msgs:
                job.progress["last_event"] = msgs[0]
        except Exception:  # events are best effort
            pass
        return self.store.save(job)

    def cancel(self, job: JobRecord) -> JobRecord:
        if not job.remote_id:
            job.state = JobState.CANCELLED
            return self.store.save(job)
        data = self.http().json("POST", f"fine_tuning/jobs/{job.remote_id}/cancel")
        return self.store.save(self._apply(job, data))

    def list_models(self) -> list[ModelInfo]:
        data = self.http().json("GET", "fine_tuning/jobs", params={"limit": 50})
        out = []
        for j in data.get("data", []):
            if j.get("fine_tuned_model"):
                out.append(
                    ModelInfo(
                        id=str(j["fine_tuned_model"]),
                        detail=f"from {j.get('model')} ({j.get('id')})",
                    )
                )
        return out


class AzureOpenAIBackend(OpenAIFineTuningBackend):
    """Azure OpenAI / Microsoft Foundry "Managed Training" (v1 API, no api-version)."""

    name = "azure"
    title = "Azure OpenAI fine-tuning"
    env_vars = ("AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT")
    base_url_env = "AZURE_OPENAI_BASE_URL"
    capabilities = Capabilities(
        sft=True,
        dpo=True,
        serving="after you create a deployment (hourly hosting fee on Standard)",
        openai_compatible_serving="yes",
        notes="trainingType Standard/GlobalStandard/Developer",
    )

    def base_url(self) -> str:
        explicit = self.options.get("base_url") or optional_env(self.base_url_env)
        if explicit:
            return str(explicit)
        endpoint = require_env("AZURE_OPENAI_ENDPOINT", self.title)
        return endpoint.rstrip("/") + "/openai/v1"

    def auth_headers(self) -> dict[str, str]:
        key = require_env(self.options.get("api_key_env", "AZURE_OPENAI_API_KEY"), self.title)
        return {"api-key": key}

    def job_body(
        self, cfg: ExperimentConfig, job: JobRecord, files: dict[str, str]
    ) -> dict[str, Any]:
        body = super().job_body(cfg, job, files)
        body.pop("metadata", None)
        if self.options.get("training_type"):
            body["trainingType"] = self.options["training_type"]
        return body

    def describe_submission(
        self, cfg: ExperimentConfig, prepared: PreparedDataset
    ) -> dict[str, Any]:
        if not (
            self.options.get("base_url")
            or optional_env(self.base_url_env)
            or optional_env("AZURE_OPENAI_ENDPOINT")
        ):
            self.options = {**self.options, "base_url": "$AZURE_OPENAI_ENDPOINT/openai/v1"}
        return super().describe_submission(cfg, prepared)

    def trained_model(self, job: JobRecord, model: str) -> TrainedModel:
        tm = super().trained_model(job, model)
        deployment = self.options.get("deployment")
        tm.serving_model = str(deployment) if deployment else None
        tm.notes.append(
            "Azure serves fine-tuned models only through a deployment: create one for "
            f"{model} in Foundry, then set backend_options.azure.deployment"
        )
        return tm


class NebiusBackend(OpenAIFineTuningBackend):
    """Nebius Token Factory post-training (OpenAI-shaped; LoRA or full)."""

    name = "nebius"
    title = "Nebius Token Factory fine-tuning"
    env_vars = ("NEBIUS_API_KEY",)
    default_base_url = "https://api.tokenfactory.nebius.com/v1"
    base_url_env = "NEBIUS_BASE_URL"
    capabilities = Capabilities(
        sft=True,
        lora=True,
        full_weights=True,
        download_weights=True,
        serving="dedicated endpoint",
        openai_compatible_serving="yes",
    )

    def converter(self, cfg: ExperimentConfig) -> Converter | None:
        return formats.openai_sft

    def job_body(
        self, cfg: ExperimentConfig, job: JobRecord, files: dict[str, str]
    ) -> dict[str, Any]:
        hp = cfg.hyperparameters
        hyper: dict[str, Any] = {"n_epochs": hp.epochs, "lora": not hp.full_weights}
        if hp.learning_rate is not None:
            hyper["learning_rate"] = hp.learning_rate
        if hp.batch_size is not None:
            hyper["batch_size"] = hp.batch_size
        if not hp.full_weights:
            if hp.lora_rank is not None:
                hyper["lora_r"] = hp.lora_rank
            if hp.lora_alpha is not None:
                hyper["lora_alpha"] = hp.lora_alpha
        body: dict[str, Any] = {
            "model": cfg.base_model,
            "training_file": files.get("train", "<uploaded train file id>"),
            "hyperparameters": hyper,
        }
        if "validation" in files:
            body["validation_file"] = files["validation"]
        if cfg.output.suffix:
            body["suffix"] = cfg.output.suffix
        if hp.seed is not None:
            body["seed"] = hp.seed
        return body

    def validate(self, cfg: ExperimentConfig) -> None:
        return None

    def trained_model(self, job: JobRecord, model: str) -> TrainedModel:
        tm = super().trained_model(job, model)
        tm.notes.append(
            "Nebius serves custom models on dedicated endpoints; deploy it before calling"
        )
        return tm
