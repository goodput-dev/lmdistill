"""Google Vertex AI Gemini tuning (``google-genai`` with ``vertexai=True``, data in GCS).

Supervised tuning (recipe ``sft``) and preference tuning (recipe ``dpo``,
``PREFERENCE_TUNING`` with ``beta``; Gemini 2.5 Flash and Flash-Lite).
Credentials come from Google Application Default Credentials.
"""

from __future__ import annotations

from typing import Any

from lmdistill import formats, pricing
from lmdistill.backends.base import (
    Capabilities,
    Converter,
    ModelInfo,
    PreparedDataset,
    TrainingBackend,
)
from lmdistill.config import ExperimentConfig
from lmdistill.errors import ConfigError, MissingExtraError, UnsupportedError
from lmdistill.jobs import CostEstimate, JobRecord, JobState, TrainedModel
from lmdistill.secrets import optional_env

STATE_MAP = {
    "JOB_STATE_QUEUED": JobState.PENDING,
    "JOB_STATE_PENDING": JobState.PENDING,
    "JOB_STATE_PAUSED": JobState.PENDING,
    "JOB_STATE_RUNNING": JobState.RUNNING,
    "JOB_STATE_UPDATING": JobState.RUNNING,
    "JOB_STATE_SUCCEEDED": JobState.SUCCEEDED,
    "JOB_STATE_PARTIALLY_SUCCEEDED": JobState.SUCCEEDED,
    "JOB_STATE_FAILED": JobState.FAILED,
    "JOB_STATE_EXPIRED": JobState.FAILED,
    "JOB_STATE_CANCELLING": JobState.CANCELLING,
    "JOB_STATE_CANCELLED": JobState.CANCELLED,
}

ADAPTER_SIZES = {1: "ONE", 2: "TWO", 4: "FOUR", 8: "EIGHT", 16: "SIXTEEN", 32: "THIRTY_TWO"}


def _state_name(state: Any) -> str:
    return str(getattr(state, "name", None) or getattr(state, "value", None) or state or "")


class VertexBackend(TrainingBackend):
    name = "vertex"
    title = "Google Vertex AI Gemini tuning"
    env_vars = ("Google ADC", "GOOGLE_CLOUD_PROJECT")
    capabilities = Capabilities(
        sft=True,
        dpo=True,
        lora=True,
        serving="auto-deployed Vertex endpoint",
        openai_compatible_serving="unconfirmed for tuned models (use generateContent)",
        notes="Gemini 3+ needs location us or eu; data in GCS",
    )

    def __init__(
        self,
        *args: Any,
        options: dict[str, Any] | None = None,
        genai_client: Any = None,
        storage_client: Any = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.options = options or {}
        self._client = genai_client
        self._storage = storage_client

    def project(self) -> str:
        project = self.options.get("project") or optional_env("GOOGLE_CLOUD_PROJECT")
        if not project:
            raise ConfigError("set backend_options.vertex.project or GOOGLE_CLOUD_PROJECT")
        return str(project)

    def location(self) -> str:
        return str(
            self.options.get("location") or optional_env("GOOGLE_CLOUD_LOCATION") or "us-central1"
        )

    def client(self) -> Any:
        if self._client is None:
            try:
                from google import genai
            except ImportError as exc:
                raise MissingExtraError("google-genai", "vertex") from exc
            self._client = genai.Client(
                vertexai=True, project=self.project(), location=self.location()
            )
        return self._client

    def storage(self) -> Any:
        if self._storage is None:
            try:
                from google.cloud import storage
            except ImportError as exc:
                raise MissingExtraError("google-cloud-storage", "vertex") from exc
            self._storage = storage.Client(project=self.project())
        return self._storage

    def genai_types(self) -> Any:
        try:
            from google.genai import types
        except ImportError:
            return None
        return types

    # -- dataset ---------------------------------------------------------
    def check_recipe(self, cfg: ExperimentConfig) -> None:
        if cfg.recipe not in ("sft", "dpo"):
            raise UnsupportedError("vertex supports recipes sft and dpo (preference tuning)")

    def converter(self, cfg: ExperimentConfig) -> Converter | None:
        return formats.vertex_preference if cfg.recipe == "dpo" else formats.vertex_sft

    def estimate_cost(
        self, cfg: ExperimentConfig, prepared: PreparedDataset
    ) -> CostEstimate | None:
        tokens = prepared.train_tokens * cfg.hyperparameters.epochs
        if cfg.recipe == "dpo":
            tokens = int(tokens * 1.5)  # preference tuning bills prompt tokens twice
        prices = pricing.lookup(pricing.VERTEX, cfg.base_model, cfg.pricing)
        if prices is None:
            return CostEstimate(
                usd=None,
                basis=f"~{tokens:,} training tokens; no price for {cfg.base_model}",
                train_tokens=tokens,
            )
        return CostEstimate(
            usd=pricing.usd(tokens, prices.train),
            basis=f"~{tokens:,} training tokens x ${prices.train}/1M (prices read {pricing.PRICES_READ_ON})",
            train_tokens=tokens,
        )

    # -- job ---------------------------------------------------------------
    def config_kwargs(self, cfg: ExperimentConfig) -> dict[str, Any]:
        hp = cfg.hyperparameters
        kw: dict[str, Any] = {
            "epoch_count": hp.epochs,
            "tuned_model_display_name": (cfg.output.suffix or cfg.name)[:128],
        }
        if cfg.recipe == "dpo":
            kw["method"] = "PREFERENCE_TUNING"
            if hp.beta is not None:
                kw["beta"] = hp.beta
        if hp.learning_rate_multiplier is not None:
            kw["learning_rate_multiplier"] = hp.learning_rate_multiplier
        if hp.lora_rank is not None:
            if hp.lora_rank not in ADAPTER_SIZES:
                raise ConfigError(
                    f"vertex adapter sizes are {sorted(ADAPTER_SIZES)}; got lora_rank {hp.lora_rank}"
                )
            kw["adapter_size"] = f"ADAPTER_SIZE_{ADAPTER_SIZES[hp.lora_rank]}"
        return kw

    def gcs_uri(self, job_id: str, filename: str) -> tuple[str, str]:
        bucket = self.options.get("gcs_bucket")
        if not bucket:
            raise ConfigError("backend_options.vertex.gcs_bucket is required")
        prefix = str(self.options.get("gcs_prefix", "lmdistill")).strip("/")
        return str(bucket), f"{prefix}/{job_id}/{filename}"

    def describe_submission(
        self, cfg: ExperimentConfig, prepared: PreparedDataset
    ) -> dict[str, Any]:
        bucket = self.options.get("gcs_bucket", "<gcs_bucket>")
        prefix = str(self.options.get("gcs_prefix", "lmdistill")).strip("/")
        return {
            "upload": [f"gs://{bucket}/{prefix}/<job>/{p.name}" for p in prepared.files.values()],
            "create": "client.tunings.tune",
            "base_model": cfg.base_model,
            "project": self.options.get("project")
            or optional_env("GOOGLE_CLOUD_PROJECT")
            or "<project>",
            "location": self.location(),
            "config": self.config_kwargs(cfg),
        }

    def submit(self, cfg: ExperimentConfig, prepared: PreparedDataset, job: JobRecord) -> JobRecord:
        uris: dict[str, str] = {}
        for split_name, path in prepared.files.items():
            bucket, key = self.gcs_uri(job.id, path.name)
            self.storage().bucket(bucket).blob(key).upload_from_filename(str(path))
            uris[split_name] = f"gs://{bucket}/{key}"
        job.extra["gcs"] = uris
        self.store.save(job)
        kw = self.config_kwargs(cfg)
        types = self.genai_types()
        if types is not None:
            if "validation" in uris:
                kw["validation_dataset"] = types.TuningValidationDataset(gcs_uri=uris["validation"])
            dataset: Any = types.TuningDataset(gcs_uri=uris["train"])
            config: Any = types.CreateTuningJobConfig(**kw)
        else:  # mocked clients in tests
            if "validation" in uris:
                kw["validation_dataset"] = {"gcs_uri": uris["validation"]}
            dataset = {"gcs_uri": uris["train"]}
            config = kw
        tuning_job = self.client().tunings.tune(
            base_model=cfg.base_model, training_dataset=dataset, config=config
        )
        job.remote_id = str(tuning_job.name)
        return self.store.save(self._apply(job, tuning_job))

    def _apply(self, job: JobRecord, tj: Any) -> JobRecord:
        state = _state_name(getattr(tj, "state", None))
        job.provider_state = state
        job.state = STATE_MAP.get(state, JobState.RUNNING)
        err = getattr(tj, "error", None)
        if err is not None and getattr(err, "message", None):
            job.message = str(err.message)
        tuned = getattr(tj, "tuned_model", None)
        if job.state is JobState.SUCCEEDED and tuned is not None:
            endpoint = getattr(tuned, "endpoint", None)
            model = getattr(tuned, "model", None)
            job.result = TrainedModel(
                model_id=str(endpoint or model),
                base_model=job.base_model,
                checkpoint=str(model) if model else None,
                serving_model=str(endpoint) if endpoint else None,
                notes=[
                    "call it with generateContent on the endpoint "
                    "(client.models.generate_content(model=<endpoint>, ...))",
                    "Vertex does not export tuned Gemini weights",
                ],
            )
        return job

    def refresh(self, job: JobRecord) -> JobRecord:
        if not job.remote_id:
            return job
        return self.store.save(self._apply(job, self.client().tunings.get(name=job.remote_id)))

    def cancel(self, job: JobRecord) -> JobRecord:
        if not job.remote_id:
            job.state = JobState.CANCELLED
            return self.store.save(job)
        self.client().tunings.cancel(name=job.remote_id)
        job.state = JobState.CANCELLING
        job.provider_state = "JOB_STATE_CANCELLING"
        return self.store.save(job)

    def list_models(self) -> list[ModelInfo]:
        out = []
        for tj in self.client().tunings.list():
            tuned = getattr(tj, "tuned_model", None)
            if tuned is not None and getattr(tuned, "endpoint", None):
                out.append(
                    ModelInfo(
                        id=str(tuned.endpoint),
                        detail=f"{getattr(tj, 'base_model', '')} ({tj.name})",
                    )
                )
        return out
