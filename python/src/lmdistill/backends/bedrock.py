"""Amazon Bedrock model customization (boto3 ``bedrock`` + ``s3``).

Fine-tuning (``FINE_TUNING``) on captured teacher outputs, or Bedrock's own
distillation (``DISTILLATION``: you supply prompts, Bedrock calls the teacher)
when ``backend_options.bedrock.teacher_model`` is set.

Credentials come from boto3's default chain (environment, profile, SSO, role).
The job needs an IAM service role that Bedrock can assume, with read access to
the training data and write access to the output prefix.
"""

from __future__ import annotations

import re
from pathlib import Path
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
from lmdistill.dataset import Record
from lmdistill.errors import BackendError, ConfigError, MissingExtraError, UnsupportedError
from lmdistill.jobs import CostEstimate, JobRecord, JobState, TrainedModel
from lmdistill.secrets import optional_env

STATE_MAP = {
    "InProgress": JobState.RUNNING,
    "Completed": JobState.SUCCEEDED,
    "Failed": JobState.FAILED,
    "Stopping": JobState.CANCELLING,
    "Stopped": JobState.CANCELLED,
}

# Base models that can be served on demand through a custom model deployment
# (customized on or after 2025-07-16); all others need Provisioned Throughput.
ON_DEMAND_PREFIXES = ("amazon.nova", "meta.llama3-3-70b")


def claude_haiku_row(rec: Record) -> formats.Converted:
    if rec.completion is None:
        return None, "no assistant turn"
    turns = [
        {"role": m.role, "content": m.content}
        for m in rec.messages
        if m.role in ("user", "assistant")
    ]
    row: dict[str, Any] = {"messages": turns}
    if rec.system:
        row["system"] = rec.system
    return row, None


def hyperparameters_for(
    base_model: str, cfg: ExperimentConfig, extra: dict[str, Any]
) -> dict[str, str]:
    hp = cfg.hyperparameters
    out: dict[str, str] = {"epochCount": str(hp.epochs)}
    if base_model.startswith("anthropic."):
        if hp.batch_size is not None:
            out["batchSize"] = str(hp.batch_size)
        if hp.learning_rate_multiplier is not None:
            out["learningRateMultiplier"] = str(hp.learning_rate_multiplier)
    else:
        if hp.learning_rate is not None:
            out["learningRate"] = f"{hp.learning_rate:g}"
        if hp.batch_size is not None and not base_model.startswith("amazon.nova"):
            out["batchSize"] = str(hp.batch_size)
        if hp.warmup_steps is not None and base_model.startswith(("amazon.nova", "amazon.titan")):
            out["learningRateWarmupSteps"] = str(hp.warmup_steps)
    out.update({str(k): str(v) for k, v in extra.items()})
    return out


def _name(text: str, limit: int = 63) -> str:
    out = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-")
    return (out or "lmdistill")[:limit]


class BedrockBackend(TrainingBackend):
    name = "bedrock"
    title = "Amazon Bedrock model customization"
    env_vars = ("AWS credentials (default chain)",)
    capabilities = Capabilities(
        sft=True,
        provider_distill=True,
        serving="on-demand deployment (Nova, Llama 3.3 70B) or Provisioned Throughput",
        openai_compatible_serving="no (Converse / InvokeModel)",
        notes="needs an IAM service role and an S3 bucket",
    )

    def __init__(
        self,
        *args: Any,
        options: dict[str, Any] | None = None,
        bedrock_client: Any = None,
        s3_client: Any = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.options = options or {}
        self._bedrock = bedrock_client
        self._s3 = s3_client

    # -- clients -------------------------------------------------------------
    def region(self) -> str | None:
        return (
            self.options.get("region")
            or optional_env("AWS_REGION")
            or optional_env("AWS_DEFAULT_REGION")
        )

    def _boto3(self) -> Any:
        try:
            import boto3
        except ImportError as exc:
            raise MissingExtraError("boto3", "bedrock") from exc
        return boto3

    def bedrock(self) -> Any:
        if self._bedrock is None:
            self._bedrock = self._boto3().client("bedrock", region_name=self.region())
        return self._bedrock

    def s3(self) -> Any:
        if self._s3 is None:
            self._s3 = self._boto3().client("s3", region_name=self.region())
        return self._s3

    def _call(self, fn: str, **kwargs: Any) -> Any:
        try:
            return getattr(self.bedrock(), fn)(**kwargs)
        except Exception as exc:
            code = (
                getattr(exc, "response", {}).get("Error", {}).get("Code")
                if hasattr(exc, "response")
                else None
            )
            if code:
                raise BackendError(f"bedrock {fn}: {code}: {exc}") from exc
            raise

    # -- dataset -------------------------------------------------------------
    def distilling(self) -> bool:
        return bool(self.options.get("teacher_model"))

    def check_recipe(self, cfg: ExperimentConfig) -> None:
        if cfg.recipe != "sft":
            raise UnsupportedError(
                "bedrock supports recipe sft (fine-tuning, or Bedrock distillation with "
                "backend_options.bedrock.teacher_model); DPO and on-policy distillation are not offered"
            )

    def converter(self, cfg: ExperimentConfig) -> Converter | None:
        base = cfg.base_model
        if self.distilling():
            return lambda rec: formats.bedrock_conversation(rec, prompts_only=True)
        if base.startswith("anthropic.claude-3-haiku"):
            return claude_haiku_row
        if formats.bedrock_uses_conversation(base):
            return formats.bedrock_conversation
        return formats.bedrock_prompt_completion

    def estimate_cost(
        self, cfg: ExperimentConfig, prepared: PreparedDataset
    ) -> CostEstimate | None:
        tokens = prepared.train_tokens * cfg.hyperparameters.epochs
        prices = pricing.lookup({}, cfg.base_model, cfg.pricing)
        if prices is None:
            return CostEstimate(
                usd=None,
                basis=f"~{tokens:,} training tokens; set pricing.train_per_mtok from the Bedrock pricing page"
                " (plus $1.95/month model storage)",
                train_tokens=tokens,
            )
        return CostEstimate(
            usd=pricing.usd(tokens, prices.train),
            basis=f"~{tokens:,} training tokens x ${prices.train}/1M (from config), plus $1.95/month storage",
            train_tokens=tokens,
        )

    # -- job -----------------------------------------------------------------
    def required(self, key: str) -> str:
        value = self.options.get(key)
        if not value:
            raise ConfigError(f"backend_options.bedrock.{key} is required")
        return str(value)

    def s3_uri(self, job_id: str, filename: str) -> tuple[str, str, str]:
        bucket = self.required("s3_bucket")
        prefix = str(self.options.get("s3_prefix", "lmdistill")).strip("/")
        key = f"{prefix}/{job_id}/{filename}"
        return bucket, key, f"s3://{bucket}/{key}"

    def request(
        self, cfg: ExperimentConfig, job: JobRecord, uris: dict[str, str]
    ) -> dict[str, Any]:
        req: dict[str, Any] = {
            "jobName": _name(job.id),
            "customModelName": _name(f"{cfg.output.suffix or cfg.name}-{job.id[-6:]}"),
            "roleArn": self.options.get("role_arn", "<backend_options.bedrock.role_arn>"),
            "baseModelIdentifier": cfg.base_model,
            "customizationType": "DISTILLATION" if self.distilling() else "FINE_TUNING",
            "trainingDataConfig": {"s3Uri": uris["train"]},
            "outputDataConfig": {"s3Uri": uris["output"]},
            "jobTags": [{"key": "lmdistill-job", "value": job.id}],
        }
        if "validation" in uris:
            req["validationDataConfig"] = {"validators": [{"s3Uri": uris["validation"]}]}
        if self.distilling():
            teacher: dict[str, Any] = {"teacherModelIdentifier": str(self.options["teacher_model"])}
            if self.options.get("max_response_length"):
                teacher["maxResponseLengthForInference"] = int(self.options["max_response_length"])
            req["customizationConfig"] = {"distillationConfig": {"teacherModelConfig": teacher}}
        else:
            req["hyperParameters"] = hyperparameters_for(
                cfg.base_model, cfg, dict(self.options.get("hyper_parameters", {}))
            )
        return req

    def describe_submission(
        self, cfg: ExperimentConfig, prepared: PreparedDataset
    ) -> dict[str, Any]:
        bucket = self.options.get("s3_bucket", "<s3_bucket>")
        prefix = str(self.options.get("s3_prefix", "lmdistill")).strip("/")
        uris = {k: f"s3://{bucket}/{prefix}/<job>/{p.name}" for k, p in prepared.files.items()}
        uris["output"] = f"s3://{bucket}/{prefix}/<job>/output/"
        dummy = JobRecord(
            id="<job>",
            backend=self.name,
            name=cfg.name,
            recipe=cfg.recipe,
            base_model=cfg.base_model,
        )
        return {
            "upload": [f"s3.upload_file -> {u}" for k, u in uris.items() if k != "output"],
            "create": "bedrock.create_model_customization_job",
            "request": self.request(cfg, dummy, uris),
        }

    def submit(self, cfg: ExperimentConfig, prepared: PreparedDataset, job: JobRecord) -> JobRecord:
        self.required("role_arn")
        uris: dict[str, str] = {}
        for split_name, path in prepared.files.items():
            bucket, key, uri = self.s3_uri(job.id, Path(path).name)
            self.s3().upload_file(str(path), bucket, key)
            uris[split_name] = uri
        uris["output"] = self.s3_uri(job.id, "output/")[2]
        job.extra["s3"] = uris
        self.store.save(job)
        resp = self._call("create_model_customization_job", **self.request(cfg, job, uris))
        job.remote_id = str(resp["jobArn"])
        job.state = JobState.PENDING
        job.provider_state = "Submitted"
        return self.store.save(job)

    def refresh(self, job: JobRecord) -> JobRecord:
        if not job.remote_id:
            return job
        data = self._call("get_model_customization_job", jobIdentifier=job.remote_id)
        status = str(data.get("status", ""))
        job.provider_state = status
        job.state = STATE_MAP.get(status, JobState.RUNNING)
        if data.get("failureMessage"):
            job.message = str(data["failureMessage"])
        details = data.get("statusDetails") or {}
        for stage in ("validationDetails", "dataProcessingDetails", "trainingDetails"):
            if isinstance(details.get(stage), dict) and details[stage].get("status"):
                job.progress[stage.replace("Details", "")] = details[stage]["status"]
        loss = (data.get("trainingMetrics") or {}).get("trainingLoss")
        if loss is not None:
            job.progress["training_loss"] = loss
        arn = data.get("outputModelArn")
        if job.state is JobState.SUCCEEDED and arn:
            job.result = self.trained_model(job, str(arn), str(data.get("outputModelName") or ""))
        return self.store.save(job)

    def trained_model(self, job: JobRecord, arn: str, name: str) -> TrainedModel:
        deployment = self.options.get("deployment_arn")
        if job.base_model.startswith(ON_DEMAND_PREFIXES):
            how = (
                "serve on demand: bedrock.create_custom_model_deployment("
                f"modelDeploymentName=..., modelArn={arn}), then set backend_options.bedrock.deployment_arn"
            )
        else:
            how = "this base model needs Provisioned Throughput (create_provisioned_model_throughput), billed hourly"
        return TrainedModel(
            model_id=arn,
            base_model=job.base_model,
            serving_model=str(deployment) if deployment else None,
            notes=[
                f"custom model {name or arn}",
                how,
                "Bedrock does not export custom model weights",
            ],
        )

    def cancel(self, job: JobRecord) -> JobRecord:
        if not job.remote_id:
            job.state = JobState.CANCELLED
            return self.store.save(job)
        self._call("stop_model_customization_job", jobIdentifier=job.remote_id)
        job.state = JobState.CANCELLING
        job.provider_state = "Stopping"
        return self.store.save(job)

    def list_models(self) -> list[ModelInfo]:
        data = self._call("list_custom_models", maxResults=100)
        return [
            ModelInfo(
                id=str(m["modelArn"]),
                detail=f"{m.get('modelName', '')} from {m.get('baseModelName', '')}",
            )
            for m in data.get("modelSummaries", [])
        ]
