"""Bedrock model customization with botocore's Stubber, which validates every request
and response against the service model shipped with botocore. No AWS calls are made."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import boto3
import pytest
from botocore.stub import ANY, Stubber

from lmdistill import config, dataset
from lmdistill.backends.bedrock import BedrockBackend
from lmdistill.errors import ConfigError, UnsupportedError
from lmdistill.jobs import JobRecord, JobState, JobStore

from .conftest import write_config

ROLE = "arn:aws:iam::123456789012:role/BedrockFT"
JOB_ARN = "arn:aws:bedrock:us-east-1:123456789012:model-customization-job/amazon.nova-micro-v1:0:128k/abc123"
MODEL_ARN = "arn:aws:bedrock:us-east-1:123456789012:custom-model/amazon.nova-micro-v1:0:128k/xyz"


class FakeS3:
    def __init__(self) -> None:
        self.uploads: list[tuple[str, str, str]] = []

    def upload_file(self, filename: str, bucket: str, key: str) -> None:
        self.uploads.append((Path(filename).name, bucket, key))


def client() -> Any:
    return boto3.client(
        "bedrock",
        region_name="us-east-1",
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
    )


def cfg_for(
    tmp_path: Path, canonical: Path, base: str = "amazon.nova-micro-v1:0:128k", extra: str = ""
) -> config.ExperimentConfig:
    return config.load(
        write_config(
            tmp_path,
            f"""
name: support
base_model: {base}
dataset: {{path: {canonical}, validation_fraction: 0.25}}
hyperparameters: {{epochs: 2, learning_rate: 0.00001, warmup_steps: 5}}
backend_options:
  bedrock:
    role_arn: {ROLE}
    s3_bucket: acme-training
{extra}
""",
        )
    )


def new_job(cfg: config.ExperimentConfig) -> JobRecord:
    store = JobStore()
    return store.save(
        JobRecord(
            id=store.new_id("bedrock"),
            backend="bedrock",
            name=cfg.name,
            recipe=cfg.recipe,
            base_model=cfg.base_model,
        )
    )


def get_response(status: str, **extra: Any) -> dict[str, Any]:
    now = dt.datetime(2026, 12, 12, 10, 0, tzinfo=dt.timezone.utc)
    resp = {
        "jobArn": JOB_ARN,
        "jobName": "ld-bedrock-x",
        "outputModelName": "support-abc123",
        "roleArn": ROLE,
        "status": status,
        "creationTime": now,
        "baseModelArn": "arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-micro-v1:0:128k",
        "trainingDataConfig": {"s3Uri": "s3://acme-training/x/bedrock-train.jsonl"},
        "validationDataConfig": {
            "validators": [{"s3Uri": "s3://acme-training/x/bedrock-validation.jsonl"}]
        },
        "outputDataConfig": {"s3Uri": "s3://acme-training/x/output/"},
    }
    resp.update(extra)
    return resp


def test_bedrock_fine_tuning_lifecycle(tmp_path: Path, canonical: Path) -> None:
    cfg = cfg_for(tmp_path, canonical)
    bedrock = client()
    s3 = FakeS3()
    backend = BedrockBackend(options=cfg.options("bedrock"), bedrock_client=bedrock, s3_client=s3)
    prepared = backend.prepare_dataset(cfg, dataset.load(canonical), tmp_path)
    row = json.loads(prepared.files["train"].read_text().splitlines()[0])
    assert row["schemaVersion"] == "bedrock-conversation-2024"
    job = new_job(cfg)
    with Stubber(bedrock) as stub:
        stub.add_response(
            "create_model_customization_job",
            {"jobArn": JOB_ARN},
            {
                "jobName": ANY,
                "customModelName": ANY,
                "roleArn": ROLE,
                "baseModelIdentifier": "amazon.nova-micro-v1:0:128k",
                "customizationType": "FINE_TUNING",
                "trainingDataConfig": {
                    "s3Uri": f"s3://acme-training/lmdistill/{job.id}/bedrock-train.jsonl"
                },
                "validationDataConfig": {
                    "validators": [
                        {"s3Uri": f"s3://acme-training/lmdistill/{job.id}/bedrock-validation.jsonl"}
                    ]
                },
                "outputDataConfig": {"s3Uri": f"s3://acme-training/lmdistill/{job.id}/output/"},
                "hyperParameters": {
                    "epochCount": "2",
                    "learningRate": "1e-05",
                    "learningRateWarmupSteps": "5",
                },
                "jobTags": [{"key": "lmdistill-job", "value": job.id}],
            },
        )
        stub.add_response(
            "get_model_customization_job",
            get_response("InProgress", trainingMetrics={"trainingLoss": 0.9}),
            {"jobIdentifier": JOB_ARN},
        )
        stub.add_response(
            "get_model_customization_job",
            get_response("Completed", outputModelArn=MODEL_ARN),
            {"jobIdentifier": JOB_ARN},
        )
        job = backend.submit(cfg, prepared, job)
        assert job.remote_id == JOB_ARN
        assert [u[0] for u in s3.uploads] == ["bedrock-train.jsonl", "bedrock-validation.jsonl"]
        job = backend.refresh(job)
        assert job.state is JobState.RUNNING and job.progress["training_loss"] == 0.9
        job = backend.refresh(job)
        stub.assert_no_pending_responses()
    assert job.state is JobState.SUCCEEDED
    assert job.result is not None and job.result.model_id == MODEL_ARN
    assert any("create_custom_model_deployment" in n for n in job.result.notes)


def test_bedrock_distillation_request(tmp_path: Path, canonical: Path) -> None:
    cfg = cfg_for(
        tmp_path,
        canonical,
        extra="    teacher_model: amazon.nova-pro-v1:0\n    max_response_length: 1000",
    )
    bedrock = client()
    backend = BedrockBackend(
        options=cfg.options("bedrock"), bedrock_client=bedrock, s3_client=FakeS3()
    )
    prepared = backend.prepare_dataset(cfg, dataset.load(canonical), tmp_path)
    row = json.loads(prepared.files["train"].read_text().splitlines()[0])
    assert [m["role"] for m in row["messages"]] == ["user"]  # prompts only
    with Stubber(bedrock) as stub:
        stub.add_response(
            "create_model_customization_job",
            {"jobArn": JOB_ARN},
            {
                "jobName": ANY,
                "customModelName": ANY,
                "roleArn": ROLE,
                "baseModelIdentifier": "amazon.nova-micro-v1:0:128k",
                "customizationType": "DISTILLATION",
                "trainingDataConfig": ANY,
                "validationDataConfig": ANY,
                "outputDataConfig": ANY,
                "jobTags": ANY,
                "customizationConfig": {
                    "distillationConfig": {
                        "teacherModelConfig": {
                            "teacherModelIdentifier": "amazon.nova-pro-v1:0",
                            "maxResponseLengthForInference": 1000,
                        }
                    }
                },
            },
        )
        backend.submit(cfg, prepared, new_job(cfg))


def test_bedrock_llama31_uses_prompt_completion(tmp_path: Path, canonical: Path) -> None:
    cfg = cfg_for(tmp_path, canonical, base="meta.llama3-1-8b-instruct-v1:0:128k")
    backend = BedrockBackend(
        options=cfg.options("bedrock"), bedrock_client=client(), s3_client=FakeS3()
    )
    prepared = backend.prepare_dataset(cfg, dataset.load(canonical), tmp_path)
    row = json.loads(prepared.files["train"].read_text().splitlines()[0])
    assert set(row) == {"prompt", "completion"}
    hp = backend.request(cfg, new_job(cfg), {"train": "s3://a", "output": "s3://b"})[
        "hyperParameters"
    ]
    assert hp == {"epochCount": "2", "learningRate": "1e-05"}


def test_bedrock_stop_and_list(tmp_path: Path, canonical: Path) -> None:
    cfg = cfg_for(tmp_path, canonical)
    bedrock = client()
    backend = BedrockBackend(
        options=cfg.options("bedrock"), bedrock_client=bedrock, s3_client=FakeS3()
    )
    job = new_job(cfg)
    job.remote_id = JOB_ARN
    with Stubber(bedrock) as stub:
        stub.add_response("stop_model_customization_job", {}, {"jobIdentifier": JOB_ARN})
        stub.add_response(
            "list_custom_models",
            {
                "modelSummaries": [
                    {
                        "modelArn": MODEL_ARN,
                        "modelName": "support-abc123",
                        "creationTime": dt.datetime(2026, 12, 12, tzinfo=dt.timezone.utc),
                        "baseModelArn": "arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-micro-v1:0:128k",
                        "baseModelName": "Nova Micro",
                    }
                ]
            },
            {"maxResults": 100},
        )
        assert backend.cancel(job).state is JobState.CANCELLING
        models = backend.list_models()
    assert models[0].id == MODEL_ARN


def test_bedrock_rejects_unsupported(tmp_path: Path, canonical: Path) -> None:
    cfg = cfg_for(tmp_path, canonical, extra="recipe: dpo")
    with pytest.raises(UnsupportedError):
        BedrockBackend(options={}).check_recipe(cfg)
    cfg = cfg_for(tmp_path, canonical)
    backend = BedrockBackend(
        options={"s3_bucket": "b"}, bedrock_client=client(), s3_client=FakeS3()
    )
    prepared = backend.prepare_dataset(cfg, dataset.load(canonical), tmp_path)
    with pytest.raises(ConfigError, match="role_arn"):
        backend.submit(cfg, prepared, new_job(cfg))
