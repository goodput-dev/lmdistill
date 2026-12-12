"""Turn a trained model into an ultrallm ``model_list`` entry (LiteLLM-compatible YAML)."""

from __future__ import annotations

from typing import Any

import yaml

from lmdistill.jobs import JobRecord


def _slug(text: str) -> str:
    out = "".join(c if c.isalnum() or c in "-._" else "-" for c in text.lower()).strip("-")
    return out or "distilled"


def entry(
    job: JobRecord, model_name: str | None = None, options: dict[str, Any] | None = None
) -> tuple[dict[str, Any], list[str]]:
    """Return (model_list entry, comments). Raises ValueError if the job has no result."""
    tm = job.result
    if tm is None:
        raise ValueError(f"job {job.id} has no trained model yet (state: {job.state.value})")
    options = options or {}
    comments = list(tm.notes)
    params: dict[str, Any]
    b = job.backend
    if b == "openai":
        params = {"model": f"openai/{tm.model_id}", "api_key": "${OPENAI_API_KEY}"}
    elif b == "nebius":
        params = {
            "model": f"nebius/{tm.serving_model or tm.model_id}",
            "api_key": "${NEBIUS_API_KEY}",
        }
    elif b == "azure":
        params = {
            "model": f"azure/{tm.serving_model or '<deployment-name>'}",
            "api_base": "${AZURE_OPENAI_ENDPOINT}",
            "api_key": "${AZURE_OPENAI_API_KEY}",
        }
    elif b == "together":
        params = {
            "model": f"together_ai/{tm.serving_model or '<your-endpoint>'}",
            "api_base": tm.serving_base_url,
            "api_key": "${TOGETHER_API_KEY}",
        }
    elif b == "fireworks":
        params = {
            "model": f"fireworks_ai/{tm.serving_model or tm.model_id}",
            "api_key": "${FIREWORKS_API_KEY}",
        }
    elif b == "tinker":
        params = {
            "model": f"openai/{tm.serving_model or '<serving-model-id>;' + tm.model_id}",
            "api_base": tm.serving_base_url,
            "api_key": "${TINKER_API_KEY}",
        }
    elif b == "bedrock":
        params = {
            "model": f"bedrock/{tm.serving_model or '<custom-model-deployment-or-provisioned-arn>'}",
            "aws_region_name": "${AWS_REGION}",
        }
    elif b == "vertex":
        params = {
            "model": f"vertex_ai/{tm.serving_model or tm.model_id}",
            "vertex_project": "${GOOGLE_CLOUD_PROJECT}",
            "vertex_location": "${GOOGLE_CLOUD_LOCATION}",
        }
    else:
        params = {
            "model": f"openai/{tm.serving_model or tm.model_id}",
            "api_base": tm.serving_base_url,
        }
    params = {k: v for k, v in params.items() if v is not None}
    if "<" in str(params["model"]):
        comments.append("replace the <placeholder> in model once the model is deployed")
    ent = {
        "model_name": model_name or _slug(job.name),
        "litellm_params": params,
        "model_info": {
            "lmdistill_job": job.id,
            "backend": job.backend,
            "base_model": tm.base_model,
            "recipe": job.recipe,
            "trained_model": tm.model_id,
        },
    }
    return ent, comments


def render(job: JobRecord, model_name: str | None = None) -> str:
    ent, comments = entry(job, model_name)
    head = [f"# lmdistill job {job.id} ({job.backend}, {job.recipe}) -> ultrallm model_list entry"]
    head += [f"# NOTE: {c}" for c in comments]
    body = yaml.safe_dump({"model_list": [ent]}, sort_keys=False, default_flow_style=False)
    return "\n".join(head) + "\n" + body
