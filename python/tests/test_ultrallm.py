"""Unit tests for lmdistill.ultrallm: model_list export per backend.

Pure data transformation, so everything runs offline; job records are built
in memory and the rendered YAML is parsed back with yaml.safe_load.
"""

from __future__ import annotations

from typing import Any

import pytest
import yaml

from lmdistill import ultrallm
from lmdistill.jobs import JobRecord, JobState, TrainedModel

SERVING_URL = "https://serving.example.com/v1"


def make_job(
    backend: str,
    *,
    name: str = "Support Small",
    state: JobState = JobState.SUCCEEDED,
    result: TrainedModel | None = None,
    **result_kwargs: Any,
) -> JobRecord:
    if result is None and result_kwargs.get("with_result", True):
        result_kwargs.pop("with_result", None)
        result = TrainedModel(
            model_id="ft-model-123",
            base_model="Qwen/Qwen3-8B",
            **result_kwargs,
        )
    return JobRecord(
        id=f"ld-{backend}-20261227-abc123",
        backend=backend,
        name=name,
        recipe="sft",
        base_model="Qwen/Qwen3-8B",
        state=state,
        result=result,
    )


def params(job: JobRecord) -> dict[str, Any]:
    entry, _comments = ultrallm.entry(job)
    result: dict[str, Any] = entry["litellm_params"]
    return result


# --- per-backend litellm_params --------------------------------------------


@pytest.mark.parametrize(
    ("backend", "expected"),
    [
        (
            "openai",
            {"model": "openai/ft-model-123", "api_key": "${OPENAI_API_KEY}"},
        ),
        (
            "nebius",
            {"model": "nebius/ft-model-123", "api_key": "${NEBIUS_API_KEY}"},
        ),
        (
            "fireworks",
            {"model": "fireworks_ai/ft-model-123", "api_key": "${FIREWORKS_API_KEY}"},
        ),
        (
            "vertex",
            {
                "model": "vertex_ai/ft-model-123",
                "vertex_project": "${GOOGLE_CLOUD_PROJECT}",
                "vertex_location": "${GOOGLE_CLOUD_LOCATION}",
            },
        ),
    ],
)
def test_entry_model_id_backends(backend: str, expected: dict[str, str]) -> None:
    entry, comments = ultrallm.entry(make_job(backend))
    assert entry["litellm_params"] == expected
    assert comments == []


@pytest.mark.parametrize(
    ("backend", "expected_model"),
    [
        ("nebius", "nebius/serving-1"),
        ("azure", "azure/serving-1"),
        ("together", "together_ai/serving-1"),
        ("fireworks", "fireworks_ai/serving-1"),
        ("tinker", "openai/serving-1"),
        ("bedrock", "bedrock/serving-1"),
        ("vertex", "vertex_ai/serving-1"),
        ("custom-openai-compatible", "openai/serving-1"),
    ],
)
def test_entry_prefers_serving_model(backend: str, expected_model: str) -> None:
    job = make_job(backend, serving_model="serving-1", serving_base_url=SERVING_URL)
    assert params(job)["model"] == expected_model


def test_entry_openai_ignores_serving_model() -> None:
    # OpenAI fine-tunes are called by their model id directly.
    job = make_job("openai", serving_model="serving-1", serving_base_url=SERVING_URL)
    assert params(job) == {"model": "openai/ft-model-123", "api_key": "${OPENAI_API_KEY}"}


def test_entry_azure_params() -> None:
    job = make_job("azure", serving_model="my-deployment")
    assert params(job) == {
        "model": "azure/my-deployment",
        "api_base": "${AZURE_OPENAI_ENDPOINT}",
        "api_key": "${AZURE_OPENAI_API_KEY}",
    }


def test_entry_together_params() -> None:
    job = make_job("together", serving_model="my-endpoint", serving_base_url=SERVING_URL)
    assert params(job) == {
        "model": "together_ai/my-endpoint",
        "api_base": SERVING_URL,
        "api_key": "${TOGETHER_API_KEY}",
    }


def test_entry_tinker_params() -> None:
    job = make_job("tinker", serving_model="serving-1", serving_base_url=SERVING_URL)
    assert params(job) == {
        "model": "openai/serving-1",
        "api_base": SERVING_URL,
        "api_key": "${TINKER_API_KEY}",
    }


def test_entry_bedrock_params_have_no_api_key() -> None:
    job = make_job("bedrock", serving_model="arn:aws:bedrock:custom-model")
    assert params(job) == {
        "model": "bedrock/arn:aws:bedrock:custom-model",
        "aws_region_name": "${AWS_REGION}",
    }


def test_entry_unknown_backend_falls_back_to_openai_compatible() -> None:
    job = make_job("simllm", serving_base_url=SERVING_URL)
    assert params(job) == {"model": "openai/ft-model-123", "api_base": SERVING_URL}


@pytest.mark.parametrize("backend", ["together", "tinker", "simllm"])
def test_entry_drops_missing_serving_base_url(backend: str) -> None:
    job = make_job(backend, serving_model="serving-1", serving_base_url=None)
    assert "api_base" not in params(job)


def test_entry_empty_serving_model_falls_back() -> None:
    job = make_job("nebius", serving_model="")
    assert params(job)["model"] == "nebius/ft-model-123"


# --- placeholders and comments ---------------------------------------------


@pytest.mark.parametrize(
    ("backend", "placeholder"),
    [
        ("azure", "azure/<deployment-name>"),
        ("together", "together_ai/<your-endpoint>"),
        ("bedrock", "bedrock/<custom-model-deployment-or-provisioned-arn>"),
    ],
)
def test_entry_placeholder_when_not_deployed_yet(backend: str, placeholder: str) -> None:
    entry, comments = ultrallm.entry(make_job(backend, serving_base_url=SERVING_URL))
    assert entry["litellm_params"]["model"] == placeholder
    assert comments == ["replace the <placeholder> in model once the model is deployed"]


def test_entry_tinker_placeholder_mentions_model_id() -> None:
    entry, comments = ultrallm.entry(make_job("tinker", serving_base_url=SERVING_URL))
    assert entry["litellm_params"]["model"].startswith("openai/<serving-model-id")
    assert "ft-model-123" in entry["litellm_params"]["model"]
    assert comments == ["replace the <placeholder> in model once the model is deployed"]


def test_entry_notes_become_comments_before_placeholder_note() -> None:
    job = make_job("azure", notes=["trained on support tickets", "eval: 0.91"])
    _entry, comments = ultrallm.entry(job)
    assert comments == [
        "trained on support tickets",
        "eval: 0.91",
        "replace the <placeholder> in model once the model is deployed",
    ]


def test_entry_comments_are_a_copy_of_notes() -> None:
    job = make_job("openai", notes=["original note"])
    _entry, comments = ultrallm.entry(job)
    comments.append("mutated")
    assert job.result is not None
    assert job.result.notes == ["original note"]


# --- model_name / slug -----------------------------------------------------


def test_entry_model_name_defaults_to_slug_of_job_name() -> None:
    entry, _comments = ultrallm.entry(make_job("openai", name="Support Small v2"))
    assert entry["model_name"] == "support-small-v2"


def test_entry_explicit_model_name_wins() -> None:
    entry, _comments = ultrallm.entry(make_job("openai"), model_name="my-model")
    assert entry["model_name"] == "my-model"


def test_entry_empty_model_name_falls_back_to_slug() -> None:
    entry, _comments = ultrallm.entry(make_job("openai"), model_name="")
    assert entry["model_name"] == "support-small"


@pytest.mark.parametrize(
    ("name", "slug"),
    [
        ("Qwen3 8B (support)", "qwen3-8b--support"),
        ("  padded name  ", "padded-name"),
        ("under_score.dot-name", "under_score.dot-name"),
        ("a/b\\c:d", "a-b-c-d"),
        ("café ☕", "café"),
        ("!!!", "distilled"),
        ("", "distilled"),
    ],
)
def test_entry_slug_edge_cases(name: str, slug: str) -> None:
    entry, _comments = ultrallm.entry(make_job("openai", name=name))
    assert entry["model_name"] == slug


# --- model_info and entry shape --------------------------------------------


def test_entry_model_info_records_provenance() -> None:
    job = make_job("together", serving_model="my-endpoint", serving_base_url=SERVING_URL)
    entry, _comments = ultrallm.entry(job)
    assert entry["model_info"] == {
        "lmdistill_job": job.id,
        "backend": "together",
        "base_model": "Qwen/Qwen3-8B",
        "recipe": "sft",
        "trained_model": "ft-model-123",
    }
    assert list(entry) == ["model_name", "litellm_params", "model_info"]


def test_entry_returns_fresh_dict_each_call() -> None:
    job = make_job("openai")
    first, _ = ultrallm.entry(job)
    first["litellm_params"]["model"] = "mutated"
    second, _ = ultrallm.entry(job)
    assert second["litellm_params"]["model"] == "openai/ft-model-123"


@pytest.mark.parametrize(
    "backend",
    ["openai", "nebius", "azure", "together", "fireworks", "tinker", "bedrock", "vertex", "simllm"],
)
def test_entry_never_embeds_literal_credentials(backend: str) -> None:
    # Keys are always ${ENV_VAR} references (or absent), never literal values.
    job = make_job(backend, serving_model="serving-1", serving_base_url=SERVING_URL)
    env_ref_keys = {"api_key", "aws_region_name", "vertex_project", "vertex_location"}
    if backend == "azure":  # azure's api_base is an env reference, not a serving URL
        env_ref_keys.add("api_base")
    for key, value in params(job).items():
        if key in env_ref_keys:
            assert isinstance(value, str) and value.startswith("${"), (backend, key, value)


# --- jobs without a result -------------------------------------------------


@pytest.mark.parametrize(
    "state", [JobState.PENDING, JobState.RUNNING, JobState.FAILED, JobState.CANCELLED]
)
def test_entry_without_result_raises(state: JobState) -> None:
    job = make_job("openai", state=state, with_result=False)
    with pytest.raises(
        ValueError, match=rf"job {job.id} has no trained model yet \(state: {state.value}\)"
    ):
        ultrallm.entry(job)


def test_render_without_result_raises() -> None:
    job = make_job("openai", state=JobState.RUNNING, with_result=False)
    with pytest.raises(ValueError, match="has no trained model yet"):
        ultrallm.render(job)


# --- render ----------------------------------------------------------------


def test_render_header_notes_and_yaml_body() -> None:
    job = make_job("azure", notes=["trained on support tickets"])
    text = ultrallm.render(job)
    lines = text.splitlines()
    assert lines[0] == f"# lmdistill job {job.id} (azure, sft) -> ultrallm model_list entry"
    assert "# NOTE: trained on support tickets" in lines
    assert "# NOTE: replace the <placeholder> in model once the model is deployed" in lines
    assert text.endswith("\n")
    body = "\n".join(line for line in lines if not line.startswith("#"))
    parsed = yaml.safe_load(body)
    entry, _comments = ultrallm.entry(job)
    assert parsed == {"model_list": [entry]}


@pytest.mark.parametrize(
    "backend",
    ["openai", "nebius", "azure", "together", "fireworks", "tinker", "bedrock", "vertex", "simllm"],
)
def test_render_yaml_round_trips_for_every_backend(backend: str) -> None:
    job = make_job(backend, serving_model="serving-1", serving_base_url=SERVING_URL)
    text = ultrallm.render(job, model_name="exported")
    body = "\n".join(line for line in text.splitlines() if not line.startswith("#"))
    parsed = yaml.safe_load(body)
    entry, _comments = ultrallm.entry(job, model_name="exported")
    assert parsed == {"model_list": [entry]}
    assert parsed["model_list"][0]["model_name"] == "exported"


def test_render_preserves_env_references_as_strings() -> None:
    text = ultrallm.render(make_job("openai"))
    assert "${OPENAI_API_KEY}" in text
    body = "\n".join(line for line in text.splitlines() if not line.startswith("#"))
    parsed = yaml.safe_load(body)
    assert parsed["model_list"][0]["litellm_params"]["api_key"] == "${OPENAI_API_KEY}"


def test_render_without_notes_has_no_note_lines() -> None:
    text = ultrallm.render(make_job("openai"))
    assert "# NOTE:" not in text
