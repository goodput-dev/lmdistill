from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import respx

from lmdistill import config, dataset
from lmdistill.backends.tinker import FireworksBackend, TinkerBackend
from lmdistill.cli import main
from lmdistill.errors import ConfigError
from lmdistill.jobs import JobRecord, JobState, JobStore
from lmdistill.recipes.loop import TinkerProtocolRunner
from lmdistill.recipes.teachers import OpenAICompatibleTeacher
from lmdistill.testing import fake_tinker

from .conftest import write_config

FAKE = "lmdistill.testing.fake_tinker:FakeServiceClient"


def sft_cfg(tmp_path: Path, canonical: Path, extra: str = "") -> config.ExperimentConfig:
    return config.load(
        write_config(
            tmp_path,
            f"""
name: support-sft
backend: tinker
base_model: Qwen/Qwen3-8B
dataset: {{path: {canonical}}}
hyperparameters: {{epochs: 4, batch_size: 4, learning_rate: 0.0005, lora_rank: 16}}
{extra}
""",
        )
    )


def opd_cfg(
    tmp_path: Path, canonical: Path, teacher: str = "{kind: service, model: Qwen/Qwen3-32B}"
) -> config.ExperimentConfig:
    return config.load(
        write_config(
            tmp_path,
            f"""
name: support-opd
backend: tinker
recipe: on_policy_distill
base_model: Qwen/Qwen3-8B
dataset: {{path: {canonical}}}
hyperparameters: {{learning_rate: 0.0005}}
distill:
  teacher: {teacher}
  steps: 8
  prompts_per_step: 4
  group_size: 2
  max_tokens: 24
""",
        )
    )


def job_for(cfg: config.ExperimentConfig, store: JobStore) -> JobRecord:
    job = JobRecord(
        id=store.new_id("tinker"),
        backend="tinker",
        name=cfg.name,
        recipe=cfg.recipe,
        base_model=cfg.base_model,
    )
    return store.save(job)


def test_sft_loop_trains_and_saves(tmp_path: Path, canonical: Path) -> None:
    cfg = sft_cfg(tmp_path, canonical)
    store = JobStore()
    service = fake_tinker.FakeServiceClient()
    runner = TinkerProtocolRunner(
        service=service, types_ns=fake_tinker.types, cfg=cfg, job=job_for(cfg, store), store=store
    )
    losses: list[float] = []
    runner.progress = lambda m: losses.append(float(m.split("loss ")[1]))
    result = runner.run_sft(dataset.load(canonical))
    assert result.steps == 4 * 3  # 12 examples, batch 4, 4 epochs
    assert losses[-1] < losses[0]
    assert result.checkpoint == "tinker://fake-run-1/sampler_weights/final"
    calls = service.runs[0].calls
    assert calls[:2] == ["forward_backward:cross_entropy", "optim_step"]
    assert service.runs[0].rank == 16
    saved = store.get(runner.job.id)
    assert saved.state is JobState.SUCCEEDED and saved.progress["step"] == 12


def test_on_policy_distillation_reduces_reverse_kl(tmp_path: Path, canonical: Path) -> None:
    cfg = opd_cfg(tmp_path, canonical)
    backend = TinkerBackend(options={})
    store = backend.store
    service = fake_tinker.FakeServiceClient()
    backend._service, backend._types = service, fake_tinker.types
    kls: list[float] = []
    backend.progress = lambda m: kls.append(float(m.split("reverse_kl ")[1].split()[0]))
    prepared = backend.prepare_dataset(cfg, dataset.load(canonical), tmp_path)
    job = backend.submit(cfg, prepared, job_for(cfg, store))
    assert job.state is JobState.SUCCEEDED
    assert len(kls) == 8
    assert kls[-1] < kls[0]
    assert service.runs[0].calls.count("forward_backward:importance_sampling") == 8
    assert (
        job.result is not None
        and job.result.checkpoint == "tinker://fake-run-1/sampler_weights/final"
    )
    assert job.extra["teacher"] == "Qwen/Qwen3-32B on tinker"


def test_openai_compatible_teacher_is_called_with_token_ids(
    tmp_path: Path, canonical: Path
) -> None:
    cfg = opd_cfg(
        tmp_path,
        canonical,
        "{kind: openai_compatible, model: teacher-32b, base_url: 'http://teacher.test/v1', api_key_env: TEACHER_KEY}",
    )
    backend = TinkerBackend(options={})
    backend._service, backend._types = fake_tinker.FakeServiceClient(), fake_tinker.types
    seen: list[list[int]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        import json

        body = json.loads(request.content)
        assert body["echo"] is True and body["logprobs"] == 0
        assert request.headers["authorization"] == "Bearer teacher-secret"
        seen.append(body["prompt"])
        lps = [None] + [-1.0] * (len(body["prompt"]) - 1) + [-0.5]
        return httpx.Response(200, json={"choices": [{"logprobs": {"token_logprobs": lps}}]})

    import os

    os.environ["TEACHER_KEY"] = "teacher-secret"
    try:
        with respx.mock:
            respx.post("http://teacher.test/v1/completions").mock(side_effect=answer)
            prepared = backend.prepare_dataset(cfg, dataset.load(canonical), tmp_path)
            job = backend.submit(cfg, prepared, job_for(cfg, backend.store))
    finally:
        del os.environ["TEACHER_KEY"]
    assert job.state is JobState.SUCCEEDED
    assert all(isinstance(t, int) for t in seen[1])
    assert len(seen) == 1 + 8 * 4 * 2  # probe + steps * prompts * group


def test_openai_teacher_without_prompt_logprobs_is_rejected() -> None:
    with respx.mock:
        respx.post("http://teacher.test/v1/completions").mock(
            return_value=httpx.Response(200, json={"choices": [{"text": "hi", "logprobs": None}]})
        )
        teacher = OpenAICompatibleTeacher("http://teacher.test/v1", "gpt-4o", None)
        with pytest.raises(Exception, match="echoed prompt logprobs"):
            teacher.probe([1, 2, 3])


def test_cancel_marker_stops_loop_and_saves(tmp_path: Path, canonical: Path) -> None:
    cfg = sft_cfg(tmp_path, canonical)
    store = JobStore()
    job = job_for(cfg, store)
    runner = TinkerProtocolRunner(
        service=fake_tinker.FakeServiceClient(),
        types_ns=fake_tinker.types,
        cfg=cfg,
        job=job,
        store=store,
    )

    def progress(msg: str) -> None:
        if msg.startswith("step 2/"):
            store.request_cancel(job.id)

    runner.progress = progress
    result = runner.run_sft(dataset.load(canonical))
    assert result.cancelled and result.steps == 2
    assert result.checkpoint.endswith("cancelled-00002")
    assert store.get(job.id).state is JobState.CANCELLED


def test_cli_train_with_fake_client(
    tmp_path: Path,
    canonical: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("LMDISTILL_TINKER_CLIENT", FAKE)
    cfg_path = write_config(
        tmp_path,
        f"""
name: support-sft
base_model: Qwen/Qwen3-8B
dataset: {{path: {canonical}, validation_fraction: 0.2}}
hyperparameters: {{epochs: 2, batch_size: 4}}
backend_options:
  tinker: {{serving_model_id: "Qwen/Qwen3-8B:peft:32768:serving"}}
""",
    )
    assert main(["--backend", "tinker", "--config", str(cfg_path)]) == 0
    text = capsys.readouterr().out
    assert "estimate  $" in text and "state      succeeded" in text
    job = JobStore().list()[0]
    assert job.extra["fake_client"] == FAKE
    assert main(["export-ultrallm-config", job.id, "--model-name", "support-small"]) == 0
    exported = capsys.readouterr().out
    assert "model_name: support-small" in exported
    assert (
        "openai/Qwen/Qwen3-8B:peft:32768:serving;tinker://fake-run-1/sampler_weights/final"
        in exported
    )
    assert "api_key: ${TINKER_API_KEY}" in exported
    assert main(["models", "--backend", "tinker"]) == 0
    assert "Qwen/Qwen3-32B" in capsys.readouterr().out


def test_tinker_without_key_names_the_variable(tmp_path: Path, canonical: Path) -> None:
    pytest.importorskip("tinker")
    with pytest.raises(ConfigError, match="TINKER_API_KEY"):
        TinkerBackend().service()


def test_fireworks_promotes_final_checkpoint(
    tmp_path: Path, canonical: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LMDISTILL_FIREWORKS_CLIENT", FAKE)
    monkeypatch.setenv("FIREWORKS_ACCOUNT_ID", "acme")
    cfg = sft_cfg(tmp_path, canonical, "output: {suffix: Support Small}")
    backend = FireworksBackend(options={})
    prepared = backend.prepare_dataset(cfg, dataset.load(canonical), tmp_path)
    job = backend.submit(cfg, prepared, job_for(cfg, backend.store))
    assert job.result is not None
    assert job.result.model_id == "accounts/acme/models/support-small"
    assert job.result.serving_base_url == "https://api.fireworks.ai/inference/v1"


def test_fireworks_on_policy_uses_sampler_checkpoints(
    tmp_path: Path, canonical: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LMDISTILL_FIREWORKS_CLIENT", FAKE)
    cfg = opd_cfg(tmp_path, canonical)
    backend = FireworksBackend(options={"output_model_id": "opd-student"})
    prepared = backend.prepare_dataset(cfg, dataset.load(canonical), tmp_path)
    job = backend.submit(cfg, prepared, job_for(cfg, backend.store))
    service = backend.service()
    # one sampler checkpoint per step plus the final one
    assert sum(1 for p in service.checkpoints if "/sampler-" in p) == 8
    assert job.result is not None and job.result.model_id.endswith("/models/opd-student")
