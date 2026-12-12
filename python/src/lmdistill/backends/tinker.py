"""Thinking Machines Tinker: training loops run here, compute runs on Tinker.

Recipes: SFT (``cross_entropy``) and on-policy distillation
(``importance_sampling`` with reverse-KL advantages). The loop runs in the
foreground of ``lmdistill train``; ``lmdistill train cancel`` from another
shell stops it after the current step and saves a checkpoint.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Callable
from typing import Any, ClassVar

from lmdistill import pricing
from lmdistill.backends.base import Capabilities, ModelInfo, PreparedDataset, TrainingBackend
from lmdistill.config import ExperimentConfig
from lmdistill.errors import ConfigError, MissingExtraError
from lmdistill.jobs import CostEstimate, JobRecord, JobState, TrainedModel
from lmdistill.recipes.loop import TinkerProtocolRunner
from lmdistill.recipes.teachers import (
    OpenAICompatibleTeacher,
    SamplingClientTeacher,
    Teacher,
    resolve,
)
from lmdistill.secrets import optional_env, require_env

TINKER_SERVING_URL = "https://serving.thinkingmachines.dev/prod/oai/api/v1"


def load_factory(spec: str) -> Any:
    module, _, attr = spec.partition(":")
    if not attr:
        raise ConfigError(f"client factory {spec!r} must look like 'package.module:Name'")
    return getattr(importlib.import_module(module), attr)


class TinkerBackend(TrainingBackend):
    name = "tinker"
    title = "Thinking Machines Tinker"
    env_vars: ClassVar[tuple[str, ...]] = ("TINKER_API_KEY",)
    factory_env: ClassVar[str] = "LMDISTILL_TINKER_CLIENT"
    price_table: ClassVar[dict[str, pricing.TokenPrices]] = pricing.TINKER
    capabilities = Capabilities(
        sft=True,
        on_policy_distill=True,
        lora=True,
        download_weights=True,
        serving="Tinker Serving (beta, eligible bases)",
        openai_compatible_serving="yes",
        notes="client-side loop; per-token prefill/sample/train billing",
    )

    def __init__(
        self,
        *args: Any,
        options: dict[str, Any] | None = None,
        progress: Callable[[str], None] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.options = options or {}
        self.progress = progress
        self._service: Any = None
        self._types: Any = None

    # -- SDK access --------------------------------------------------------
    def fake_in_use(self) -> bool:
        return bool(os.environ.get(self.factory_env))

    def service(self) -> Any:
        if self._service is not None:
            return self._service
        spec = os.environ.get(self.factory_env)
        if spec:
            factory = load_factory(spec)
            self._service = factory()
            self._types = (
                getattr(self._service, "types", None)
                or importlib.import_module(factory.__module__).types
            )
            return self._service
        self._service, self._types = self.real_service()
        return self._service

    def real_service(self) -> tuple[Any, Any]:
        try:
            import tinker
        except ImportError as exc:
            raise MissingExtraError("tinker", "tinker") from exc
        key = require_env(self.options.get("api_key_env", "TINKER_API_KEY"), self.title)
        return tinker.ServiceClient(api_key=key), tinker.types

    def types(self) -> Any:
        self.service()
        return self._types

    def sampling_client_factory(self) -> Callable[[Any, str, Any], Any] | None:
        return None

    # -- planning ----------------------------------------------------------
    def estimate_cost(
        self, cfg: ExperimentConfig, prepared: PreparedDataset
    ) -> CostEstimate | None:
        prices = pricing.lookup(self.price_table, cfg.base_model, cfg.pricing)
        if prices is None:
            return CostEstimate(
                usd=None,
                basis=f"no price for {cfg.base_model}; set pricing.train_per_mtok",
                train_tokens=prepared.train_tokens,
            )
        if cfg.recipe == "on_policy_distill" and cfg.distill is not None:
            d = cfg.distill
            rollouts = d.steps * d.prompts_per_step * d.group_size
            prompt_tokens = (prepared.train_tokens / max(1, len(prepared.train))) * rollouts
            sample_tokens = rollouts * d.max_tokens  # upper bound
            train_tokens = prompt_tokens + sample_tokens
            student = pricing.usd(prompt_tokens, prices.prefill) + pricing.usd(
                sample_tokens, prices.sample
            )
            train = pricing.usd(train_tokens, prices.train)
            teacher_prices = pricing.lookup(self.price_table, d.teacher.model, {})
            teacher = pricing.usd(train_tokens, teacher_prices.prefill) if teacher_prices else 0.0
            total = round(student + train + teacher, 2)
            basis = (
                f"upper bound: {rollouts:,} rollouts of <= {d.max_tokens} tokens; "
                f"student sample ${student:.2f} + train ${train:.2f} + teacher prefill ${teacher:.2f}"
                + ("" if teacher_prices or d.teacher.kind != "tinker" else " (no teacher price)")
                + f" (prices read {pricing.PRICES_READ_ON})"
            )
            return CostEstimate(usd=total, basis=basis, train_tokens=int(train_tokens))
        tokens = prepared.train_tokens * cfg.hyperparameters.epochs
        return CostEstimate(
            usd=pricing.usd(tokens, prices.train),
            basis=f"~{tokens:,} training tokens x ${prices.train}/1M (prices read {pricing.PRICES_READ_ON})",
            train_tokens=tokens,
        )

    def describe_submission(
        self, cfg: ExperimentConfig, prepared: PreparedDataset
    ) -> dict[str, Any]:
        hp = cfg.hyperparameters
        plan: dict[str, Any] = {
            "client": f"create_lora_training_client(base_model={cfg.base_model!r}, rank={hp.lora_rank or 32})",
            "examples": len(prepared.train),
        }
        if cfg.recipe == "sft":
            batch = hp.batch_size or 8
            plan["loss"] = "cross_entropy (weights on assistant tokens)"
            plan["steps"] = hp.epochs * -(-len(prepared.train) // batch)
        else:
            d = cfg.distill
            assert d is not None
            plan["loss"] = "importance_sampling (advantage = -coef * reverse KL)"
            plan["steps"] = d.steps
            plan["teacher"] = f"{d.teacher.kind}: {d.teacher.model}"
            plan["rollouts_per_step"] = d.prompts_per_step * d.group_size
        plan["learning_rate"] = hp.learning_rate or 1e-4
        return plan

    # -- running -----------------------------------------------------------
    def teacher(self, cfg: ExperimentConfig) -> Teacher:
        d = cfg.distill
        assert d is not None
        t = d.teacher
        if t.kind in ("tinker", "service"):
            client = resolve(
                self.service().create_sampling_client(model_path=t.checkpoint)
                if t.checkpoint
                else self.service().create_sampling_client(base_model=t.model)
            )
            return SamplingClientTeacher(client, self.types(), f"{t.model} on {self.name}")
        if not t.base_url:
            raise ConfigError(
                "distill.teacher.base_url is required for an openai_compatible teacher"
            )
        key = require_env(t.api_key_env, "the teacher endpoint") if t.api_key_env else None
        return OpenAICompatibleTeacher(t.base_url, t.model, key)

    def submit(self, cfg: ExperimentConfig, prepared: PreparedDataset, job: JobRecord) -> JobRecord:
        runner = TinkerProtocolRunner(
            service=self.service(),
            types_ns=self.types(),
            cfg=cfg,
            job=job,
            store=self.store,
            progress=self.progress,
            sampling_client_factory=self.sampling_client_factory(),
            max_length=int(self.options.get("max_length", 4096)),
        )
        if self.fake_in_use():
            job.extra["fake_client"] = os.environ.get(self.factory_env)
        runner.start()
        if cfg.recipe == "on_policy_distill":
            teacher = self.teacher(cfg)
            if isinstance(teacher, OpenAICompatibleTeacher):
                teacher.probe(runner.tokenizer.encode("Hello, world"))
            job.extra["teacher"] = teacher.description
            result = runner.run_on_policy_distill(prepared.train, teacher)
        else:
            result = runner.run_sft(prepared.train)
        job.result = self.trained_model(cfg, job, result.checkpoint)
        return self.store.save(job)

    def trained_model(self, cfg: ExperimentConfig, job: JobRecord, checkpoint: str) -> TrainedModel:
        serving_id = self.options.get("serving_model_id")
        notes = [f"download the LoRA adapter: tinker checkpoint download {checkpoint}"]
        if not serving_id:
            notes.append(
                "Tinker Serving takes '<serving model id>;<checkpoint>' for serving-eligible bases; "
                "set backend_options.tinker.serving_model_id to emit it"
            )
        return TrainedModel(
            model_id=checkpoint,
            base_model=cfg.base_model,
            checkpoint=checkpoint,
            weights_uri=checkpoint,
            serving_base_url=TINKER_SERVING_URL,
            serving_model=f"{serving_id};{checkpoint}" if serving_id else None,
            notes=notes,
        )

    def refresh(self, job: JobRecord) -> JobRecord:
        # The loop runs in the process that started it and records progress after every step.
        return job

    def cancel(self, job: JobRecord) -> JobRecord:
        if job.state.terminal:
            return job
        self.store.request_cancel(job.id)
        job.state = JobState.CANCELLING
        job.message = (
            "cancel requested; the loop stops after the current step and saves a checkpoint"
        )
        return self.store.save(job)

    def list_models(self) -> list[ModelInfo]:
        svc = self.service()
        caps = None
        if not self.fake_in_use():
            try:
                import tinker

                caps = resolve(tinker.RestClient().get_server_capabilities())
            except Exception:
                caps = None
        if caps is None:
            caps = resolve(svc.get_server_capabilities())
        out = []
        for m in getattr(caps, "supported_models", []) or []:
            name = getattr(m, "model_name", None)
            if name:
                ctx = getattr(m, "max_context_length", None)
                out.append(ModelInfo(id=str(name), detail=f"context {ctx}" if ctx else ""))
        return out


class FireworksBackend(TinkerBackend):
    """Fireworks Training API (Serverless): Tinker-compatible ``FiretitanServiceClient``.

    Fireworks retired managed REST fine-tuning jobs; new training runs through
    this SDK. After training, the final sampler checkpoint is promoted to an
    account model (``accounts/<acct>/models/<id>``) that serves on
    ``https://api.fireworks.ai/inference/v1`` once deployed (or on serverless
    Specialized Model Inference for supported bases).
    """

    name = "fireworks"
    title = "Fireworks Training API"
    env_vars = ("FIREWORKS_API_KEY", "FIREWORKS_ACCOUNT_ID")
    factory_env = "LMDISTILL_FIREWORKS_CLIENT"
    price_table: ClassVar[dict[str, pricing.TokenPrices]] = {
        "accounts/fireworks/models/qwen3p6-35b-a3b": pricing.TokenPrices(train=2.14),
    }
    capabilities = Capabilities(
        sft=True,
        on_policy_distill=True,
        lora=True,
        full_weights=False,
        download_weights=True,
        serving="after promotion: deployment, or serverless SMI on 3 bases",
        openai_compatible_serving="yes",
        notes="managed REST SFT retired; Serverless Training is LoRA-only",
    )
    default_base_url = "https://api.fireworks.ai/training/v1/serverless"

    def real_service(self) -> tuple[Any, Any]:
        try:
            from fireworks.training import sdk
        except ImportError as exc:
            raise MissingExtraError("fireworks-ai[training]", "fireworks") from exc
        key = require_env(self.options.get("api_key_env", "FIREWORKS_API_KEY"), self.title)
        base_url = self.options.get("base_url", self.default_base_url)
        service = sdk.FiretitanServiceClient(api_key=key, base_url=base_url)
        types_ns = sdk.types
        if not hasattr(types_ns, "AdamParams"):
            types_ns.AdamParams = sdk.AdamParams
        return service, types_ns

    def control(self) -> Any:
        if self.fake_in_use():
            from lmdistill.testing.fake_tinker import FakeFireworksControl

            return FakeFireworksControl(self.service(), account=self.account() or "fake")
        from fireworks.training import sdk

        return sdk.FireworksClient(api_key=require_env("FIREWORKS_API_KEY", self.title))

    def account(self) -> str | None:
        return self.options.get("account_id") or optional_env("FIREWORKS_ACCOUNT_ID")

    def sampling_client_factory(self) -> Callable[[Any, str, Any], Any] | None:
        def make(service: Any, path: str, tokenizer: Any) -> Any:
            try:
                return resolve(service.create_sampling_client(model_path=path, tokenizer=tokenizer))
            except TypeError:
                return resolve(service.create_sampling_client(model_path=path))

        return make

    def trained_model(self, cfg: ExperimentConfig, job: JobRecord, checkpoint: str) -> TrainedModel:
        output_id = str(self.options.get("output_model_id") or _slug(cfg.output.suffix or cfg.name))
        ctl = self.control()
        rows = ctl.list_training_session_checkpoints(self.service().training_session_name)
        promotable = [r for r in rows if r.get("promotable")]
        notes: list[str] = []
        model_id = checkpoint
        if promotable:
            target = max(promotable, key=lambda r: str(r.get("createTime", "")))
            promoted = ctl.promote_session_checkpoint(
                name=target["name"], output_model_id=output_id, base_model=cfg.base_model
            )
            name = (
                promoted.get("name")
                if isinstance(promoted, dict)
                else getattr(promoted, "name", None)
            )
            model_id = str(name or f"accounts/{self.account()}/models/{output_id}")
            notes.append(
                "serve it with an on-demand deployment (firectl deployment create "
                f"{model_id}) or Specialized Model Inference if the base is supported"
            )
        else:
            notes.append("no promotable sampler checkpoint was listed; promote one manually")
        return TrainedModel(
            model_id=model_id,
            base_model=cfg.base_model,
            checkpoint=checkpoint,
            serving_base_url="https://api.fireworks.ai/inference/v1",
            serving_model=model_id if model_id.startswith("accounts/") else None,
            notes=notes,
        )

    def list_models(self) -> list[ModelInfo]:
        if self.fake_in_use():
            return super().list_models()
        account = self.account()
        if not account:
            raise ConfigError("set FIREWORKS_ACCOUNT_ID (or backend_options.fireworks.account_id)")
        from lmdistill.http import Http

        key = require_env("FIREWORKS_API_KEY", self.title)
        http = Http(
            "https://api.fireworks.ai", {"authorization": f"Bearer {key}"}, provider=self.name
        )
        data = http.json("GET", f"v1/accounts/{account}/models", params={"pageSize": 200})
        return [
            ModelInfo(id=str(m.get("name")), detail=str(m.get("state", "")))
            for m in data.get("models", [])
            if m.get("name")
        ]


def _slug(text: str) -> str:
    out = "".join(c if c.isalnum() else "-" for c in text.lower()).strip("-")
    while "--" in out:
        out = out.replace("--", "-")
    return (out or "lmdistill-model")[:63]
