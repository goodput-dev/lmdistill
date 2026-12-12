"""Training loops for Tinker-protocol services (Tinker, Fireworks Training API, ...).

The loops need only this structural subset of the Tinker SDK:

* ``service.create_lora_training_client(base_model=, rank=)``
* ``training.forward_backward(data, loss_fn)``, ``training.optim_step(AdamParams)``,
  ``training.save_weights_for_sampler(name)``, ``training.get_tokenizer()``
* ``sampling.sample(prompt=, num_samples=, sampling_params=)``
* ``types.Datum``, ``types.ModelInput.from_ints``, ``types.SamplingParams``, ``types.AdamParams``

Every call may return a future; :func:`resolve` waits on it.
"""

from __future__ import annotations

import logging
import math
import random
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from lmdistill.config import ExperimentConfig
from lmdistill.dataset import Record
from lmdistill.jobs import JobRecord, JobState, JobStore, fmt_metric
from lmdistill.recipes import opd_math
from lmdistill.recipes.render import render_example, render_prompt
from lmdistill.recipes.teachers import Teacher, resolve

log = logging.getLogger("lmdistill.loop")

Progress = Callable[[str], None]


@dataclass
class LoopResult:
    checkpoint: str
    steps: int
    cancelled: bool
    last_metric: float | None


class Cancelled(Exception):
    pass


def _batches(items: Sequence[Record], size: int, rng: random.Random) -> Iterator[list[Record]]:
    order = list(items)
    rng.shuffle(order)
    for i in range(0, len(order), size):
        yield order[i : i + size]


class TinkerProtocolRunner:
    def __init__(
        self,
        *,
        service: Any,
        types_ns: Any,
        cfg: ExperimentConfig,
        job: JobRecord,
        store: JobStore,
        progress: Progress | None = None,
        sampling_client_factory: Callable[[Any, str, Any], Any] | None = None,
        max_length: int = 4096,
    ) -> None:
        self.service = service
        self.types = types_ns
        self.cfg = cfg
        self.job = job
        self.store = store
        self.progress = progress or (lambda msg: log.info(msg))
        self.sampling_client_factory = sampling_client_factory
        self.max_length = max_length
        self.rng = random.Random(cfg.hyperparameters.seed or 0)
        self.training: Any = None
        self.tokenizer: Any = None

    # -- setup -------------------------------------------------------------
    def start(self) -> None:
        rank = self.cfg.hyperparameters.lora_rank or 32
        self.training = resolve(
            self.service.create_lora_training_client(base_model=self.cfg.base_model, rank=rank)
        )
        self.tokenizer = self.training.get_tokenizer()
        self.job.state = JobState.RUNNING
        self.job.provider_state = "training"
        for attr in ("run_id", "model_id"):
            if getattr(self.training, attr, None):
                self.job.remote_id = str(getattr(self.training, attr))
                break
        self.store.save(self.job)

    def adam(self) -> Any:
        lr = self.cfg.hyperparameters.learning_rate or 1e-4
        return self.types.AdamParams(learning_rate=lr)

    def datum(self, arrays: opd_math.DatumArrays) -> Any:
        return self.types.Datum(
            model_input=self.types.ModelInput.from_ints(tokens=arrays.input_tokens),
            loss_fn_inputs=arrays.loss_fn_inputs(),
        )

    def save(self, name: str) -> str:
        out = resolve(self.training.save_weights_for_sampler(name=name))
        path = str(getattr(out, "path", out))
        self.job.progress["checkpoint"] = path
        return path

    def check_cancel(self) -> None:
        if self.store.cancel_requested(self.job.id):
            raise Cancelled()

    def step_done(self, step: int, total: int, metrics: dict[str, float]) -> None:
        self.job.progress.update({"step": step, "total_steps": total, **metrics})
        self.store.save(self.job)
        shown = "  ".join(f"{k} {fmt_metric(v)}" for k, v in metrics.items())
        self.progress(f"step {step}/{total}  {shown}")
        every = self.cfg.output.save_every
        if every and step % every == 0 and step < total:
            self.save(f"step-{step:05d}")

    def finish(self, step: int, total: int, cancelled: bool, metric: float | None) -> LoopResult:
        path = self.save("final" if not cancelled else f"cancelled-{step:05d}")
        self.job.state = JobState.CANCELLED if cancelled else JobState.SUCCEEDED
        self.job.provider_state = "cancelled" if cancelled else "completed"
        self.store.save(self.job)
        return LoopResult(checkpoint=path, steps=step, cancelled=cancelled, last_metric=metric)

    # -- recipe (a): SFT ----------------------------------------------------
    def run_sft(self, records: Sequence[Record]) -> LoopResult:
        if self.training is None:
            self.start()
        examples: list[opd_math.DatumArrays] = []
        for rec in records:
            prompt, completion = render_example(self.tokenizer, rec)
            examples.append(opd_math.sft_arrays(prompt, completion, self.max_length))
        if not examples:
            raise ValueError("no training examples")
        hp = self.cfg.hyperparameters
        batch = hp.batch_size or 8
        per_epoch = math.ceil(len(examples) / batch)
        total = per_epoch * hp.epochs
        step = 0
        metric: float | None = None
        order = list(range(len(examples)))
        try:
            for _epoch in range(hp.epochs):
                self.rng.shuffle(order)
                for i in range(0, len(order), batch):
                    self.check_cancel()
                    chunk = [examples[j] for j in order[i : i + batch]]
                    fb = self.training.forward_backward(
                        [self.datum(a) for a in chunk], "cross_entropy"
                    )
                    opt = self.training.optim_step(self.adam())
                    out = resolve(fb)
                    resolve(opt)
                    metric = _mean_nll(out, chunk)
                    step += 1
                    self.step_done(step, total, {"loss": metric})
        except (Cancelled, KeyboardInterrupt):
            return self.finish(step, total, True, metric)
        return self.finish(step, total, False, metric)

    # -- recipe (b): on-policy distillation -----------------------------------
    def sampler(self, step: int) -> Any:
        if self.sampling_client_factory is None and hasattr(
            self.training, "save_weights_and_get_sampling_client"
        ):
            return resolve(self.training.save_weights_and_get_sampling_client())
        path = self.save(f"sampler-{step:05d}")
        if self.sampling_client_factory is not None:
            return self.sampling_client_factory(self.service, path, self.tokenizer)
        return resolve(self.service.create_sampling_client(model_path=path))

    def run_on_policy_distill(self, records: Sequence[Record], teacher: Teacher) -> LoopResult:
        if self.training is None:
            self.start()
        d = self.cfg.distill
        assert d is not None
        prompts = [render_prompt(self.tokenizer, r.prompt) for r in records if r.prompt]
        prompts = [p for p in prompts if 1 < len(p) < self.max_length]
        if not prompts:
            raise ValueError("no prompts to distil on")
        params = self.types.SamplingParams(max_tokens=d.max_tokens, temperature=d.temperature)
        step = 0
        metric: float | None = None
        try:
            while step < d.steps:
                self.check_cancel()
                sampler = self.sampler(step)
                batch = [
                    prompts[self.rng.randrange(len(prompts))] for _ in range(d.prompts_per_step)
                ]
                futures = [
                    sampler.sample(
                        prompt=self.types.ModelInput.from_ints(tokens=p),
                        num_samples=d.group_size,
                        sampling_params=params,
                    )
                    for p in batch
                ]
                rollouts: list[tuple[list[int], list[int], list[float]]] = []
                for p, fut in zip(batch, futures):
                    for seq in resolve(fut).sequences:
                        tokens = list(seq.tokens)
                        lps = list(seq.logprobs or [])
                        if tokens and len(lps) == len(tokens):
                            rollouts.append((p, tokens, lps))
                if not rollouts:
                    raise ValueError("the student sampler returned no usable sequences")
                scored = teacher.logprobs_many([p + t for p, t, _ in rollouts])
                datums = []
                kls: list[float] = []
                for (p, t, lps), tlp in zip(rollouts, scored):
                    arrays, kl = opd_math.opd_arrays(
                        p,
                        t,
                        lps,
                        tlp[len(p) :],
                        coef=d.kl_penalty_coef,
                        discount=d.kl_discount_factor,
                    )
                    datums.append(self.datum(arrays))
                    kls.extend(kl)
                fb = self.training.forward_backward(datums, "importance_sampling")
                opt = self.training.optim_step(self.adam())
                resolve(fb)
                resolve(opt)
                metric = sum(kls) / len(kls)
                step += 1
                self.step_done(
                    step,
                    d.steps,
                    {"reverse_kl": metric, "tokens": float(len(kls))},
                )
        except (Cancelled, KeyboardInterrupt):
            return self.finish(step, d.steps, True, metric)
        return self.finish(step, d.steps, False, metric)


def _mean_nll(out: Any, chunk: Sequence[opd_math.DatumArrays]) -> float:
    """Mean NLL per weighted token from ``loss_fn_outputs[i]["logprobs"]``, else ``loss:sum``."""
    outputs = getattr(out, "loss_fn_outputs", None)
    if outputs:
        total = 0.0
        weight = 0.0
        for o, a in zip(outputs, chunk):
            lps = o["logprobs"]
            lps = lps.tolist() if hasattr(lps, "tolist") else list(lps)
            w = a.weights or []
            total += opd_math.cross_entropy_loss(lps, w)
            weight += sum(w)
        if weight:
            return total / weight
    metrics = getattr(out, "metrics", {}) or {}
    weight = sum(sum(a.weights or []) for a in chunk)
    return float(metrics.get("loss:sum", 0.0)) / (weight or 1.0)
