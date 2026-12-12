"""Pure functions for the Tinker-protocol recipes. No SDK imports, so they are unit-testable.

On-policy distillation (Thinking Machines, "On-Policy Distillation", 2025-10-27;
``tinker_cookbook/distillation/train_on_policy.py``):

* the student samples a completion and keeps its per-token logprobs ``s_t``;
* the teacher scores the same tokens, giving ``q_t``;
* per-token reverse KL estimate ``k_t = s_t - q_t``;
* advantage ``A_t = -coef * k_t`` (optionally the discounted sum of future
  ``k``), on completion tokens only;
* the update is the ``importance_sampling`` loss with those advantages.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class DatumArrays:
    """Inputs for one Tinker ``Datum``: ``model_input`` tokens plus ``loss_fn_inputs``."""

    input_tokens: list[int]
    target_tokens: list[int]
    weights: list[float] | None = None
    logprobs: list[float] | None = None
    advantages: list[float] | None = None

    def loss_fn_inputs(self) -> dict[str, list[int] | list[float]]:
        out: dict[str, list[int] | list[float]] = {"target_tokens": self.target_tokens}
        for key in ("weights", "logprobs", "advantages"):
            value = getattr(self, key)
            if value is not None:
                out[key] = value
        return out


def sft_arrays(
    prompt: Sequence[int], completion: Sequence[int], max_length: int | None = None
) -> DatumArrays:
    """Next-token prediction on ``prompt + completion`` with weight 1 on completion targets only."""
    if not completion:
        raise ValueError("completion is empty")
    tokens = list(prompt) + list(completion)
    weights = [0.0] * len(prompt) + [1.0] * len(completion)
    if max_length is not None and len(tokens) > max_length:
        tokens = tokens[:max_length]
        weights = weights[:max_length]
    return DatumArrays(input_tokens=tokens[:-1], target_tokens=tokens[1:], weights=weights[1:])


def reverse_kl(
    student_logprobs: Sequence[float], teacher_logprobs: Sequence[float | None]
) -> list[float]:
    """Per-token reverse-KL estimate ``log p_student(x_t) - log p_teacher(x_t)``."""
    if len(student_logprobs) != len(teacher_logprobs):
        raise ValueError(
            f"student has {len(student_logprobs)} logprobs, teacher {len(teacher_logprobs)}"
        )
    out = []
    for s, t in zip(student_logprobs, teacher_logprobs):
        if t is None:
            raise ValueError("teacher logprob missing for a completion token")
        out.append(float(s) - float(t))
    return out


def discounted_future_sum(values: Sequence[float], gamma: float) -> list[float]:
    """``out_t = sum_{k>=t} gamma^(k-t) * values_k``."""
    out = [0.0] * len(values)
    running = 0.0
    for i in range(len(values) - 1, -1, -1):
        running = values[i] + gamma * running
        out[i] = running
    return out


def kl_advantages(kl: Sequence[float], coef: float = 1.0, discount: float = 0.0) -> list[float]:
    """Advantages for on-policy distillation: ``-coef * k`` or its discounted future sum."""
    base = discounted_future_sum(kl, discount) if discount > 0 else list(kl)
    return [-coef * v for v in base]


def opd_arrays(
    prompt: Sequence[int],
    completion: Sequence[int],
    student_logprobs: Sequence[float],
    teacher_logprobs: Sequence[float | None],
    *,
    coef: float = 1.0,
    discount: float = 0.0,
) -> tuple[DatumArrays, list[float]]:
    """Datum arrays for the ``importance_sampling`` loss, and the per-token reverse KL.

    Prompt targets get logprob 0 and advantage 0, so they contribute nothing.
    """
    if len(completion) != len(student_logprobs):
        raise ValueError("completion and student logprobs differ in length")
    kl = reverse_kl(student_logprobs, teacher_logprobs)
    adv = kl_advantages(kl, coef, discount)
    tokens = list(prompt) + list(completion)
    n_prompt_targets = len(prompt) - 1
    return (
        DatumArrays(
            input_tokens=tokens[:-1],
            target_tokens=tokens[1:],
            logprobs=[0.0] * n_prompt_targets + [float(x) for x in student_logprobs],
            advantages=[0.0] * n_prompt_targets + adv,
        ),
        kl,
    )


def cross_entropy_loss(target_logprobs: Sequence[float], weights: Sequence[float]) -> float:
    """Weighted negative log-likelihood, summed (Tinker's ``cross_entropy``)."""
    return -sum(lp * w for lp, w in zip(target_logprobs, weights))


def mean_nll(target_logprobs: Sequence[float], weights: Sequence[float]) -> float:
    total = sum(weights)
    return cross_entropy_loss(target_logprobs, weights) / total if total else 0.0


def importance_sampling_loss(
    new_logprobs: Sequence[float], sampler_logprobs: Sequence[float], advantages: Sequence[float]
) -> float:
    """``-sum_t exp(new_t - sampler_t) * A_t`` (Tinker's ``importance_sampling``)."""
    return -sum(math.exp(n - s) * a for n, s, a in zip(new_logprobs, sampler_logprobs, advantages))
