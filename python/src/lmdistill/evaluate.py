"""Teacher data generation and student evaluation over any OpenAI-compatible endpoint."""

from __future__ import annotations

import re
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from lmdistill.dataset import Message, Record, Teacher, TokenLogprob
from lmdistill.errors import BackendError
from lmdistill.http import Http
from lmdistill.lmstore import ScoredSample
from lmdistill.promotion import EvalSummary


class ChatClient:
    def __init__(self, base_url: str, api_key: str | None, provider: str = "endpoint") -> None:
        headers = {"authorization": f"Bearer {api_key}"} if api_key else {}
        self.http = Http(base_url, headers, provider=provider)

    def complete(self, model: str, messages: list[Message], **extra: Any) -> dict[str, Any]:
        body = {"model": model, "messages": [m.model_dump() for m in messages], **extra}
        data = self.http.json("POST", "chat/completions", json=body)
        if not data.get("choices"):
            raise BackendError("chat completion returned no choices")
        return dict(data)


def _parallel(fn: Callable[[Record], Any], records: list[Record], workers: int) -> list[Any]:
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return list(pool.map(fn, records))


def generate(
    client: ChatClient,
    model: str,
    prompts: list[Record],
    *,
    logprobs: bool = False,
    max_tokens: int | None = None,
    temperature: float | None = None,
    workers: int = 4,
) -> list[Record]:
    """Ask the teacher to answer each prompt; returns canonical records with the answers."""

    def one(rec: Record) -> Record | None:
        extra: dict[str, Any] = {}
        if logprobs:
            extra["logprobs"] = True
        if max_tokens is not None:
            extra["max_tokens"] = max_tokens
        if temperature is not None:
            extra["temperature"] = temperature
        data = client.complete(model, rec.prompt, **extra)
        choice = data["choices"][0]
        if choice.get("finish_reason") == "length":
            return None
        text = (choice.get("message") or {}).get("content") or ""
        if not text.strip():
            return None
        lp = (choice.get("logprobs") or {}).get("content")
        return Record(
            id=rec.id,
            messages=[*rec.prompt, Message(role="assistant", content=text)],
            teacher=Teacher(
                model=str(data.get("model") or model),
                logprobs=[TokenLogprob.model_validate(t) for t in lp] if lp else None,
            ),
            metadata={**rec.metadata, "source": "lmdistill-generate", "usage": data.get("usage")},
        )

    return [r for r in _parallel(one, prompts, workers) if r is not None]


# -- scoring -------------------------------------------------------------------

_WORD = re.compile(r"\w+", re.UNICODE)


def _norm(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


def token_f1(prediction: str, reference: str) -> float:
    p, r = _norm(prediction), _norm(reference)
    if not p and not r:
        return 1.0
    if not p or not r:
        return 0.0
    common = sum((Counter(p) & Counter(r)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(r)
    return 2 * precision * recall / (precision + recall)


def exact_match(prediction: str, reference: str) -> float:
    return 1.0 if _norm(prediction) == _norm(reference) else 0.0


@dataclass
class EvalResult:
    samples: list[ScoredSample]
    summary: EvalSummary
    threshold: float


def evaluate(
    client: ChatClient,
    model: str,
    records: list[Record],
    *,
    threshold: float = 0.5,
    max_tokens: int | None = None,
    workers: int = 4,
) -> EvalResult:
    """Score the student's answers against the teacher's (token F1 and exact match)."""
    usable = [r for r in records if r.completion is not None]

    def one(rec: Record) -> ScoredSample:
        start = time.time_ns()
        extra: dict[str, Any] = {"temperature": 0}
        if max_tokens is not None:
            extra["max_tokens"] = max_tokens
        data = client.complete(model, rec.prompt, **extra)
        end = time.time_ns()
        out = ((data["choices"][0].get("message") or {}).get("content")) or ""
        ref = rec.completion.content if rec.completion else ""
        f1 = token_f1(out, ref)
        em = exact_match(out, ref)
        usage = data.get("usage") or {}
        return ScoredSample(
            record_id=rec.id,
            model=str(data.get("model") or model),
            prompt=rec.prompt[-1].content if rec.prompt else "",
            output=out,
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            start_ns=start,
            end_ns=end,
            scores={"lmdistill.token_f1": round(f1, 4), "lmdistill.exact_match": em},
            passed={"lmdistill.token_f1": f1 >= threshold, "lmdistill.exact_match": em == 1.0},
        )

    samples = _parallel(one, usable, workers)
    n = len(samples)
    passed = sum(1 for s in samples if s.passed["lmdistill.token_f1"])
    mean = sum(s.scores["lmdistill.token_f1"] for s in samples) / n if n else 0.0
    return EvalResult(
        samples=samples,
        summary=EvalSummary(samples=n, pass_rate=passed / n if n else 0.0, mean_score=mean),
        threshold=threshold,
    )
