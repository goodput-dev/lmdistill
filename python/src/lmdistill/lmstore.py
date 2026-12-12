"""Send eval results to LMStore over OTLP/HTTP JSON.

Each eval sample becomes one ``chat`` span with ``gen_ai.*`` attributes, and each
score an ``lmstore.score`` log event linked to that span, in the same shape
``lmstore eval --emit`` writes. Query them with::

    from events() | where event.name = "lmstore.score"
    | summarize mean = avg(event.attributes.score.value) by event.attributes.score.name
"""

from __future__ import annotations

import secrets as _secrets
from dataclasses import dataclass, field
from typing import Any

import httpx

from lmdistill.errors import BackendError
from lmdistill.secrets import optional_env


@dataclass
class ScoredSample:
    record_id: str
    model: str
    prompt: str
    output: str
    input_tokens: int | None
    output_tokens: int | None
    start_ns: int
    end_ns: int
    scores: dict[str, float]
    passed: dict[str, bool]
    trace_id: str = field(default_factory=lambda: _secrets.token_hex(16))
    span_id: str = field(default_factory=lambda: _secrets.token_hex(8))


def _attr(key: str, value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, bool):
        v: dict[str, Any] = {"boolValue": value}
    elif isinstance(value, int):
        v = {"intValue": str(value)}
    elif isinstance(value, float):
        v = {"doubleValue": value}
    else:
        v = {"stringValue": str(value)}
    return {"key": key, "value": v}


def _attrs(pairs: dict[str, Any]) -> list[dict[str, Any]]:
    return [a for a in (_attr(k, v) for k, v in pairs.items()) if a is not None]


def _resource(job_attrs: dict[str, Any]) -> dict[str, Any]:
    return {"attributes": _attrs({"service.name": "lmdistill", **job_attrs})}


def traces_payload(samples: list[ScoredSample], job_attrs: dict[str, Any]) -> dict[str, Any]:
    spans = []
    for s in samples:
        spans.append(
            {
                "traceId": s.trace_id,
                "spanId": s.span_id,
                "name": f"chat {s.model}",
                "kind": 3,
                "startTimeUnixNano": str(s.start_ns),
                "endTimeUnixNano": str(s.end_ns),
                "attributes": _attrs(
                    {
                        "gen_ai.operation.name": "chat",
                        "gen_ai.request.model": s.model,
                        "gen_ai.usage.input_tokens": s.input_tokens,
                        "gen_ai.usage.output_tokens": s.output_tokens,
                        "lmdistill.eval.record_id": s.record_id,
                        "lmdistill.eval.prompt": s.prompt[:4000],
                        "lmdistill.eval.output": s.output[:4000],
                    }
                ),
                "status": {},
            }
        )
    return {
        "resourceSpans": [
            {
                "resource": _resource(job_attrs),
                "scopeSpans": [{"scope": {"name": "lmdistill.eval"}, "spans": spans}],
            }
        ]
    }


def logs_payload(
    samples: list[ScoredSample], job_attrs: dict[str, Any], now_ns: int
) -> dict[str, Any]:
    records = []
    for s in samples:
        for name, value in s.scores.items():
            records.append(
                {
                    "timeUnixNano": str(now_ns),
                    "observedTimeUnixNano": str(now_ns),
                    "severityNumber": 9,
                    "body": {"stringValue": "lmstore.score"},
                    "traceId": s.trace_id,
                    "spanId": s.span_id,
                    "attributes": _attrs(
                        {
                            "event.name": "lmstore.score",
                            "score.name": name,
                            "score.value": float(value),
                            "span.name": f"chat {s.model}",
                            "score.passed": s.passed.get(name),
                            "score.label": "pass" if s.passed.get(name) else "fail",
                            "score.metadata.lmdistill_job": job_attrs.get("lmdistill.job"),
                        }
                    ),
                }
            )
    return {
        "resourceLogs": [
            {
                "resource": _resource(job_attrs),
                "scopeLogs": [{"scope": {"name": "lmdistill.eval"}, "logRecords": records}],
            }
        ]
    }


def emit(
    endpoint: str, samples: list[ScoredSample], job_attrs: dict[str, Any], now_ns: int
) -> None:
    headers = {}
    key = optional_env("LMSTORE_INGEST_KEY")
    if key:
        headers["authorization"] = f"Bearer {key}"
    base = endpoint.rstrip("/")
    with httpx.Client(timeout=30.0, headers=headers) as client:
        for path, payload in (
            ("v1/traces", traces_payload(samples, job_attrs)),
            ("v1/logs", logs_payload(samples, job_attrs, now_ns)),
        ):
            try:
                resp = client.post(f"{base}/{path}", json=payload)
            except httpx.HTTPError as exc:
                raise BackendError(f"lmstore: POST {path} failed: {exc}") from exc
            if resp.status_code >= 400:
                raise BackendError(
                    f"lmstore: POST {path} returned {resp.status_code}: {resp.text[:200]}"
                )
