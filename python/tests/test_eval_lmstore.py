from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import respx

from lmdistill import lmstore
from lmdistill.cli import main
from lmdistill.evaluate import exact_match, token_f1
from lmdistill.promotion import EvalSummary, PromotionCriteria


def test_scores() -> None:
    assert token_f1("Paris is the capital", "The capital is Paris") == pytest.approx(1.0)
    assert token_f1("Paris", "Lyon") == 0.0
    assert token_f1("the cat sat", "the cat") == pytest.approx(0.8)
    assert exact_match("Gracias.", "gracias") == 1.0


def test_promotion_gate() -> None:
    c = PromotionCriteria(
        min_samples=10, min_pass_rate=0.9, min_mean_score=0.8, min_cost_reduction=0.5
    )
    assert c.check(EvalSummary(5, 1.0, 1.0)) == (False, "need 10+ samples (have 5)")
    assert c.check(EvalSummary(20, 0.85, 0.9))[0] is False
    assert c.check(
        EvalSummary(20, 0.95, 0.9, student_cost_per_request=0.8, teacher_cost_per_request=1.0)
    )[1].startswith("cost reduction")
    assert c.check(EvalSummary(20, 0.95, 0.9, 0.1, 1.0)) == (True, "all criteria met")


def test_otlp_payload_shapes() -> None:
    s = lmstore.ScoredSample(
        "r1",
        "student",
        "q",
        "a",
        5,
        3,
        1,
        2,
        {"lmdistill.token_f1": 0.5},
        {"lmdistill.token_f1": True},
        trace_id="a" * 32,
        span_id="b" * 16,
    )
    traces = lmstore.traces_payload([s], {"lmdistill.job": "j"})
    span = traces["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    attrs = {a["key"]: a["value"] for a in span["attributes"]}
    assert attrs["gen_ai.operation.name"] == {"stringValue": "chat"}
    assert attrs["gen_ai.usage.input_tokens"] == {"intValue": "5"}
    logs = lmstore.logs_payload([s], {"lmdistill.job": "j"}, 10)
    rec = logs["resourceLogs"][0]["scopeLogs"][0]["logRecords"][0]
    la = {a["key"]: a["value"] for a in rec["attributes"]}
    assert la["event.name"] == {"stringValue": "lmstore.score"}
    assert la["score.value"] == {"doubleValue": 0.5} and la["score.passed"] == {"boolValue": True}
    assert rec["traceId"] == span["traceId"] and rec["spanId"] == span["spanId"]


@respx.mock
def test_eval_command_sends_to_lmstore(
    tmp_path: Path,
    canonical: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def answer(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        question = body["messages"][-1]["content"]
        reply = "Paris is the capital of France." if "France" in question else "I am not sure."
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "choices": [{"message": {"role": "assistant", "content": reply}}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 6},
            },
        )

    respx.post("http://student.test/v1/chat/completions").mock(side_effect=answer)
    traces = respx.post("http://lmstore.test:4318/v1/traces").mock(
        return_value=httpx.Response(200, json={})
    )
    logs = respx.post("http://lmstore.test:4318/v1/logs").mock(
        return_value=httpx.Response(200, json={})
    )
    monkeypatch.setenv("LMSTORE_INGEST_KEY", "ingest-key")
    code = main(
        [
            "eval",
            "--dataset",
            str(canonical),
            "--base-url",
            "http://student.test/v1",
            "--model",
            "student",
            "--min-samples",
            "5",
            "--lmstore-otlp",
            "http://lmstore.test:4318",
        ]
    )
    out = capsys.readouterr().out
    assert code == 2  # the student fails the promotion gate
    assert "evaluated student on 12 held-out prompts" in out and "HOLD" in out
    assert traces.called and logs.called
    assert logs.calls.last.request.headers["authorization"] == "Bearer ingest-key"
    records = json.loads(logs.calls.last.request.content)["resourceLogs"][0]["scopeLogs"][0][
        "logRecords"
    ]
    assert len(records) == 24
