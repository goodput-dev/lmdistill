from __future__ import annotations

import json
from pathlib import Path

import pytest

from lmdistill import dataset, formats
from lmdistill.dataset import LoadReport, Message, Preference, Record
from lmdistill.errors import DatasetError


def test_import_capture_export(captures: Path) -> None:
    report = LoadReport()
    records = dataset.load(captures, report)
    # 6 captured: one truncated (finish_reason=length) and one multimodal are dropped
    assert [r.id for r in records] == ["req-1", "req-2", "req-5", "req-6"]
    assert report.dropped == {"truncated": 1, "multimodal": 1}
    first = records[0]
    assert first.system == "You are a translator."
    assert first.completion == Message(role="assistant", content="Bonjour.")
    assert first.teacher is not None and first.teacher.model == "gpt-4"
    assert first.teacher.logprobs is not None
    assert [t.token for t in first.teacher.logprobs] == ["Bon", "jour", "."]
    assert first.metadata["cluster_id"] == "c1"
    assert first.metadata["source"] == "lmdistill-proxy"


def test_dedupe_and_cluster_selection(captures: Path) -> None:
    records = dataset.load(captures)
    assert len(dataset.dedupe(records)) == 3  # req-2 and req-5 share a prompt
    only_c2 = dataset.select(records, cluster_id="c2")
    assert [r.id for r in only_c2] == ["req-2"]


def test_canonical_roundtrip(tmp_path: Path, canonical: Path) -> None:
    records = dataset.load(canonical)
    out = tmp_path / "copy.jsonl"
    assert dataset.save(records, out) == len(records)
    again = dataset.load(out)
    assert [r.model_dump() for r in again] == [r.model_dump() for r in records]
    first = json.loads(out.read_text().splitlines()[0])
    assert first["schema"] == "lmdistill.dataset.v1"


def test_openai_chat_and_prompt_completion(tmp_path: Path) -> None:
    p = tmp_path / "mixed.jsonl"
    p.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                ]
            }
        )
        + "\n"
        + json.dumps({"prompt": "2+2", "completion": "4"})
        + "\n"
        + json.dumps({"something": "else"})
        + "\n"
    )
    report = LoadReport()
    records = dataset.load(p, report)
    assert len(records) == 2
    assert records[1].messages[1].content == "4"
    assert report.dropped == {"unrecognised format": 1}


def test_bad_json_names_line(tmp_path: Path) -> None:
    p = tmp_path / "bad.jsonl"
    p.write_text('{"messages": []}\nnot json\n')
    with pytest.raises(DatasetError, match=r"bad.jsonl:2"):
        dataset.load(p)


def test_split_is_deterministic(canonical: Path) -> None:
    records = dataset.load(canonical)
    a = dataset.split(records, 0.3)
    b = dataset.split(list(reversed(records)), 0.3)
    assert {r.id for r in a[1]} == {r.id for r in b[1]}
    assert len(a[0]) + len(a[1]) == len(records)


def rec(*msgs: tuple[str, str], pref: bool = False) -> Record:
    r = Record(id="r", messages=[Message(role=role, content=c) for role, c in msgs])  # type: ignore[arg-type]
    if pref:
        r.preference = Preference(
            chosen=Message(role="assistant", content="good"),
            rejected=Message(role="assistant", content="bad"),
        )
    return r


def test_openai_converters() -> None:
    r = rec(("system", "s"), ("user", "q"), ("assistant", "a"), pref=True)
    row, why = formats.openai_sft(r)
    assert why is None and row == {
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a"},
        ]
    }
    row, _ = formats.openai_dpo(r)
    assert row == {
        "input": {
            "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
        },
        "preferred_output": [{"role": "assistant", "content": "good"}],
        "non_preferred_output": [{"role": "assistant", "content": "bad"}],
    }
    assert formats.openai_sft(rec(("user", "q")))[1] == "no assistant turn"
    assert formats.openai_dpo(rec(("user", "q"), ("assistant", "a")))[1] == "no preference pair"


def test_bedrock_converters() -> None:
    r = rec(("system", "Be brief."), ("user", "q"), ("assistant", "a"))
    row, _ = formats.bedrock_conversation(r)
    assert row == {
        "schemaVersion": "bedrock-conversation-2024",
        "messages": [
            {"role": "user", "content": [{"text": "q"}]},
            {"role": "assistant", "content": [{"text": "a"}]},
        ],
        "system": [{"text": "Be brief."}],
    }
    row, _ = formats.bedrock_conversation(r, prompts_only=True)
    assert row is not None and [m["role"] for m in row["messages"]] == ["user"]
    row, _ = formats.bedrock_prompt_completion(r)
    assert row == {"prompt": "Be brief.\n\nq", "completion": "a"}
    multi = rec(("user", "q1"), ("assistant", "a1"), ("user", "q2"), ("assistant", "a2"))
    assert formats.bedrock_prompt_completion(multi)[0] is None
    assert formats.bedrock_uses_conversation("amazon.nova-micro-v1:0:128k")
    assert not formats.bedrock_uses_conversation("meta.llama3-1-8b-instruct-v1:0:128k")


def test_vertex_converters() -> None:
    r = rec(("system", "Be brief."), ("user", "q"), ("assistant", "a"), pref=True)
    row, _ = formats.vertex_sft(r)
    assert row == {
        "contents": [
            {"role": "user", "parts": [{"text": "q"}]},
            {"role": "model", "parts": [{"text": "a"}]},
        ],
        "systemInstruction": {"parts": [{"text": "Be brief."}]},
    }
    row, _ = formats.vertex_preference(r)
    assert row is not None
    assert row["contents"] == [{"role": "user", "parts": [{"text": "q"}]}]
    assert [c["score"] for c in row["completions"]] == [1, 0]
    assert row["completions"][0]["completion"]["parts"][0]["text"] == "good"
