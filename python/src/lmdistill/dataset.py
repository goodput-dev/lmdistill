"""The canonical dataset (``lmdistill.dataset.v1``) and its importers.

One JSON object per line::

    {"schema": "lmdistill.dataset.v1", "id": "...",
     "messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}],
     "teacher": {"model": "...", "logprobs": [{"token": "...", "logprob": -0.1}]},
     "preference": {"chosen": {...}, "rejected": {...}},
     "metadata": {...}}

Importers read the capture proxy's export (one ``ObservationEnvelope`` per line,
from ``lmdistill export``) and plain OpenAI chat JSONL.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from lmdistill.errors import DatasetError

SCHEMA = "lmdistill.dataset.v1"
Role = Literal["system", "user", "assistant", "tool"]


class Message(BaseModel):
    model_config = ConfigDict(extra="ignore")
    role: Role
    content: str


class TokenLogprob(BaseModel):
    model_config = ConfigDict(extra="ignore")
    token: str
    logprob: float
    top_logprobs: list[dict[str, Any]] | None = None


class Teacher(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str | None = None
    provider: str | None = None
    logprobs: list[TokenLogprob] | None = None


class Preference(BaseModel):
    chosen: Message
    rejected: Message


class Record(BaseModel):
    model_config = ConfigDict(extra="ignore")
    schema_: str = Field(default=SCHEMA, alias="schema")
    id: str
    messages: list[Message]
    teacher: Teacher | None = None
    preference: Preference | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(self.model_dump(by_alias=True, exclude_none=True), ensure_ascii=False)

    # -- views used by the adapters ---------------------------------------
    @property
    def prompt(self) -> list[Message]:
        """Messages before the final assistant turn (or all of them if there is none)."""
        if self.messages and self.messages[-1].role == "assistant":
            return self.messages[:-1]
        return list(self.messages)

    @property
    def completion(self) -> Message | None:
        if self.messages and self.messages[-1].role == "assistant":
            return self.messages[-1]
        return None

    @property
    def system(self) -> str | None:
        parts = [m.content for m in self.messages if m.role == "system"]
        return "\n\n".join(parts) if parts else None


@dataclass
class LoadReport:
    kept: int = 0
    dropped: dict[str, int] = field(default_factory=dict)

    def drop(self, reason: str) -> None:
        self.dropped[reason] = self.dropped.get(reason, 0) + 1

    def summary(self) -> str:
        if not self.dropped:
            return f"{self.kept} records"
        reasons = ", ".join(f"{n} {r}" for r, n in sorted(self.dropped.items()))
        return f"{self.kept} records ({reasons} dropped)"


# ---------------------------------------------------------------------------
# Reading and writing
# ---------------------------------------------------------------------------


def _iter_json_lines(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    try:
        handle = path.open(encoding="utf-8")
    except OSError as exc:
        raise DatasetError(f"cannot read {path}: {exc.strerror}") from exc
    with handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(f"{path}:{lineno}: not JSON ({exc.msg})") from exc
            if not isinstance(obj, dict):
                raise DatasetError(f"{path}:{lineno}: expected a JSON object")
            yield lineno, obj


def load(path: str | Path, report: LoadReport | None = None) -> list[Record]:
    """Load a canonical file, or detect and import a capture export / OpenAI chat file."""
    report = report if report is not None else LoadReport()
    out: list[Record] = []
    for lineno, obj in _iter_json_lines(Path(path)):
        rec = from_any(obj, fallback_id=f"{Path(path).stem}-{lineno}", report=report)
        if rec is not None:
            out.append(rec)
            report.kept += 1
    return out


def save(records: Iterable[Record], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(rec.to_json() + "\n")
            n += 1
    return n


def write_jsonl(rows: Iterable[dict[str, Any]], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


# ---------------------------------------------------------------------------
# Importers
# ---------------------------------------------------------------------------


def _content_text(content: Any, report: LoadReport) -> str | None:
    """Text of an OpenAI message content (string or parts). None if it has non-text parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                texts.append(str(part.get("text", "")))
            else:
                return None
        return "".join(texts)
    return None


def _messages(raw: Any, report: LoadReport) -> list[Message] | None:
    if not isinstance(raw, list) or not raw:
        report.drop("no messages")
        return None
    out: list[Message] = []
    for m in raw:
        if not isinstance(m, dict):
            report.drop("malformed message")
            return None
        if m.get("tool_calls"):
            report.drop("tool calls")
            return None
        text = _content_text(m.get("content"), report)
        if text is None:
            report.drop("multimodal")
            return None
        role = m.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            report.drop("unknown role")
            return None
        out.append(Message(role=role, content=text))
    return out


def from_any(obj: dict[str, Any], *, fallback_id: str, report: LoadReport) -> Record | None:
    if obj.get("schema") == SCHEMA:
        try:
            return Record.model_validate(obj)
        except ValidationError as exc:
            raise DatasetError(f"record {obj.get('id', fallback_id)}: {exc}") from exc
    if "request" in obj and "response" in obj and "metadata" in obj:
        return from_observation(obj, report=report)
    if "messages" in obj:
        msgs = _messages(obj["messages"], report)
        if msgs is None:
            return None
        return Record(id=str(obj.get("id") or fallback_id), messages=msgs)
    if "prompt" in obj and "completion" in obj:
        return Record(
            id=str(obj.get("id") or fallback_id),
            messages=[
                Message(role="user", content=str(obj["prompt"])),
                Message(role="assistant", content=str(obj["completion"])),
            ],
        )
    report.drop("unrecognised format")
    return None


def from_observation(obj: dict[str, Any], *, report: LoadReport) -> Record | None:
    """Convert one ``ObservationEnvelope`` (Rust capture proxy) into a canonical record."""
    meta = obj.get("metadata") or {}
    request = obj.get("request") or {}
    response = obj.get("response") or {}
    choices = response.get("choices") or []
    if not choices:
        report.drop("no choices")
        return None
    choice = choices[0]
    if choice.get("finish_reason") == "length":
        report.drop("truncated")
        return None
    msgs = _messages(request.get("messages"), report)
    if msgs is None:
        return None
    answer = choice.get("message") or {}
    if answer.get("tool_calls"):
        report.drop("tool calls")
        return None
    text = _content_text(answer.get("content"), report)
    if text is None:
        report.drop("multimodal")
        return None
    if not text.strip():
        report.drop("empty completion")
        return None
    msgs.append(Message(role="assistant", content=text))

    teacher_lp: list[TokenLogprob] | None = None
    lp = (choice.get("logprobs") or {}).get("content")
    if isinstance(lp, list) and lp:
        teacher_lp = [TokenLogprob.model_validate(t) for t in lp]

    metadata = {
        k: meta.get(k)
        for k in ("tenant_id", "cluster_id", "latency_ms", "cost_usd", "timestamp")
        if meta.get(k) is not None
    }
    metadata["source"] = "lmdistill-proxy"
    if response.get("usage"):
        metadata["usage"] = response["usage"]
    return Record(
        id=str(meta.get("request_id") or response.get("id") or "obs"),
        messages=msgs,
        teacher=Teacher(
            model=response.get("model") or meta.get("actual_model"),
            provider=meta.get("provider"),
            logprobs=teacher_lp,
        ),
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def prompt_key(rec: Record) -> str:
    raw = json.dumps([m.model_dump() for m in rec.prompt], sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


def dedupe(records: Iterable[Record]) -> list[Record]:
    seen: set[str] = set()
    out: list[Record] = []
    for rec in records:
        key = prompt_key(rec)
        if key not in seen:
            seen.add(key)
            out.append(rec)
    return out


def split(records: list[Record], validation_fraction: float) -> tuple[list[Record], list[Record]]:
    """Deterministic split on a hash of the prompt, so re-runs put each prompt on the same side."""
    if validation_fraction <= 0:
        return list(records), []
    train: list[Record] = []
    val: list[Record] = []
    threshold = int(validation_fraction * 10_000)
    for rec in records:
        bucket = int(prompt_key(rec)[:8], 16) % 10_000
        (val if bucket < threshold else train).append(rec)
    return train, val


def select(
    records: list[Record],
    *,
    cluster_id: str | None = None,
    max_records: int | None = None,
    dedupe_prompts: bool = True,
) -> list[Record]:
    out = records
    if cluster_id is not None:
        out = [r for r in out if str(r.metadata.get("cluster_id")) == cluster_id]
    if dedupe_prompts:
        out = dedupe(out)
    if max_records is not None:
        out = out[:max_records]
    return out


def approx_tokens(text: str) -> int:
    """Rough token count (4 characters per token) for cost estimates only."""
    return max(1, (len(text) + 3) // 4)


def record_tokens(rec: Record) -> int:
    return sum(approx_tokens(m.content) + 4 for m in rec.messages)
