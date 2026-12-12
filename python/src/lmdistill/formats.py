"""Converters from canonical records to each provider's dataset format.

Each converter returns ``None`` (with a reason) for a record it cannot express;
the caller counts the reasons in a :class:`~lmdistill.dataset.LoadReport`.
"""

from __future__ import annotations

from typing import Any

from lmdistill.dataset import Message, Record

Row = dict[str, Any]
Converted = tuple[Row | None, str | None]


def _chat(messages: list[Message]) -> list[dict[str, str]]:
    return [{"role": m.role, "content": m.content} for m in messages]


def _needs_completion(rec: Record) -> str | None:
    if rec.completion is None:
        return "no assistant turn"
    if not any(m.role == "user" for m in rec.prompt):
        return "no user turn"
    return None


# -- OpenAI-shaped (OpenAI, Azure, Nebius, Together) -------------------------


def openai_sft(rec: Record) -> Converted:
    if reason := _needs_completion(rec):
        return None, reason
    return {"messages": _chat(rec.messages)}, None


def openai_dpo(rec: Record) -> Converted:
    if rec.preference is None:
        return None, "no preference pair"
    prompt = rec.prompt
    if not prompt or prompt[-1].role != "user":
        return None, "prompt does not end on a user turn"
    return {
        "input": {"messages": _chat(prompt)},
        "preferred_output": _chat([rec.preference.chosen]),
        "non_preferred_output": _chat([rec.preference.rejected]),
    }, None


# -- Amazon Bedrock -----------------------------------------------------------

# Base models that take the Converse-style "bedrock-conversation-2024" schema.
_CONVERSE_PREFIXES = ("amazon.nova", "meta.llama3-2", "meta.llama3-3")


def bedrock_uses_conversation(base_model: str) -> bool:
    return base_model.startswith(_CONVERSE_PREFIXES)


def bedrock_conversation(rec: Record, *, prompts_only: bool = False) -> Converted:
    turns = [m for m in rec.messages if m.role in ("user", "assistant")]
    if prompts_only:
        turns = [m for m in rec.prompt if m.role in ("user", "assistant")]
        if not turns or turns[-1].role != "user":
            return None, "prompt does not end on a user turn"
    else:
        if reason := _needs_completion(rec):
            return None, reason
    if not turns or turns[0].role != "user":
        return None, "conversation does not start with a user turn"
    row: Row = {
        "schemaVersion": "bedrock-conversation-2024",
        "messages": [{"role": m.role, "content": [{"text": m.content}]} for m in turns],
    }
    if rec.system:
        row["system"] = [{"text": rec.system}]
    return row, None


def bedrock_prompt_completion(rec: Record) -> Converted:
    if reason := _needs_completion(rec):
        return None, reason
    completion = rec.completion
    assert completion is not None
    if len([m for m in rec.prompt if m.role != "system"]) != 1:
        return None, "multi-turn (prompt/completion format is single-turn)"
    user = next(m for m in rec.prompt if m.role == "user")
    prompt = f"{rec.system}\n\n{user.content}" if rec.system else user.content
    return {"prompt": prompt, "completion": completion.content}, None


# -- Google Vertex AI (Gemini) -------------------------------------------------


def _gemini_contents(messages: list[Message]) -> list[Row]:
    out: list[Row] = []
    for m in messages:
        if m.role == "system":
            continue
        role = "model" if m.role == "assistant" else "user"
        out.append({"role": role, "parts": [{"text": m.content}]})
    return out


def vertex_sft(rec: Record) -> Converted:
    if reason := _needs_completion(rec):
        return None, reason
    row: Row = {"contents": _gemini_contents(rec.messages)}
    if rec.system:
        row["systemInstruction"] = {"parts": [{"text": rec.system}]}
    return row, None


def vertex_preference(rec: Record) -> Converted:
    if rec.preference is None:
        return None, "no preference pair"
    prompt = rec.prompt
    if not prompt or prompt[-1].role != "user":
        return None, "prompt does not end on a user turn"
    row: Row = {
        "contents": _gemini_contents(prompt),
        "completions": [
            {
                "score": 1,
                "completion": {"role": "model", "parts": [{"text": rec.preference.chosen.content}]},
            },
            {
                "score": 0,
                "completion": {
                    "role": "model",
                    "parts": [{"text": rec.preference.rejected.content}],
                },
            },
        ],
    }
    if rec.system:
        row["systemInstruction"] = {"parts": [{"text": rec.system}]}
    return row, None
