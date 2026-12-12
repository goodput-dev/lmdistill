"""Render chat messages to token ids with the student's own tokenizer."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from lmdistill.dataset import Message, Record


class Tokenizer(Protocol):
    eos_token_id: Any

    def encode(self, text: str, add_special_tokens: bool = ...) -> list[int]: ...

    def decode(self, ids: Sequence[int]) -> str: ...


def _as_ids(result: Any) -> list[int]:
    if isinstance(result, dict) or hasattr(result, "keys"):
        result = result["input_ids"]
    if result and isinstance(result[0], list):
        result = result[0]
    return [int(x) for x in result]


def _chat(messages: Sequence[Message]) -> list[dict[str, str]]:
    return [{"role": m.role, "content": m.content} for m in messages]


def render_prompt(tok: Any, messages: Sequence[Message]) -> list[int]:
    """Prompt tokens ending with the assistant generation header."""
    if hasattr(tok, "apply_chat_template"):
        return _as_ids(
            tok.apply_chat_template(_chat(messages), tokenize=True, add_generation_prompt=True)
        )
    text = "".join(f"{m.role}: {m.content}\n" for m in messages) + "assistant: "
    return list(tok.encode(text, add_special_tokens=False))


def render_example(tok: Any, rec: Record) -> tuple[list[int], list[int]]:
    """(prompt tokens, completion tokens) for an SFT record."""
    completion = rec.completion
    if completion is None:
        raise ValueError("record has no assistant turn")
    prompt = render_prompt(tok, rec.prompt)
    if hasattr(tok, "apply_chat_template"):
        full = _as_ids(
            tok.apply_chat_template(_chat(rec.messages), tokenize=True, add_generation_prompt=False)
        )
        if full[: len(prompt)] == prompt and len(full) > len(prompt):
            return prompt, full[len(prompt) :]
    ids = list(tok.encode(completion.content, add_special_tokens=False))
    eos = getattr(tok, "eos_token_id", None)
    if isinstance(eos, int):
        ids.append(eos)
    return prompt, ids
