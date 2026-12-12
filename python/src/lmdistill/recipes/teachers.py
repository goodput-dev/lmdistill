"""Teachers for on-policy distillation: anything that scores a token sequence.

``logprobs_many`` returns, for each sequence, one logprob per token (``None``
for the first token, which has no context).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from lmdistill.errors import BackendError
from lmdistill.http import Http


class Teacher(Protocol):
    description: str

    def logprobs_many(self, sequences: Sequence[Sequence[int]]) -> list[list[float | None]]: ...


def resolve(value: Any) -> Any:
    """Resolve an SDK future (``.result()``) or return a plain value."""
    result = getattr(value, "result", None)
    return result() if callable(result) else value


class SamplingClientTeacher:
    """A teacher served by a Tinker-protocol sampling client (``compute_logprobs``)."""

    def __init__(self, sampling_client: Any, types_ns: Any, description: str) -> None:
        self.client = sampling_client
        self.types = types_ns
        self.description = description

    def logprobs_many(self, sequences: Sequence[Sequence[int]]) -> list[list[float | None]]:
        # Submit every request first, then wait: the futures run concurrently server-side.
        futures = [
            self.client.compute_logprobs(self.types.ModelInput.from_ints(tokens=list(seq)))
            for seq in sequences
        ]
        return [list(resolve(f)) for f in futures]


class OpenAICompatibleTeacher:
    """A teacher behind an OpenAI-compatible ``/v1/completions`` that echoes prompt logprobs.

    Sends the token ids as the prompt with ``echo: true, logprobs: 0, max_tokens: 1``
    (the vLLM / SGLang convention) and reads ``choices[0].logprobs.token_logprobs``.
    The served model must use the student's tokenizer. OpenAI's own API does not
    support this; :meth:`probe` checks the endpoint before training starts.
    """

    def __init__(self, base_url: str, model: str, api_key: str | None) -> None:
        headers = {"authorization": f"Bearer {api_key}"} if api_key else {}
        self.http = Http(base_url, headers, provider="teacher")
        self.model = model
        self.description = f"{model} at {base_url}"

    def _one(self, seq: Sequence[int]) -> list[float | None]:
        body = {
            "model": self.model,
            "prompt": list(seq),
            "max_tokens": 1,
            "echo": True,
            "logprobs": 0,
            "temperature": 0,
        }
        data = self.http.json("POST", "completions", json=body)
        try:
            lps = data["choices"][0]["logprobs"]["token_logprobs"]
        except (KeyError, IndexError, TypeError) as exc:
            raise BackendError(
                "teacher endpoint did not return echoed prompt logprobs "
                "(choices[0].logprobs.token_logprobs); use a vLLM/SGLang-style server"
            ) from exc
        if len(lps) < len(seq):
            raise BackendError(
                f"teacher returned {len(lps)} prompt logprobs for {len(seq)} tokens; "
                "it must serve a model with the student's tokenizer"
            )
        return [None if v is None else float(v) for v in lps[: len(seq)]]

    def probe(self, sample_tokens: Sequence[int]) -> None:
        self._one(sample_tokens[: max(2, min(len(sample_tokens), 8))])

    def logprobs_many(self, sequences: Sequence[Sequence[int]]) -> list[list[float | None]]:
        return [self._one(seq) for seq in sequences]
