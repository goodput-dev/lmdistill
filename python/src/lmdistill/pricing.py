"""Price tables for cost estimates, read from the providers' pricing pages.

Prices change; every table carries the date it was read. Override any of
them per experiment with ``pricing: {train_per_mtok: ..., sample_per_mtok: ...,
prefill_per_mtok: ...}`. Estimates are estimates: they use a rough token count.
"""

from __future__ import annotations

from dataclasses import dataclass

PRICES_READ_ON = "2026-12-12"


@dataclass(frozen=True)
class TokenPrices:
    """USD per 1M tokens."""

    train: float
    sample: float = 0.0
    prefill: float = 0.0


# https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/ (64K/32K-context SKUs)
TINKER: dict[str, TokenPrices] = {
    "Qwen/Qwen3-8B": TokenPrices(train=0.44, sample=0.60, prefill=0.195),
    "Qwen/Qwen3.5-4B": TokenPrices(train=0.737, sample=0.50, prefill=0.10),
    "Qwen/Qwen3.5-9B": TokenPrices(train=1.463, sample=0.807, prefill=0.30),
    "Qwen/Qwen3.6-35B-A3B": TokenPrices(train=1.177, sample=1.335, prefill=0.45),
    "Qwen/Qwen4-35B-A3B": TokenPrices(train=0.65, sample=0.96, prefill=0.12),
    "openai/gpt-oss-20b": TokenPrices(train=0.396, sample=0.45, prefill=0.18),
    "openai/gpt-oss-120b": TokenPrices(train=0.737, sample=0.84, prefill=0.33),
}

# https://cloud.google.com/vertex-ai/generative-ai/pricing (per 1K training tokens x 1000)
VERTEX: dict[str, TokenPrices] = {
    "gemini-2.5-pro": TokenPrices(train=25.0),
    "gemini-2.5-flash": TokenPrices(train=5.0),
    "gemini-2.5-flash-lite": TokenPrices(train=1.5),
    "gemini-3.5-flash": TokenPrices(train=10.0),
    "gemini-3.8-flash": TokenPrices(train=10.0),
}


def lookup(
    table: dict[str, TokenPrices], model: str, override: dict[str, float] | object
) -> TokenPrices | None:
    # ExperimentConfig.pricing is a strict Pydantic model. Accept a plain mapping too
    # so callers and the standalone helper remain convenient to use.
    if hasattr(override, "model_dump"):
        override = override.model_dump(exclude_none=True)
    if not isinstance(override, dict):
        raise TypeError("pricing override must be a mapping")

    prices = table.get(model)
    if prices is None:
        short = model.rsplit("/", 1)[-1].lower()
        prices = next(
            (
                candidate
                for key, candidate in table.items()
                if key.rsplit("/", 1)[-1].lower() == short
            ),
            None,
        )

    # An unknown model still needs a training price to produce an estimate.
    if prices is None and "train_per_mtok" not in override:
        return None
    if prices is None:
        prices = TokenPrices(train=override["train_per_mtok"])

    return TokenPrices(
        train=override.get("train_per_mtok", prices.train),
        sample=override.get("sample_per_mtok", prices.sample),
        prefill=override.get("prefill_per_mtok", prices.prefill),
    )


def usd(tokens: float, per_mtok: float) -> float:
    return round(tokens * per_mtok / 1_000_000, 4)
