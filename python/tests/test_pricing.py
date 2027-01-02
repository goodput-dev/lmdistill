from __future__ import annotations

import pytest

from lmdistill.pricing import TINKER, TokenPrices, lookup, usd


def test_lookup_exact_and_short_model_names() -> None:
    assert lookup(TINKER, "Qwen/Qwen3-8B", {}) == TINKER["Qwen/Qwen3-8B"]
    assert lookup(TINKER, "Qwen3-8B", {}) == TINKER["Qwen/Qwen3-8B"]


def test_lookup_unknown_model_without_training_override_returns_none() -> None:
    assert lookup(TINKER, "missing/model", {}) is None


def test_lookup_full_and_partial_overrides_merge_with_table() -> None:
    prices = lookup(TINKER, "Qwen/Qwen3-8B", {
        "train_per_mtok": 1.0,
        "sample_per_mtok": 2.0,
        "prefill_per_mtok": 3.0,
    })
    assert prices == TokenPrices(train=1.0, sample=2.0, prefill=3.0)

    partial = lookup(TINKER, "Qwen/Qwen3-8B", {"sample_per_mtok": 1.25})
    assert partial == TokenPrices(train=0.44, sample=1.25, prefill=0.195)


def test_lookup_unknown_model_accepts_training_override() -> None:
    assert lookup({}, "custom/model", {"train_per_mtok": 0.75}) == TokenPrices(train=0.75)


@pytest.mark.parametrize(
    ("tokens", "rate", "expected"), [(1_000_000, 0.44, 0.44), (12_345, 0.60, 0.0074)]
)
def test_usd_rounds_to_four_decimal_places(tokens: float, rate: float, expected: float) -> None:
    assert usd(tokens, rate) == expected
