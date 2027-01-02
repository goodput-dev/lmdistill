from __future__ import annotations

from lmdistill.pricing import TINKER, TokenPrices, lookup, usd


def test_exact_match() -> None:
    assert lookup(TINKER, "Qwen/Qwen3-8B", {}) == TINKER["Qwen/Qwen3-8B"]


def test_short_name_match() -> None:
    assert lookup(TINKER, "Qwen3-8B", {}) == TINKER["Qwen/Qwen3-8B"]


def test_unknown_model_returns_none() -> None:
    assert lookup(TINKER, "no-such-model", {}) is None


def test_full_override() -> None:
    override = {"train_per_mtok": 1.0, "sample_per_mtok": 2.0, "prefill_per_mtok": 0.5}
    assert lookup(TINKER, "Qwen/Qwen3-8B", override) == TokenPrices(
        train=1.0, sample=2.0, prefill=0.5
    )


def test_partial_override_merges_with_table() -> None:
    prices = lookup(TINKER, "Qwen/Qwen3-8B", {"sample_per_mtok": 9.0})
    assert prices is not None
    assert prices.sample == 9.0
    assert prices.train == TINKER["Qwen/Qwen3-8B"].train
    assert prices.prefill == TINKER["Qwen/Qwen3-8B"].prefill


def test_override_for_unknown_model_needs_train() -> None:
    assert lookup(TINKER, "no-such-model", {"sample_per_mtok": 1.0}) is None
    assert lookup(TINKER, "no-such-model", {"train_per_mtok": 3.0}) == TokenPrices(train=3.0)


def test_usd_rounding() -> None:
    assert usd(1_000_000, 0.44) == 0.44
    assert usd(123_456, 0.60) == 0.0741
    assert usd(0, 5.0) == 0.0
