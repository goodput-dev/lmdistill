from __future__ import annotations

from pathlib import Path

import pytest

from lmdistill import config
from lmdistill.errors import ConfigError

from .conftest import write_config

BASE = """
name: support
base_model: Qwen/Qwen3-8B
dataset: {path: data.jsonl}
"""


def test_minimal(tmp_path: Path) -> None:
    cfg = config.load(write_config(tmp_path, BASE))
    assert cfg.recipe == "sft" and cfg.hyperparameters.epochs == 1
    assert cfg.dataset_path() == tmp_path / "data.jsonl"


def test_rejects_literal_secrets(tmp_path: Path) -> None:
    body = BASE + "backend_options:\n  openai:\n    api_key: sk-live-123\n"
    with pytest.raises(
        ConfigError, match=r"backend_options\.openai\.api_key: secrets are not allowed"
    ):
        config.load(write_config(tmp_path, body))


def test_rejects_even_env_reference_for_secret_keys(tmp_path: Path) -> None:
    body = BASE + "distill:\n  teacher: {model: x, token: '${TOKEN}'}\nrecipe: on_policy_distill\n"
    with pytest.raises(ConfigError, match=r"teacher.token"):
        config.load(write_config(tmp_path, body))


def test_env_substitution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROLE", "arn:aws:iam::1:role/x")
    body = BASE + "backend_options:\n  bedrock:\n    role_arn: ${ROLE}\n"
    cfg = config.load(write_config(tmp_path, body))
    assert cfg.options("bedrock")["role_arn"] == "arn:aws:iam::1:role/x"
    body = BASE + "backend_options:\n  bedrock:\n    role_arn: ${MISSING_ROLE}\n"
    with pytest.raises(ConfigError, match="MISSING_ROLE is not set"):
        config.load(write_config(tmp_path, body))


def test_on_policy_needs_teacher(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="distill"):
        config.load(write_config(tmp_path, BASE + "recipe: on_policy_distill\n"))


def test_unknown_keys_are_errors(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"hyperparameters.epoch"):
        config.load(write_config(tmp_path, BASE + "hyperparameters: {epoch: 3}\n"))


EXAMPLES = sorted((Path(__file__).parent.parent / "examples").glob("*.yaml"))


@pytest.mark.parametrize("path", EXAMPLES, ids=[p.name for p in EXAMPLES])
def test_examples_parse(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "BEDROCK_CUSTOMIZATION_ROLE_ARN",
        "BEDROCK_TRAINING_BUCKET",
        "GOOGLE_CLOUD_PROJECT",
    ):
        monkeypatch.setenv(var, "example")
    cfg = config.load(path)
    from lmdistill import backends

    assert cfg.backend is not None
    backends.get(cfg.backend, options=cfg.options(cfg.backend)).check_recipe(cfg)


def test_unknown_pricing_key_is_an_error(tmp_path: Path) -> None:
    body = BASE + "pricing: {train_per_mtk: 1.0}\n"
    with pytest.raises(ConfigError, match=r"train_per_mtk"):
        config.load(write_config(tmp_path, body))


def test_partial_pricing_override_is_kept(tmp_path: Path) -> None:
    body = BASE + "pricing: {sample_per_mtok: 0.9}\n"
    cfg = config.load(write_config(tmp_path, body))
    assert cfg.pricing == {"sample_per_mtok": 0.9}
