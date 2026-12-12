from __future__ import annotations

import shutil
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"

CREDENTIAL_VARS = (
    "TINKER_API_KEY",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "TOGETHER_API_KEY",
    "TOGETHER_BASE_URL",
    "FIREWORKS_API_KEY",
    "FIREWORKS_ACCOUNT_ID",
    "AZURE_OPENAI_API_KEY",
    "AZURE_OPENAI_ENDPOINT",
    "AZURE_OPENAI_BASE_URL",
    "NEBIUS_API_KEY",
    "NEBIUS_BASE_URL",
    "LMDISTILL_TINKER_CLIENT",
    "LMDISTILL_FIREWORKS_CLIENT",
    "LMSTORE_INGEST_KEY",
    "LMDISTILL_LMSTORE_OTLP",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_PROFILE",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "GOOGLE_CLOUD_PROJECT",
    "GOOGLE_CLOUD_LOCATION",
)


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Every test gets its own LMDISTILL_HOME and no real credentials."""
    for name in CREDENTIAL_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LMDISTILL_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("LMDISTILL_HTTP_BACKOFF", "0")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-aws-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-aws-credentials"))
    return tmp_path


@pytest.fixture
def canonical(tmp_path: Path) -> Path:
    dst = tmp_path / "canonical.jsonl"
    shutil.copy(FIXTURES / "canonical.jsonl", dst)
    return dst


@pytest.fixture
def captures() -> Path:
    return FIXTURES / "captures.jsonl"


def write_config(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "experiment.yaml"
    p.write_text(body, encoding="utf-8")
    return p
