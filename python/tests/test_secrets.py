"""Unit tests for lmdistill.secrets: env lookup, log redaction, secret-key detection.

All offline: environment access goes through monkeypatch and log records are
constructed directly, so nothing touches the network or a real credential.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator

import pytest

from lmdistill import secrets
from lmdistill.errors import ConfigError


@pytest.fixture(autouse=True)
def clean_seen() -> Iterator[None]:
    """Isolate the module-level registry of remembered secret values."""
    saved = set(secrets._SEEN)
    secrets._SEEN.clear()
    yield
    secrets._SEEN.clear()
    secrets._SEEN.update(saved)


# --- require_env -----------------------------------------------------------


def test_require_env_returns_value_and_remembers_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXAMPLE_API_KEY", "sk-live-123456")
    assert secrets.require_env("EXAMPLE_API_KEY", "the example backend") == "sk-live-123456"
    assert secrets.redact("using sk-live-123456 now") == "using *** now"


def test_require_env_missing_names_variable_and_purpose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("EXAMPLE_API_KEY", raising=False)
    with pytest.raises(ConfigError, match=r"the example backend needs .* EXAMPLE_API_KEY"):
        secrets.require_env("EXAMPLE_API_KEY", "the example backend")


def test_require_env_empty_value_counts_as_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXAMPLE_API_KEY", "")
    with pytest.raises(ConfigError, match="EXAMPLE_API_KEY"):
        secrets.require_env("EXAMPLE_API_KEY", "the example backend")


def test_require_env_remembers_even_non_secret_named_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # require_env is only used for credentials, so whatever it reads is scrubbed.
    monkeypatch.setenv("EXAMPLE_ENDPOINT_CREDENTIAL", "hunter2-hunter2")
    secrets.require_env("EXAMPLE_ENDPOINT_CREDENTIAL", "the example backend")
    assert secrets.redact("hunter2-hunter2") == "***"


# --- optional_env ----------------------------------------------------------


def test_optional_env_missing_or_empty_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EXAMPLE_API_KEY", raising=False)
    assert secrets.optional_env("EXAMPLE_API_KEY") is None
    monkeypatch.setenv("EXAMPLE_API_KEY", "")
    assert secrets.optional_env("EXAMPLE_API_KEY") is None


@pytest.mark.parametrize(
    "name",
    [
        "EXAMPLE_API_KEY",
        "EXAMPLE_APIKEY",
        "EXAMPLE_API-KEY",
        "MY_TOKEN",
        "CLIENT_SECRET",
        "DB_PASSWORD",
    ],
)
def test_optional_env_remembers_secret_named_values(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setenv(name, "s3cr3t-value")
    assert secrets.optional_env(name) == "s3cr3t-value"
    assert secrets.redact("leaked s3cr3t-value!") == "leaked ***!"


@pytest.mark.parametrize("name", ["EXAMPLE_REGION", "EXAMPLE_ENDPOINT", "EXAMPLE_MODEL"])
def test_optional_env_does_not_remember_plain_values(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setenv(name, "eu-west-1")
    assert secrets.optional_env(name) == "eu-west-1"
    assert secrets.redact("region eu-west-1") == "region eu-west-1"


# --- remember / redact -----------------------------------------------------


def test_remember_ignores_short_values() -> None:
    # Values under six characters are too likely to occur innocently in logs.
    secrets.remember("")
    secrets.remember("abcde")
    assert secrets.redact("abcde") == "abcde"
    secrets.remember("abcdef")
    assert secrets.redact("abcdef") == "***"


def test_redact_without_remembered_values_is_identity() -> None:
    assert secrets.redact("") == ""
    assert secrets.redact("nothing to hide here") == "nothing to hide here"


def test_redact_empty_text() -> None:
    secrets.remember("sk-live-123456")
    assert secrets.redact("") == ""


def test_redact_replaces_every_occurrence() -> None:
    secrets.remember("sk-live-123456")
    text = "sk-live-123456 then sk-live-123456 again"
    assert secrets.redact(text) == "*** then *** again"


def test_redact_multiple_distinct_secrets() -> None:
    secrets.remember("first-secret")
    secrets.remember("second-secret")
    assert secrets.redact("first-secret/second-secret") == "***/***"


def test_redact_adjacent_secrets() -> None:
    secrets.remember("aaaaaa")
    secrets.remember("bbbbbb")
    assert secrets.redact("aaaaaabbbbbb") == "******"


def test_redact_partial_occurrence_left_alone() -> None:
    secrets.remember("sk-live-123456")
    assert secrets.redact("sk-live-12345") == "sk-live-12345"
    assert secrets.redact("sk-live-") == "sk-live-"


def test_redact_is_case_sensitive() -> None:
    secrets.remember("Sk-Live-123456")
    assert secrets.redact("sk-live-123456") == "sk-live-123456"
    assert secrets.redact("Sk-Live-123456") == "***"


def test_redact_treats_secret_as_literal_not_pattern() -> None:
    secrets.remember("a+b.*[x]secret")
    assert secrets.redact("value a+b.*[x]secret end") == "value *** end"
    # Text that the secret would match as a regex is not touched.
    assert secrets.redact("aaabxxsecret") == "aaabxxsecret"


def test_redact_unicode_secret_and_text() -> None:
    secrets.remember("pässwörd-🔑-123")
    assert secrets.redact("🔑 pässwörd-🔑-123 🔑") == "🔑 *** 🔑"
    assert secrets.redact("café ☕ naïve") == "café ☕ naïve"


def test_redact_is_idempotent() -> None:
    secrets.remember("sk-live-123456")
    once = secrets.redact("key sk-live-123456!")
    assert secrets.redact(once) == once == "key ***!"


# --- RedactingFilter -------------------------------------------------------


def make_record(msg: str, args: tuple[object, ...] = ()) -> logging.LogRecord:
    return logging.LogRecord("test", logging.INFO, __file__, 1, msg, args, None)


def test_filter_scrubs_message_and_args() -> None:
    secrets.remember("sk-live-123456")
    record = make_record("calling with %s", ("sk-live-123456",))
    assert secrets.RedactingFilter().filter(record) is True
    assert record.getMessage() == "calling with ***"
    assert record.args is None


def test_filter_scrubs_secret_embedded_in_message() -> None:
    secrets.remember("sk-live-123456")
    record = make_record("Authorization: Bearer sk-live-123456")
    assert secrets.RedactingFilter().filter(record) is True
    assert "sk-live-123456" not in record.getMessage()


def test_filter_without_remembered_values_leaves_record_untouched() -> None:
    record = make_record("hello %s", ("world",))
    assert secrets.RedactingFilter().filter(record) is True
    assert record.msg == "hello %s"
    assert record.args == ("world",)
    assert record.getMessage() == "hello world"


def test_filter_keeps_clean_message_intact() -> None:
    secrets.remember("sk-live-123456")
    record = make_record("job %s finished", ("ld-openai-1",))
    assert secrets.RedactingFilter().filter(record) is True
    assert record.getMessage() == "job ld-openai-1 finished"


# --- install_redaction -----------------------------------------------------


def test_install_redaction_is_idempotent_and_quiets_httpx() -> None:
    root = logging.getLogger()
    httpx_logger = logging.getLogger("httpx")
    handler = logging.NullHandler()
    saved_root_filters = list(root.filters)
    saved_handlers = list(root.handlers)
    saved_handler_filters = {id(h): list(h.filters) for h in saved_handlers}
    saved_httpx_level = httpx_logger.level
    root.addHandler(handler)
    try:
        secrets.install_redaction()
        secrets.install_redaction()
        assert sum(isinstance(f, secrets.RedactingFilter) for f in root.filters) == 1
        assert sum(isinstance(f, secrets.RedactingFilter) for f in handler.filters) == 1
        for existing in saved_handlers:
            added = [f for f in existing.filters if f not in saved_handler_filters[id(existing)]]
            assert sum(isinstance(f, secrets.RedactingFilter) for f in added) <= 1
        assert httpx_logger.level == logging.WARNING
    finally:
        root.removeHandler(handler)
        root.filters[:] = saved_root_filters
        for existing in saved_handlers:
            existing.filters[:] = saved_handler_filters[id(existing)]
        httpx_logger.setLevel(saved_httpx_level)


def test_install_redaction_scrubs_percent_arg_in_captured_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secrets.remember("sk-live-123456")
    root = logging.getLogger()
    httpx_logger = logging.getLogger("httpx")
    saved_root_filters = list(root.filters)
    saved_handlers = list(root.handlers)
    saved_handler_filters = {id(h): list(h.filters) for h in saved_handlers}
    saved_caplog_filters = list(caplog.handler.filters)
    saved_httpx_level = httpx_logger.level
    try:
        with caplog.at_level(logging.INFO):
            secrets.install_redaction()
            logging.getLogger("lmdistill.test").info("calling with %s", "sk-live-123456")
        assert "calling with ***" in caplog.text
        assert "sk-live-123456" not in caplog.text
    finally:
        root.filters[:] = saved_root_filters
        for existing in saved_handlers:
            existing.filters[:] = saved_handler_filters[id(existing)]
        caplog.handler.filters[:] = saved_caplog_filters
        httpx_logger.setLevel(saved_httpx_level)


# --- looks_like_secret_key -------------------------------------------------


@pytest.mark.parametrize(
    "key",
    [
        "api_key",
        "API_KEY",
        "api-key",
        "apikey",
        "openai_api_key",
        "x-api-key",
        "token",
        "access_token",
        "secret",
        "client_secret",
        "password",
        "db_password",
        "Password",
    ],
)
def test_looks_like_secret_key_true(key: str) -> None:
    assert secrets.looks_like_secret_key(key) is True


@pytest.mark.parametrize(
    "key",
    [
        "",
        "key",
        "monkey",
        "api_key_env",  # names the variable holding the secret, not the secret
        "token_file",
        "password_hash",
        "secretive",
        "author",
        "model",
        "endpoint",
    ],
)
def test_looks_like_secret_key_false(key: str) -> None:
    assert secrets.looks_like_secret_key(key) is False


# --- is_env_reference ------------------------------------------------------


@pytest.mark.parametrize("value", ["${OPENAI_API_KEY}", "${_private1}", "${A}", "${a_b_C_9}"])
def test_is_env_reference_true(value: str) -> None:
    assert secrets.is_env_reference(value) is True


@pytest.mark.parametrize(
    "value",
    [
        "",
        "$OPENAI_API_KEY",
        "${}",
        "${1ABC}",
        "${OPENAI-API-KEY}",
        "${OPENAI_API_KEY} ",
        " ${OPENAI_API_KEY}",
        "prefix-${OPENAI_API_KEY}",
        "${OPENAI_API_KEY}-suffix",
        "sk-live-123456",
        None,
        123,
        12.5,
        True,
        b"${OPENAI_API_KEY}",
        ["${OPENAI_API_KEY}"],
        {"key": "${OPENAI_API_KEY}"},
    ],
)
def test_is_env_reference_false(value: object) -> None:
    assert secrets.is_env_reference(value) is False
