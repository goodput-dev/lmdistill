"""Secrets come from environment variables only, and are never logged.

Every value read through :func:`require_env` is remembered so the logging
filter installed by :func:`install_redaction` can scrub it from any log line.
"""

from __future__ import annotations

import logging
import os
import re

from lmdistill.errors import ConfigError

_SEEN: set[str] = set()
_SECRET_NAME = re.compile(r"(api[_-]?key|token|secret|password)$", re.IGNORECASE)
_ENV_REF = re.compile(r"^\$\{[A-Za-z_][A-Za-z0-9_]*\}$")


def require_env(name: str, purpose: str) -> str:
    """Return the value of ``name`` or raise a ConfigError that names the variable only."""
    value = os.environ.get(name)
    if not value:
        raise ConfigError(f"{purpose} needs the environment variable {name}; it is not set")
    remember(value)
    return value


def optional_env(name: str) -> str | None:
    value = os.environ.get(name) or None
    if value is not None and _SECRET_NAME.search(name):
        remember(value)
    return value


def remember(value: str) -> None:
    if len(value) >= 6:
        _SEEN.add(value)


def redact(text: str) -> str:
    for value in _SEEN:
        if value in text:
            text = text.replace(value, "***")
    return text


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if _SEEN:
            record.msg = redact(record.getMessage())
            record.args = None
        return True


def install_redaction() -> None:
    root = logging.getLogger()
    if not any(isinstance(f, RedactingFilter) for f in root.filters):
        root.addFilter(RedactingFilter())
    for handler in root.handlers:
        if not any(isinstance(f, RedactingFilter) for f in handler.filters):
            handler.addFilter(RedactingFilter())
    # httpx logs request lines (never headers) at INFO; keep it quiet anyway.
    logging.getLogger("httpx").setLevel(logging.WARNING)


def looks_like_secret_key(key: str) -> bool:
    return bool(_SECRET_NAME.search(key))


def is_env_reference(value: object) -> bool:
    return isinstance(value, str) and bool(_ENV_REF.match(value))
