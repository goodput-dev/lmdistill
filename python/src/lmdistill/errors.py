"""Exception types. Messages never include secret values."""

from __future__ import annotations


class LmdistillError(Exception):
    """Base class for errors reported to the user without a traceback."""


class ConfigError(LmdistillError):
    """The experiment file or environment is incomplete or invalid."""


class DatasetError(LmdistillError):
    """A dataset could not be read or converted."""


class BackendError(LmdistillError):
    """A provider call failed."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class UnsupportedError(LmdistillError):
    """The backend does not support the requested recipe or operation."""


class MissingExtraError(LmdistillError):
    """An optional SDK is not installed."""

    def __init__(self, package: str, extra: str) -> None:
        super().__init__(
            f"this backend needs the '{package}' package: pip install 'lmdistill[{extra}]'"
        )
