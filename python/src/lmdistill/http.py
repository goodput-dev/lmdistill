"""A small JSON-over-HTTP helper. It never logs or echoes request headers."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import httpx

from lmdistill.errors import BackendError
from lmdistill.secrets import redact

RETRY_STATUS = {408, 429, 500, 502, 503, 504}


class Http:
    def __init__(
        self,
        base_url: str,
        headers: dict[str, str],
        *,
        provider: str,
        timeout: float = 60.0,
        retries: int = 2,
        params: dict[str, str] | None = None,
    ) -> None:
        self.provider = provider
        self.retries = retries
        self.backoff = float(os.environ.get("LMDISTILL_HTTP_BACKOFF", "1.0"))
        self.client = httpx.Client(
            base_url=base_url.rstrip("/") + "/",
            headers={"user-agent": "lmdistill-train", **headers},
            timeout=timeout,
            params=params,
        )

    def close(self) -> None:
        self.client.close()

    def request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        attempt = 0
        while True:
            try:
                resp = self.client.request(method, path.lstrip("/"), **kwargs)
            except httpx.HTTPError as exc:
                if attempt < self.retries:
                    attempt += 1
                    time.sleep(self.backoff * attempt)
                    continue
                raise BackendError(
                    f"{self.provider}: {method} {path} failed: {redact(str(exc))}"
                ) from exc
            if (
                resp.status_code in RETRY_STATUS
                and attempt < self.retries
                and "files" not in kwargs
            ):
                attempt += 1
                time.sleep(self.backoff * attempt)
                continue
            if resp.status_code >= 400:
                raise BackendError(
                    f"{self.provider}: {method} {path} returned {resp.status_code}: {_error_text(resp)}",
                    status=resp.status_code,
                )
            return resp

    def json(self, method: str, path: str, **kwargs: Any) -> Any:
        resp = self.request(method, path, **kwargs)
        if not resp.content:
            return {}
        try:
            return resp.json()
        except ValueError as exc:
            raise BackendError(f"{self.provider}: {method} {path} returned non-JSON") from exc

    def upload(
        self, path: str, file: Path, fields: dict[str, str], file_field: str = "file"
    ) -> Any:
        with file.open("rb") as handle:
            files = {file_field: (file.name, handle, "application/jsonl")}
            return self.json("POST", path, data=fields, files=files)


def _error_text(resp: httpx.Response) -> str:
    try:
        body = resp.json()
    except ValueError:
        return redact(resp.text[:300])
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict):
            msg = err.get("message") or err.get("detail") or err
            return redact(str(msg))[:500]
        return redact(str(err))[:500]
    return redact(str(body))[:500]
