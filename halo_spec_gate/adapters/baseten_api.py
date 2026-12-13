"""Baseten Sandboxes REST client: mint a token, create and delete a sandbox, run one command in it."""

from __future__ import annotations

import atexit
import contextlib
import logging
import math
import os
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger(__name__)

BASETEN_API_URL = "https://api.baseten.co/v1"
# An organization runs at most this many sandboxes at once.
BASETEN_SANDBOX_LIMIT = 10
# A token expires 2 hours after issue and cannot be renewed.
TOKEN_REFRESH_S = 90 * 60
RETRIED_STATUSES = frozenset({429, 500, 502, 503, 504})
EXIT_DELETE_TIMEOUT_S = 5.0


class SandboxInfraError(RuntimeError):
    """Baseten could not supply, reach or run in a sandbox."""


class SandboxGone(SandboxInfraError):
    """The sandbox no longer exists: its idle expiration or a delete removed it."""


@dataclass(frozen=True)
class Sandbox:
    name: str
    url: str


@dataclass(frozen=True)
class Process:
    status: str
    exit_code: int | None
    stdout: str
    stderr: str


def is_registry_reference(image: str) -> bool:
    """``docker.io/library/python:3.12`` names a registry host; ``baseten/base-image:latest`` and
    ``sandbox/my-image:tag`` name images Baseten already holds."""
    host, slash, _ = image.partition("/")
    return bool(slash) and ("." in host or ":" in host or host == "localhost")


def _json_object(response: httpx.Response, *fields: str) -> dict[str, Any]:
    try:
        body = response.json()
    except ValueError as error:
        raise SandboxInfraError("baseten sandbox answered with a body that is not JSON") from error
    if not isinstance(body, dict) or any(not isinstance(body.get(field), str) for field in fields):
        raise SandboxInfraError(
            f"baseten sandbox answered without a JSON object holding {', '.join(fields) or 'a body'}"
        )
    return body


class BasetenApi:
    """Every failure raises :class:`SandboxInfraError`. Connection errors, 429 and 5xx are retried with exponential
    backoff, except that ``POST /process`` is sent again only when the connection was never made, so a program never
    runs twice. Sandboxes this client created and has not deleted are deleted at interpreter exit."""

    def __init__(
        self,
        *,
        api_key_env: str = "BASETEN_API_KEY",
        api_url: str = BASETEN_API_URL,
        request_timeout: float = 60.0,
        max_retries: int = 4,
        backoff_factor: float = 1.0,
        http: httpx.Client | None = None,
    ):
        if not os.environ.get(api_key_env):
            raise ValueError(f"the baseten sandbox backend needs the {api_key_env} environment variable")
        if not math.isfinite(request_timeout) or request_timeout <= 0 or max_retries < 0 or backoff_factor < 0:
            raise ValueError("Baseten needs a positive request_timeout and nonnegative max_retries and backoff_factor")
        self.api_key_env = api_key_env
        self.api_url = api_url.rstrip("/")
        self.request_timeout = request_timeout
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.http = http or httpx.Client()
        self._token: str | None = None
        self._token_refresh_at = 0.0
        self._lock = threading.Lock()
        self._live: set[str] = set()
        atexit.register(self.close)

    def create_sandbox(self, *, image: str, cpu: int, idle_ttl: str, timeout: float) -> Sandbox:
        # The name makes a retried create return the sandbox the first attempt made, and lets a failed create be
        # undone without the service's answer.
        name = f"halo-{uuid.uuid4().hex[:16]}"
        body = {
            "name": name,
            "create_if_not_exists": True,
            "image": image,
            "cpu": cpu,
            "labels": {"app": "halo"},
            "lifecycle": {"expiration_policies": [{"type": "TTL_IDLE", "value": idle_ttl, "action": "DELETE"}]},
        }
        with self._lock:
            self._live.add(name)
        try:
            record = _json_object(
                self._send("POST", f"{self.api_url}/sandboxes/instances", json=body, timeout=timeout), "name", "url"
            )
            if record.get("status") != "DEPLOYED":
                raise SandboxInfraError(f"baseten sandbox {name!r} is {record.get('status')}, not DEPLOYED")
        except SandboxInfraError:
            # The service may hold the sandbox although the create failed here, and it would keep one of the
            # organization's slots until its idle expiration.
            with contextlib.suppress(SandboxInfraError):
                self.delete_sandbox(name)
            raise
        return Sandbox(name=record["name"], url=record["url"].rstrip("/"))

    def delete_sandbox(self, name: str, *, at_exit: bool = False) -> None:
        with contextlib.suppress(SandboxGone):
            self._send(
                "DELETE",
                f"{self.api_url}/sandboxes/instances/{name}",
                timeout=EXIT_DELETE_TIMEOUT_S if at_exit else self.request_timeout,
                retries=0 if at_exit else None,
            )
        with self._lock:
            self._live.discard(name)

    def run(self, sandbox: Sandbox, command: str, *, deadline: float, timeout: float) -> Process:
        body = {"command": command, "workingDir": "/", "timeout": math.ceil(deadline), "waitForCompletion": True}
        record = _json_object(self._send("POST", f"{sandbox.url}/process", json=body, timeout=timeout, once=True))
        return Process(
            status=record.get("status") or "unknown",
            exit_code=record.get("exitCode"),
            stdout=record.get("stdout") or "",
            stderr=record.get("stderr") or "",
        )

    def close(self) -> None:
        """Delete every sandbox still held. Idempotent; never raises."""
        with self._lock:
            names = list(self._live)
        for name in names:
            with contextlib.suppress(Exception):
                self.delete_sandbox(name, at_exit=True)

    def _send(
        self,
        method: str,
        url: str,
        *,
        timeout: float,
        json: dict[str, Any] | None = None,
        once: bool = False,
        retries: int | None = None,
    ) -> httpx.Response:
        attempts = 1 + (self.max_retries if retries is None else retries)
        for attempt in range(attempts):
            last = attempt == attempts - 1
            try:
                response = self.http.request(
                    method,
                    url,
                    headers={"Authorization": f"Bearer {self._access_token()}"},
                    json=json,
                    timeout=timeout,
                )
            except httpx.ConnectError as error:  # never connected, so nothing ran: always safe to send again
                if last:
                    raise SandboxInfraError(f"baseten sandbox error: {type(error).__name__}") from error
            except httpx.TimeoutException as error:
                raise SandboxInfraError("baseten sandbox request timed out") from error
            except httpx.HTTPError as error:
                if once or last:
                    raise SandboxInfraError(f"baseten sandbox error: {type(error).__name__}") from error
            else:
                if response.status_code == 404:
                    raise SandboxGone(f"baseten sandbox: HTTP 404 from {method} {url}")
                if response.status_code < 400:
                    return response
                if once or last or response.status_code not in RETRIED_STATUSES:
                    raise SandboxInfraError(f"baseten sandbox: HTTP {response.status_code}: {response.text[:200]}")
            time.sleep(self.backoff_factor * 2**attempt)
        raise AssertionError("unreachable")

    def _access_token(self) -> str:
        with self._lock:
            if self._token is None or time.monotonic() >= self._token_refresh_at:
                # The key is read for each token and never stored or logged.
                response = self.http.post(
                    f"{self.api_url}/token",
                    headers={"Authorization": f"Bearer {os.environ.get(self.api_key_env, '')}"},
                    json={"scopes": ["sandboxes"]},
                    timeout=self.request_timeout,
                )
                if response.status_code >= 400:
                    raise SandboxInfraError(f"baseten token request failed: HTTP {response.status_code}")
                self._token = _json_object(response, "token")["token"]
                self._token_refresh_at = time.monotonic() + TOKEN_REFRESH_S
            return self._token
