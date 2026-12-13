"""The self-contained Baseten client: retries, the no-double-run rule and cleanup, against a fake service."""

import httpx
import pytest

from halo_spec_gate.adapters.baseten_api import (
    BasetenApi,
    Sandbox,
    SandboxGone,
    SandboxInfraError,
    is_registry_reference,
)

SANDBOX_URL = "https://sb.example/sandboxes/halo-x"


class Service:
    """Scripts the status of the next call to each path; unscripted calls succeed."""

    def __init__(self, **script):
        self.script = {key: list(value) for key, value in script.items()}
        self.calls = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        route = f"{request.method} {request.url.path}"
        self.calls.append(route)
        queued = self.script.get(route)
        if queued:
            outcome = queued.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return httpx.Response(outcome, json={"error": "scripted"})
        if route == "POST /v1/token":
            return httpx.Response(200, json={"token": "t"})
        if route == "POST /v1/sandboxes/instances":
            body = request.read().decode()
            name = body.split('"name":"')[1].split('"')[0] if '"name":"' in body else "halo-x"
            return httpx.Response(201, json={"name": name, "url": SANDBOX_URL, "status": "DEPLOYED"})
        if route == "POST /sandboxes/halo-x/process":
            return httpx.Response(200, json={"status": "completed", "exitCode": 0, "stdout": "ok"})
        return httpx.Response(200, json={})


def _api(monkeypatch, service, **options):
    monkeypatch.setenv("BASETEN_API_KEY", "key")
    return BasetenApi(http=httpx.Client(transport=httpx.MockTransport(service)), backoff_factor=0.0, **options)


def test_create_retries_a_throttle_and_the_sandbox_is_deleted_at_close(monkeypatch):
    service = Service(**{"POST /v1/sandboxes/instances": [429, 503]})
    api = _api(monkeypatch, service)
    sandbox = api.create_sandbox(image="baseten/base-image:latest", cpu=1, idle_ttl="1m", timeout=5)
    assert service.calls.count("POST /v1/sandboxes/instances") == 3 and sandbox.url == SANDBOX_URL
    api.close()
    assert service.calls[-1] == f"DELETE /v1/sandboxes/instances/{sandbox.name}"
    api.close()
    assert service.calls.count(f"DELETE /v1/sandboxes/instances/{sandbox.name}") == 1


def test_a_failed_create_deletes_the_sandbox_the_service_may_hold(monkeypatch):
    service = Service(**{"POST /v1/sandboxes/instances": [500] * 5})
    api = _api(monkeypatch, service, max_retries=4)
    with pytest.raises(SandboxInfraError, match="HTTP 500"):
        api.create_sandbox(image="baseten/base-image:latest", cpu=1, idle_ttl="1m", timeout=5)
    assert service.calls[-1].startswith("DELETE /v1/sandboxes/instances/halo-")


def test_a_program_is_never_sent_twice_after_a_server_error(monkeypatch):
    service = Service(**{"POST /sandboxes/halo-x/process": [500]})
    api = _api(monkeypatch, service)
    with pytest.raises(SandboxInfraError, match="HTTP 500"):
        api.run(Sandbox("halo-x", SANDBOX_URL), "echo hi", deadline=5, timeout=10)
    assert service.calls.count("POST /sandboxes/halo-x/process") == 1


def test_a_program_is_resent_only_when_the_connection_was_never_made(monkeypatch):
    service = Service(**{"POST /sandboxes/halo-x/process": [httpx.ConnectError("refused")]})
    process = _api(monkeypatch, service).run(Sandbox("halo-x", SANDBOX_URL), "echo hi", deadline=5, timeout=10)
    assert (process.exit_code, process.stdout) == (0, "ok")

    timed_out = Service(**{"POST /sandboxes/halo-x/process": [httpx.ReadTimeout("slow")]})
    with pytest.raises(SandboxInfraError, match="timed out"):
        _api(monkeypatch, timed_out).run(Sandbox("halo-x", SANDBOX_URL), "sleep", deadline=5, timeout=10)
    assert timed_out.calls.count("POST /sandboxes/halo-x/process") == 1


def test_deleting_a_sandbox_that_is_already_gone_is_not_an_error(monkeypatch):
    service = Service(**{"DELETE /v1/sandboxes/instances/halo-x": [404]})
    _api(monkeypatch, service).delete_sandbox("halo-x")


def test_a_missing_key_and_a_registry_image_are_refused(monkeypatch):
    monkeypatch.delenv("BASETEN_API_KEY", raising=False)
    with pytest.raises(ValueError, match="BASETEN_API_KEY"):
        BasetenApi()
    assert is_registry_reference("docker.io/library/python:3.12")
    assert not is_registry_reference("baseten/base-image:latest") and not is_registry_reference("sandbox/x:1")
    assert issubclass(SandboxGone, SandboxInfraError)
