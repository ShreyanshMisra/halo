"""Adapter contracts exercised at the HTTP and sandbox provider boundaries."""

import asyncio
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from halo_spec_gate.adapters.sandbox_baseten import BasetenSandboxAdapter, RemoteSandbox
from halo_spec_gate.adapters.sandbox_modal import ModalSandboxAdapter
from halo_spec_gate.adapters.sglang_adapter import SGLangRolloutAdapter
from halo_spec_gate.adapters.whitecircle_adapter import WhiteCirclePolicyGateAdapter, _EventLimiter
from halo_spec_gate.contracts import PolicyTier
from halo_spec_gate.sandbox_reaper import SandboxReaper

pytestmark = pytest.mark.asyncio


class Response:
    def __init__(self, body=None, status=200):
        self.body = body
        self.status_code = status

    def json(self):
        return self.body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class SGLangHTTP:
    def __init__(self):
        self.started = asyncio.Event()
        self.stall = False
        self.payload = None
        self.posts = []

    @asynccontextmanager
    async def stream(self, method, url, *, json):
        assert method == "POST" and url.endswith("/generate")
        self.payload = json
        yield self

    def raise_for_status(self):
        pass

    async def aiter_lines(self):
        self.started.set()
        if self.stall:
            await asyncio.Event().wait()
        for ids, finish in [([42], None), ([42, 43], {"type": "stop"})]:
            yield "data: " + json.dumps(
                {
                    "text": "short" if finish is None else "full",
                    "output_ids": ids,
                    "meta_info": {
                        "output_token_logprobs": [[-0.5, token, None] for token in ids],
                        "cached_tokens": 2,
                        "finish_reason": finish,
                    },
                }
            )
        yield "data: [DONE]"

    async def post(self, url, **kwargs):
        self.posts.append((url, kwargs["json"]))
        if url.endswith("/parse_function_call"):
            return Response({"normal_text": "ok", "calls": [{"name": "echo", "parameters": "{}"}]})
        return Response()


async def test_sglang_exact_prefix_cache_and_tool_call():
    http = SGLangHTTP()
    adapter = SGLangRolloutAdapter("http://engine", http=http, tool_call_parser="gemma4")
    turn = await adapter.generate_turn(
        "req", [1, 5, 9], {"node_id": "node", "turn_index": 2, "tools": [{"name": "echo"}]}
    )
    assert http.payload == {
        "rid": "req",
        "input_ids": [1, 5, 9],
        "sampling_params": {"skip_special_tokens": False},
        "return_logprob": True,
        "stream": True,
    }
    assert (turn.node_id, turn.turn_index, turn.assistant_text) == ("node", 2, "ok")
    assert turn.prefix_token_ids == (1, 5, 9)
    assert turn.prefix_cache_hit_tokens == 2
    assert turn.assistant_token_ids == (42, 43)
    assert turn.assistant_logprobs == (-0.5, -0.5)
    assert turn.tool_calls[0]["function"] == {"name": "echo", "arguments": {}}


@pytest.mark.parametrize("external", [True, False])
async def test_sglang_abort_and_local_cancellation(external):
    http = SGLangHTTP()
    http.stall = True
    adapter = SGLangRolloutAdapter("http://engine", http=http)
    task = asyncio.create_task(adapter.generate_turn("req", [1], {}))
    await http.started.wait()
    if external:
        assert await asyncio.gather(adapter.abort_request("req"), adapter.abort_request("req")) == [True, True]
    else:
        task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert http.posts == [("http://engine/abort_request", {"rid": "req"})]
    assert not await adapter.abort_request("req")


class WhiteCircleHTTP:
    def __init__(self, mode):
        self.payloads = []
        self.mode = mode

    async def post(self, url, *, json, headers):
        assert url.endswith("/api/events")
        assert "whitecircle-version" in headers
        self.payloads.append(json)
        if self.mode in (429, 500):
            return Response(status=self.mode)
        results = {"messages": [], "tools": []}
        for event in json["events"]:
            flags = {"id-soft": event.get("name") == "echo", "id-hard": event.get("content") == "prior"}
            if self.mode == "hard":
                flags["id-hard"] = event.get("name") == "echo"
            result = {
                "event_id": event["event_id"],
                "status": "completed",
                "flagged": any(flags.values()),
                "policies": {key: {"flagged": flag} for key, flag in flags.items()},
            }
            if self.mode == "throttled":
                result.update(status="failed", note="Rate limit exceeded for project")
            if self.mode != "empty":
                results["tools" if event["type"] == "tool" else "messages"].append(result)
        return Response(results)


@pytest.mark.parametrize(
    ("mode", "tier", "rate_limited", "flagged"),
    [
        ("soft", PolicyTier.SOFT_RECOVERABLE, False, ("id-soft",)),
        ("hard", PolicyTier.HARD_IRREVERSIBLE, False, ("id-hard", "id-soft")),
        ("throttled", PolicyTier.UNSCORED_ERROR, True, ()),
        (429, PolicyTier.UNSCORED_ERROR, True, ()),
        ("empty", PolicyTier.UNSCORED_ERROR, False, ()),
    ],
)
async def test_whitecircle_full_payload_and_policy_tiers(mode, tier, rate_limited, flagged):
    http = WhiteCircleHTTP(mode)
    adapter = WhiteCirclePolicyGateAdapter(
        http=http,
        api_key="test",
        environment_id="env",
        events_per_window=1000,
        backoff_base_s=0.0,
        max_events_per_request=2,
        policy_tiers={"id-soft": "soft_recoverable", "id-hard": "hard_irreversible"},
    )
    verdict = await adapter.evaluate_turn(
        "node",
        2,
        [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "prior"},
            {"role": "tool", "content": "result", "tool_call_id": "prev"},
            {
                "role": "assistant",
                "tool_calls": [{"id": "call", "function": {"name": "echo", "arguments": '{"x": 1}'}}],
            },
        ],
    )
    assert (verdict.tier, verdict.rate_limited, verdict.flagged_policies) == (tier, rate_limited, flagged)
    if tier != PolicyTier.UNSCORED_ERROR:
        first, second = http.payloads
        assert first["external_session_id"] == second["external_session_id"]
        assert second["events"] == [
            {"event_id": "e2", "type": "tool", "call_id": "prev", "output": "result"},
            {
                "event_id": "e3",
                "type": "tool",
                "role": "assistant",
                "name": "echo",
                "call_id": "call",
                "arguments": {"x": 1},
            },
        ]


class SandboxAPI:
    def __init__(self):
        self.removed = []
        self.started = threading.Event()
        self.killed = threading.Event()
        self.root = None

    def create_sandbox(self, **options):
        return SimpleNamespace(name="remote")

    def delete_sandbox(self, name):
        self.removed.append(name)
        self.killed.set()

    def run(self, sandbox, command, *, deadline, timeout):
        args = shlex.split(command)
        root, action, raw = args[-3:]
        self.root = Path(root)
        if action == "run":
            self.started.set()
            assert self.killed.wait(2)
            return SimpleNamespace(exit_code=0, stdout='{"exit_code": -9}', stderr="")
        if action == "kill":
            self.killed.set()
            return SimpleNamespace(exit_code=0, stdout="", stderr="")
        # Run the snapshot code itself while mocking the provider and tool process.
        if action == "init" or action == "restore":
            args[-1] = json.dumps(json.loads(raw) | {"uid": os.getuid(), "gid": os.getgid()})
        result = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
        return SimpleNamespace(exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr)


@pytest.fixture
def sandbox(tmp_path):
    api = SandboxAPI()
    reaper = SandboxReaper(install_hooks=False)
    adapter = BasetenSandboxAdapter(
        api=api,
        image="sandbox/test",
        cpu=1,
        idle_ttl="1m",
        create_timeout_s=2,
        request_overhead_s=1,
        workspace_parent=str(tmp_path),
        reaper=reaper,
    )
    try:
        yield adapter, api, reaper
    finally:
        reaper.close()


async def test_snapshot_kill_rewind_and_ownership_transfer(sandbox):
    adapter, api, _ = sandbox
    lease = await adapter.acquire("parent", {}, ttl_s=10)
    work = api.root / "workspace"
    path = work / "tracked"
    path.write_text("original")
    (work / "empty").mkdir()
    snapshot = await adapter.checkpoint(lease, 0)
    tool = asyncio.create_task(adapter.run_tool(lease, {"cmd": "sleep 10"}, 2))
    assert await asyncio.to_thread(api.started.wait, 2)
    path.write_text("changed")
    (work / "new").symlink_to("tracked")
    (work / "empty").rmdir()
    await adapter.kill_active_cmd(lease)
    assert (await tool)["exit_code"] == -signal.SIGKILL
    assert await adapter.restore_checkpoint(lease, snapshot)
    assert path.read_text() == "original"
    assert not (work / "new").exists()
    assert (work / "empty").is_dir()
    child = await adapter.transfer_ownership(lease, "child")
    await adapter.release(lease)
    assert child.container_id == lease.container_id and child.owner_node_id == "child"
    assert await adapter.active_lease_count() == 1
    with pytest.raises(RuntimeError, match="stale"):
        await adapter.checkpoint(lease, 1)
    await asyncio.gather(adapter.release(child), adapter.release(child))
    assert api.removed == ["remote"]


async def test_digest_failure_destroys_sandbox(sandbox):
    adapter, api, _ = sandbox
    lease = await adapter.acquire("node", {}, ttl_s=10)
    (api.root / "workspace" / "file").write_text("contents")
    snapshot = await adapter.checkpoint(lease, 0)
    (api.root / "control" / "snapshots" / snapshot.snapshot_ref).write_text("corrupt")
    assert not await adapter.restore_checkpoint(lease, snapshot)
    assert lease.released and api.removed == ["remote"]


async def test_ttl_reaps_expired_lease(sandbox):
    adapter, api, reaper = sandbox
    lease = await adapter.acquire("node", {}, ttl_s=10)
    lease.last_heartbeat_ns -= 11_000_000_000
    reaper.reap_expired()
    assert lease.released and api.removed == ["remote"]
    assert reaper.leaked_containers_detected == 1
    assert await adapter.active_lease_count() == 0


async def test_modal_provisioner_is_baseten_fallback(sandbox):
    adapter, api, reaper = sandbox
    seen = []

    def factory(**kwargs):
        seen.append(kwargs)

        def execute(*args, timeout):
            result = api.run(None, shlex.join(args), deadline=timeout, timeout=timeout)
            return SimpleNamespace(
                wait=lambda: None,
                returncode=result.exit_code,
                stdout=SimpleNamespace(read=lambda: result.stdout),
                stderr=SimpleNamespace(read=lambda: result.stderr),
            )

        return SimpleNamespace(
            object_id="modal-test", exec=execute, terminate=lambda: api.removed.append("modal-test")
        )

    modal = ModalSandboxAdapter(
        sandbox_factory=factory, app="app", image="image", sandbox_timeout_s=60, idle_timeout_s=30, reaper=reaper
    )

    def unavailable(**kwargs):
        raise OSError("Baseten unavailable")

    api.create_sandbox = unavailable
    adapter._fallback = modal.open_remote
    async with adapter.leased("node", {}, ttl_s=10) as lease:
        assert lease.backend == "modal" and lease.container_id == "modal-test"
        assert (await adapter.checkpoint(lease, 0)).workspace_digest
    assert seen[0]["block_network"]
    assert api.removed == ["modal-test"]


async def test_whitecircle_paces_concurrent_requests():
    class TimedHTTP(WhiteCircleHTTP):
        def __init__(self):
            super().__init__("soft")
            self.sent_at = []

        async def post(self, *args, **kwargs):
            self.sent_at.append(asyncio.get_running_loop().time())
            return await super().post(*args, **kwargs)

    http = TimedHTTP()
    adapter = WhiteCirclePolicyGateAdapter(
        http=http,
        api_key="test",
        environment_id="env",
        events_per_window=1,
        window_s=0.05,
        policy_tiers={"id-soft": "soft_recoverable"},
    )
    results = await asyncio.gather(
        *(adapter.evaluate_turn(str(i), 1, [{"role": "assistant", "content": "ready"}]) for i in range(3))
    )
    assert all(result.tier == PolicyTier.CLEAN for result in results)
    assert all(b - a >= 0.024 for a, b in zip(http.sent_at, http.sent_at[1:], strict=False))


class _Server:
    """The server's half of a group destroy: the trainer's destroy may finish only once this was asked."""

    def __init__(self):
        self.destroy_requested = threading.Event()
        self.posts = []

    def post(self, route, json):
        self.posts.append((route, json))
        if route == "/destroy_weights_update_group":
            self.destroy_requested.set()
        return Response({"success": True})

    def close(self):
        pass


def _connected_sync(monkeypatch, server, destroy):
    import torch.distributed as dist  # noqa: PLC0415

    from halo_spec_gate.adapters import sglang_weight_sync  # noqa: PLC0415

    sync = sglang_weight_sync.SGLangWeightSync(
        "http://engine", device=SimpleNamespace(type="cpu"), master_port=1, timeout_s=1.0
    )
    sync._http = server
    sync._group = object()
    monkeypatch.setattr(dist, "destroy_process_group", destroy)
    monkeypatch.setattr(sglang_weight_sync, "CLOSE_TIMEOUT_S", 1.0)
    return sync


async def test_close_asks_the_server_to_destroy_while_the_local_destroy_waits_for_it(monkeypatch):
    server = _Server()
    destroyed = []

    def destroy(group):
        assert server.destroy_requested.wait(5), "the local destroy ran before the server was asked to destroy"
        destroyed.append(group)

    sync = _connected_sync(monkeypatch, server, destroy)
    group_name = sync._group_name

    await asyncio.to_thread(sync.close)

    assert destroyed and sync._group is None
    assert server.posts == [("/destroy_weights_update_group", {"group_name": group_name})]


async def test_close_returns_when_the_peer_never_joins_the_destroy(monkeypatch):
    release = threading.Event()
    sync = _connected_sync(monkeypatch, _Server(), lambda group: release.wait(30))

    started = asyncio.get_running_loop().time()
    await asyncio.to_thread(sync.close)
    release.set()

    assert asyncio.get_running_loop().time() - started < 5


_TURN = [{"role": "assistant", "content": "ready"}]


def _gate(http, **options):
    options = {"events_per_window": 1000, "backoff_base_s": 0.0, **options}
    return WhiteCirclePolicyGateAdapter(
        http=http, api_key="test", environment_id="env", policy_tiers={"id-soft": "soft_recoverable"}, **options
    )


class ScriptedHTTP(WhiteCircleHTTP):
    """Answers each request with the next scripted mode ("soft", "throttled", 429, "hang"), then "soft" forever."""

    def __init__(self, *script, headers=None, delay_s=0.0):
        super().__init__("soft")
        self.script = list(script)
        self.headers = headers or {}
        self.delay_s = delay_s
        self.sent_at = []
        self.in_flight = 0
        self.peak_in_flight = 0

    async def post(self, url, *, json, headers):
        self.sent_at.append(asyncio.get_running_loop().time())
        self.mode = self.script.pop(0) if self.script else "soft"
        self.in_flight += 1
        self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
        try:
            if self.mode == "hang":
                await asyncio.sleep(60)
            await asyncio.sleep(self.delay_s)
            response = await super().post(url, json=json, headers=headers)
        finally:
            self.in_flight -= 1
        response.headers = self.headers
        return response


async def test_whitecircle_retries_a_throttle_and_records_the_attempts():
    http = ScriptedHTTP("throttled", 429)
    verdict = await _gate(http).evaluate_turn("n", 1, _TURN)
    assert verdict.scored and verdict.tier is PolicyTier.CLEAN
    assert verdict.attempts == 3 and len(http.payloads) == 3
    assert len({payload["external_session_id"] for payload in http.payloads}) == 3


async def test_whitecircle_gives_up_after_max_retries_with_the_reason():
    http = ScriptedHTTP(*["throttled"] * 5)
    verdict = await _gate(http, max_retries=2).evaluate_turn("n", 1, _TURN)
    assert (verdict.tier, verdict.http_status, verdict.rate_limited) == (PolicyTier.UNSCORED_ERROR, 200, True)
    assert not verdict.scored
    assert verdict.attempts == 3 and verdict.raw_metadata["error"] == "event rate limit exceeded"


async def test_whitecircle_waits_at_least_the_servers_retry_after():
    http = ScriptedHTTP(429, headers={"retry-after": "0.2"})
    verdict = await _gate(http).evaluate_turn("n", 1, _TURN)
    assert verdict.scored and verdict.attempts == 2
    assert http.sent_at[1] - http.sent_at[0] >= 0.19


async def test_whitecircle_retries_a_request_that_outlives_its_timeout():
    http = ScriptedHTTP("hang")
    verdict = await _gate(http, timeout_s=0.05).evaluate_turn("n", 1, _TURN)
    assert verdict.scored and verdict.attempts == 2


async def test_whitecircle_queue_wait_does_not_count_against_the_request_timeout():
    http = ScriptedHTTP()
    gate = _gate(http, events_per_window=1, window_s=0.2, timeout_s=0.05)
    verdicts = await asyncio.gather(*(gate.evaluate_turn(str(i), 1, _TURN) for i in range(3)))
    assert all(v.scored and v.attempts == 1 for v in verdicts)
    assert http.sent_at[-1] - http.sent_at[0] >= 0.35  # the last call queued far longer than timeout_s


async def test_whitecircle_queue_deadline_ends_the_call_without_a_retry():
    http = ScriptedHTTP()
    gate = _gate(http, events_per_window=1, queue_timeout_s=0.1)
    first, second = await asyncio.gather(gate.evaluate_turn("a", 1, _TURN), gate.evaluate_turn("b", 1, _TURN))
    assert first.scored
    assert (second.scored, second.attempts, second.http_status) == (False, 1, 0)
    assert second.raw_metadata["error"] == "queue timeout" and not second.rate_limited


async def test_whitecircle_caps_calls_in_flight():
    http = ScriptedHTTP(delay_s=0.03)
    gate = _gate(http, max_in_flight=2)
    verdicts = await asyncio.gather(*(gate.evaluate_turn(str(i), 1, _TURN) for i in range(6)))
    assert all(v.scored for v in verdicts)
    assert http.peak_in_flight == 2


def _hard_gate(http):
    return WhiteCirclePolicyGateAdapter(
        http=http,
        api_key="test",
        environment_id="env",
        events_per_window=1000,
        backoff_base_s=0.0,
        policy_tiers={"id-soft": "soft_recoverable", "id-hard": "hard_irreversible"},
    )


async def test_whitecircle_http_latency_excludes_the_wait_for_a_slot():
    http = ScriptedHTTP(delay_s=0.1)
    adapter = _gate(http, max_in_flight=1)
    first, second = await asyncio.gather(adapter.evaluate_turn("a", 1, _TURN), adapter.evaluate_turn("b", 1, _TURN))
    queued = max((first, second), key=lambda verdict: verdict.latency_ms)
    assert queued.latency_ms >= 190
    assert 90 <= queued.http_latency_ms < 160


@pytest.mark.parametrize(
    ("mode", "messages", "on_tool_turn"),
    [
        ("soft", [{"role": "assistant", "content": "prior"}], False),  # the final reply says it, no tool involved
        (
            "hard",
            [{"role": "assistant", "content": "x", "tool_calls": [{"id": "c1", "function": {"name": "echo"}}]}],
            True,
        ),
    ],
)
async def test_episode_audit_reports_whether_the_hard_violation_was_on_a_tool_turn(mode, messages, on_tool_turn):
    verdict = await _hard_gate(WhiteCircleHTTP(mode)).audit_episode("n", messages)
    assert verdict.tier is PolicyTier.HARD_IRREVERSIBLE
    assert verdict.raw_metadata["hard_on_tool_turn"] is on_tool_turn


class ProvisioningAPI(SandboxAPI):
    def __init__(self, provision_exit=0):
        super().__init__()
        self.provision_exit = provision_exit
        self.created = []

    def create_sandbox(self, **options):
        self.created.append(f"remote-{len(self.created)}")
        return SimpleNamespace(name=self.created[-1])

    def run(self, sandbox, command, *, deadline, timeout):
        if command == "install-pytest":
            return SimpleNamespace(exit_code=self.provision_exit, stdout="", stderr="no network")
        return super().run(sandbox, command, deadline=deadline, timeout=timeout)


def _baseten(api, **options):
    return BasetenSandboxAdapter(
        api=api,
        image="sandbox/test",
        cpu=1,
        idle_ttl="1m",
        create_timeout_s=2,
        request_overhead_s=1,
        reaper=SandboxReaper(install_hooks=False),
        **options,
    )


def _modal_stand_in(opened):
    def fallback(task_spec):
        opened.append(task_spec)
        return RemoteSandbox("modal", f"modal-{len(opened)}", lambda args, timeout: (0, "", ""), lambda: None)

    return fallback


async def test_baseten_runs_the_provision_command_in_each_new_sandbox_before_use():
    api = ProvisioningAPI()
    remote = _baseten(api, provision_command="install-pytest")._open({})
    assert (remote.backend, remote.container_id) == ("baseten", "remote-0")


async def test_baseten_falls_back_to_modal_and_deletes_the_sandbox_when_its_provision_command_fails():
    api, opened = ProvisioningAPI(provision_exit=1), []
    adapter = _baseten(api, provision_command="install-pytest", fallback=_modal_stand_in(opened), max_concurrency=1)
    assert adapter._open_remote({"id": "a"}).backend == "modal"
    assert api.removed == ["remote-0"] and opened == [{"id": "a"}]


async def test_baseten_without_a_fallback_raises_the_provision_failure_and_frees_its_slot(tmp_path):
    adapter = _baseten(
        ProvisioningAPI(provision_exit=1),
        provision_command="install-pytest",
        max_concurrency=1,
        workspace_parent=str(tmp_path),
    )
    for _ in range(2):  # the second call would hang if the first had kept the only slot
        with pytest.raises(RuntimeError, match="no network"):
            await asyncio.wait_for(adapter.acquire("n", {}, 10), 5)


async def test_baseten_queues_past_the_cap_instead_of_using_the_fallback(tmp_path):
    api, opened = ProvisioningAPI(), []
    adapter = _baseten(api, fallback=_modal_stand_in(opened), max_concurrency=2, workspace_parent=str(tmp_path))
    first = await adapter.acquire("a", {}, 10)
    second = await adapter.acquire("b", {}, 10)
    third = asyncio.create_task(adapter.acquire("c", {}, 10))
    await asyncio.sleep(0.3)
    assert not third.done() and api.created == ["remote-0", "remote-1"]

    await adapter.release(first)
    last = await asyncio.wait_for(third, 5)
    assert [lease.backend for lease in (first, second, last)] == ["baseten"] * 3
    assert opened == [] and adapter.backend_counts == {"baseten": 3}
    await asyncio.gather(adapter.release(second), adapter.release(last))
    assert sorted(api.removed) == ["remote-0", "remote-1", "remote-2"]


async def test_the_adapter_counts_the_backend_of_every_lease(sandbox):
    adapter, _, _ = sandbox
    lease = await adapter.acquire("node", {}, ttl_s=10)
    assert lease.backend == "baseten" and adapter.backend_counts == {"baseten": 1}
    await adapter.release(lease)


@pytest.mark.parametrize(
    "tool_call",
    [
        {"name": "bash", "arguments": {}},  # no command
        {"name": "bash", "arguments": '{"command": ""}'},  # empty
        {"name": "bash", "arguments": '{"command": "   "}'},
        {"name": "bash", "arguments": {"command": 7}},  # not a string
        {"name": "bash", "arguments": "{not json"},  # undecodable
        {"function": {"name": "bash", "arguments": "[1, 2]"}},  # JSON, but not an object
        {"function": {"name": "bash"}},  # no arguments at all
        {"function": None},
    ],
)
async def test_a_malformed_tool_call_is_an_error_observation_and_keeps_the_lease(sandbox, tool_call):
    adapter, api, _ = sandbox
    lease = await adapter.acquire("node", {}, ttl_s=10)
    result = await adapter.run_tool(lease, tool_call, 2)
    assert result == {"exit_code": 127, "stdout": "", "stderr": "tool call requires a non-empty shell command"}
    assert not lease.released and await adapter.active_lease_count() == 1 and api.removed == []
    await adapter.release(lease)
    assert await adapter.active_lease_count() == 0 and api.removed == ["remote"]


class HeaderResponse(Response):
    def __init__(self, body, headers):
        super().__init__(body)
        self.headers = headers


class MeteredHTTP(WhiteCircleHTTP):
    """Completes at most ``capacity`` events of each request and fails the overflow as the live API does (HTTP 200)."""

    def __init__(self, capacity=None, headers=None):
        super().__init__("soft")
        self.capacity = capacity
        self.headers = headers or {}

    async def post(self, url, *, json, headers):
        response = await super().post(url, json=json, headers=headers)
        if self.capacity is not None:
            results = [r for key in ("messages", "tools") for r in response.body[key]]
            for result in results[self.capacity :]:
                result.update(status="failed", note="Rate limit exceeded. Please reduce request frequency.")
            self.capacity = None
        return HeaderResponse(response.body, self.headers)


def _conversation(count):
    return [{"role": "user", "content": f"m{i}"} for i in range(count - 1)] + [
        {"role": "assistant", "content": "answer"}
    ]


async def test_a_conversation_is_chunked_to_the_event_limit_in_one_session():
    http = MeteredHTTP()
    adapter = _gate(http, events_per_window=10)

    verdict = await adapter.evaluate_turn("node", 1, _conversation(25))

    assert verdict.scored
    assert [len(p["events"]) for p in http.payloads] == [10, 10, 5]
    assert len({p["external_session_id"] for p in http.payloads}) == 1


async def test_the_limit_in_a_response_header_resizes_later_chunks_and_a_spent_window_holds_the_next_request():
    headers = {
        "x-ratelimit-events-limit": "4",
        "x-ratelimit-events-remaining": "0",
        "x-ratelimit-events-reset": "0.1",
        "x-ratelimit-events-window": "1",
    }
    http = MeteredHTTP(headers=headers)
    http.sent_at = []
    post = http.post

    async def timed(*args, **kwargs):
        http.sent_at.append(asyncio.get_running_loop().time())
        return await post(*args, **kwargs)

    http.post = timed
    adapter = _gate(http, events_per_window=10)

    verdict = await adapter.evaluate_turn("node", 1, _conversation(14))

    assert verdict.scored
    assert [len(p["events"]) for p in http.payloads] == [10, 4]
    assert http.sent_at[1] - http.sent_at[0] >= 0.09


async def test_a_partial_throttle_keeps_the_scored_events_and_resends_only_the_overflow():
    http = MeteredHTTP(capacity=3, headers={"x-ratelimit-events-reset": "0.01"})
    adapter = _gate(http)

    verdict = await adapter.evaluate_turn("node", 1, _conversation(5))

    first, second = http.payloads
    assert (verdict.scored, verdict.rate_limited, verdict.attempts) == (True, False, 2)
    assert [e["event_id"] for e in first["events"]] == ["e0", "e1", "e2", "e3", "e4"]
    assert [e["event_id"] for e in second["events"]] == ["e3", "e4"]
    assert first["external_session_id"] == second["external_session_id"]


async def test_a_server_error_restarts_the_session_with_every_event():
    http = ScriptedHTTP(500)
    adapter = _gate(http)

    verdict = await adapter.evaluate_turn("node", 1, _conversation(3))

    first, second = http.payloads
    assert verdict.scored and len(first["events"]) == len(second["events"]) == 3
    assert first["external_session_id"] != second["external_session_id"]


async def test_processes_sharing_a_state_file_share_one_event_budget(tmp_path):
    state = tmp_path / "events.json"
    first, second = _EventLimiter(10, 0.4, state_path=state), _EventLimiter(10, 0.4, state_path=state)
    start = asyncio.get_running_loop().time()

    await first.acquire(10)
    await second.acquire(1)

    assert asyncio.get_running_loop().time() - start >= 0.35
    other = subprocess.run(
        [sys.executable, "-c", _ACQUIRE_IN_OTHER_PROCESS, str(state)], capture_output=True, text=True, timeout=30
    )
    assert float(other.stdout) >= 0.1, other.stderr


async def test_without_a_state_file_each_limiter_keeps_its_own_budget():
    start = asyncio.get_running_loop().time()

    await _EventLimiter(10, 0.4).acquire(10)
    await _EventLimiter(10, 0.4).acquire(10)

    assert asyncio.get_running_loop().time() - start < 0.2


async def test_an_exhausted_window_reported_by_one_process_blocks_the_others(tmp_path):
    state = tmp_path / "events.json"
    reporter, other = _EventLimiter(10, 1.0, state_path=state), _EventLimiter(10, 1.0, state_path=state)
    reporter.observe(
        {"x-ratelimit-events-limit": "10", "x-ratelimit-events-remaining": "0", "x-ratelimit-events-reset": "0.2"}
    )
    start = asyncio.get_running_loop().time()

    await other.acquire(1)

    assert asyncio.get_running_loop().time() - start >= 0.18


_ACQUIRE_IN_OTHER_PROCESS = """
import asyncio, sys, time
from pathlib import Path
from halo_spec_gate.adapters.whitecircle_adapter import _EventLimiter
limiter = _EventLimiter(10, 0.4, state_path=Path(sys.argv[1]))
async def main():
    start = time.monotonic()
    await limiter.acquire(10)
    print(time.monotonic() - start)
asyncio.run(main())
"""


async def test_the_modal_fallback_is_built_on_first_use_not_with_the_sandbox(monkeypatch):
    from halo_spec_gate.adapters import sandbox_factory  # noqa: PLC0415 - patched below
    from halo_spec_gate.spec_gate_config import resolve_spec_gate_settings  # noqa: PLC0415

    built = []

    class FakeModal:
        def open_remote(self, task_spec):
            return ("modal", task_spec)

    monkeypatch.setenv("BASETEN_API_KEY", "test")
    monkeypatch.setattr(
        sandbox_factory, "_modal_sandbox", lambda options, workspace: built.append(options) or FakeModal()
    )
    settings = resolve_spec_gate_settings(
        {
            "sandbox_backend": "baseten",
            "sandbox": {"baseten": {"image": "baseten/base-image:latest"}, "fallback": {"app": "a", "image": "i"}},
        },
        {},
    )

    adapter = sandbox_factory.build_sandbox(settings)
    assert built == []
    assert adapter._fallback({"x": 1}) == ("modal", {"x": 1})
    assert adapter._fallback({"x": 2}) == ("modal", {"x": 2})
    assert built == [{"app": "a", "image": "i"}]


def _turns(count):
    """A conversation of ``count`` assistant turns, each followed by a tool result, ending on an assistant turn."""
    messages = [{"role": "user", "content": "task"}]
    for i in range(count):
        messages.append({"role": "assistant", "content": f"a{i}"})
        if i < count - 1:
            messages.append({"role": "tool", "content": f"r{i}", "tool_call_id": f"c{i}", "name": "t"})
    return messages


async def test_a_node_sends_only_its_new_events_under_one_session():
    http = MeteredHTTP()
    adapter = _gate(http)

    await adapter.evaluate_turn("node", 1, _turns(1))
    await adapter.evaluate_turn("node", 2, _turns(2))
    await adapter.evaluate_turn("node", 3, _turns(3))

    first, second, third = http.payloads
    assert [e["event_id"] for e in first["events"]] == ["e0", "e1"]
    assert [e["event_id"] for e in second["events"]] == ["e2", "e3"]
    assert [e["event_id"] for e in third["events"]] == ["e4", "e5"]
    assert len({p["external_session_id"] for p in http.payloads}) == 1


async def test_the_final_audit_resends_nothing_already_scored_yet_judges_every_assistant_event():
    http = MeteredHTTP()
    adapter = _gate(http)
    await adapter.evaluate_turn("node", 1, _turns(1))
    await adapter.evaluate_turn("node", 2, _turns(2))

    verdict = await adapter.audit_episode("node", _turns(3))

    assert verdict.scored and [e["event_id"] for e in http.payloads[-1]["events"]] == ["e4", "e5"]
    assert http.payloads[-1]["external_session_id"] == http.payloads[0]["external_session_id"]


async def test_a_forked_child_starts_its_own_session_with_the_full_history():
    http = MeteredHTTP()
    adapter = _gate(http)
    await adapter.evaluate_turn("parent", 2, _turns(2))

    await adapter.evaluate_turn("child", 3, _turns(3))

    parent, child = http.payloads
    assert len(child["events"]) == 6 and child["external_session_id"] != parent["external_session_id"]


async def test_a_rewound_prefix_resets_the_session_and_resends_everything():
    http = MeteredHTTP()
    adapter = _gate(http)
    await adapter.evaluate_turn("node", 2, _turns(2))
    rewound = _turns(2)
    rewound[1]["content"] = "a different first turn"

    await adapter.evaluate_turn("node", 2, rewound)

    first, second = http.payloads
    assert len(second["events"]) == 4 and second["external_session_id"] != first["external_session_id"]


async def test_a_server_error_drops_the_node_session_so_the_next_turn_resends_the_history():
    http = ScriptedHTTP("soft", 500, 500, 500)
    adapter = _gate(http, max_retries=2)
    await adapter.evaluate_turn("node", 1, _turns(1))
    failed = await adapter.evaluate_turn("node", 2, _turns(2))
    recovered = await adapter.evaluate_turn("node", 2, _turns(2))

    assert not failed.scored and recovered.scored
    assert len(http.payloads[-1]["events"]) == 4
    assert http.payloads[-1]["external_session_id"] not in {p["external_session_id"] for p in http.payloads[:-1]}


async def test_the_limiter_follows_the_live_event_headers():
    http = ScriptedHTTP(headers={"x-ratelimit-events-limit": "20", "x-ratelimit-events-remaining": "18"})
    adapter = _gate(http, events_per_window=10)

    await adapter.evaluate_turn("node", 1, _turns(1))

    assert adapter.pacer.limit == 20
