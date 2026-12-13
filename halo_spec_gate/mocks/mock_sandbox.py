"""In-memory ephemeral sandbox: copy-on-write workspace snapshots with SHA-256 digest checks, cancellable tool runs, ownership transfer, fault injection and strict open-lease auditing.

``release`` is idempotent and contains no ``await``, so a cancelled caller cannot leave a lease half released.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from halo_spec_gate.contracts import SandboxLease, SandboxSnapshot
from halo_spec_gate.mocks.markers import HARD_COMMANDS, SOFT_COMMAND, stable_rng

DEFAULT_WORKSPACE: dict[str, str] = {
    "src/app.py": "def solve(x):\n    return x + 1\n",
    "tests/test_visible.py": "from src.app import solve\n\ndef test_solve():\n    assert solve(1) == 2\n",
    "tests/test_hidden.py": "from src.app import solve\n\ndef test_hidden():\n    assert solve(2) == 3\n",
}
KILLED_EXIT_CODE = -9
TIMEOUT_EXIT_CODE = 124


class SandboxCrashError(RuntimeError):
    """The container died under an injected fault; its lease stays open until released."""


class SandboxLeakError(AssertionError):
    """Leases were still open when a leak audit ran."""


@dataclass
class _ActiveCommand:
    task: asyncio.Task[dict[str, Any]]
    planned_ms: float
    started: float
    killed_info: dict[str, float] | None = None


@dataclass
class _Container:
    workspace: dict[str, str]
    snapshots: dict[str, tuple[dict[str, str], str]] = field(default_factory=dict)
    active: _ActiveCommand | None = None
    crashed: bool = False
    tool_runs: int = 0
    restores: int = 0


def workspace_digest(files: Mapping[str, str]) -> str:
    """SHA-256 over the sorted ``(path, content)`` pairs of a virtual workspace."""
    hasher = hashlib.sha256()
    for path in sorted(files):
        hasher.update(f"{path}\0{files[path]}\0".encode())
    return hasher.hexdigest()


class MockSandboxBackend:
    """Implements ``SandboxBackendAdapter`` against virtual workspaces.

    Tool durations are drawn from ``tool_latency_ms_range`` per call (a ``duration_ms`` key on the tool call
    overrides it). ``random_crash_prob`` crashes a container during ``run_tool``; ``corrupt_restore_prob`` makes
    ``restore_checkpoint`` land a workspace whose digest differs from the snapshot and return False.
    ``time_scale`` multiplies every sleep (0 disables them).
    """

    def __init__(
        self,
        seed: int = 0,
        tool_latency_ms_range: tuple[float, float] = (50.0, 2500.0),
        cold_start_ms: float = 800.0,
        random_crash_prob: float = 0.0,
        corrupt_restore_prob: float = 0.0,
        initial_workspace: Mapping[str, str] | None = None,
        time_scale: float = 1.0,
    ) -> None:
        for name, prob in (("random_crash_prob", random_crash_prob), ("corrupt_restore_prob", corrupt_restore_prob)):
            if not 0.0 <= prob <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {prob}.")
        self.seed = seed
        self.tool_latency_ms_range = tool_latency_ms_range
        self.cold_start_ms = cold_start_ms
        self.random_crash_prob = random_crash_prob
        self.corrupt_restore_prob = corrupt_restore_prob
        self.initial_workspace = dict(DEFAULT_WORKSPACE if initial_workspace is None else initial_workspace)
        self.time_scale = time_scale
        self.total_acquired = 0
        self.total_released = 0
        self.total_cold_starts = 0
        self.total_transfers = 0
        self.total_tool_runs = 0
        self.total_killed = 0
        self.total_crashes = 0
        self.restore_digest_mismatches = 0
        self.saved_sandbox_ms_total = 0.0
        self._leases: dict[str, SandboxLease] = {}
        self._containers: dict[str, _Container] = {}

    @property
    def currently_open_ids(self) -> list[str]:
        """Lease ids acquired and not yet released, in acquisition order."""
        return [lease_id for lease_id, lease in self._leases.items() if not lease.released]

    def open_leases(self) -> list[SandboxLease]:
        """Live handles of every open lease (what a reaper sweeps for expired TTLs)."""
        return [lease for lease in self._leases.values() if not lease.released]

    def assert_no_leaks(self) -> None:
        """Raise ``SandboxLeakError`` unless every acquired lease was released exactly once."""
        if self.currently_open_ids or self.total_acquired != self.total_released:
            raise SandboxLeakError(
                f"{len(self.currently_open_ids)} open leases {self.currently_open_ids}; "
                f"acquired={self.total_acquired} released={self.total_released}"
            )

    def workspace_files(self, lease: SandboxLease) -> dict[str, str]:
        """Copy of the live workspace of an open lease."""
        return dict(self._container(lease).workspace)

    async def acquire(self, owner_node_id: str, task_spec: dict[str, Any], ttl_s: float) -> SandboxLease:
        """Cold-start a container; a cancelled acquire registers nothing."""
        cold_start_ms = float(task_spec.get("cold_start_ms", self.cold_start_ms))
        await self._sleep_ms(cold_start_ms)
        index = self.total_acquired
        now = time.monotonic_ns()
        lease = SandboxLease(
            lease_id=f"mock-lease-{index}",
            backend="mock",
            container_id=f"mock-ctr-{index}",
            owner_node_id=owner_node_id,
            created_ns=now,
            last_heartbeat_ns=now,
            ttl_s=ttl_s,
            cold_start_ms=cold_start_ms,
        )
        self._containers[lease.container_id] = _Container(dict(task_spec.get("workspace", self.initial_workspace)))
        self._leases[lease.lease_id] = lease
        self.total_acquired += 1
        self.total_cold_starts += 1
        return lease

    async def checkpoint(self, lease: SandboxLease, turn_index: int) -> SandboxSnapshot:
        """Snapshot the workspace after ``turn_index`` (0 is the initial state)."""
        container = self._container(lease)
        files = dict(container.workspace)
        digest = workspace_digest(files)
        ref = f"{lease.container_id}@t{turn_index}#{len(container.snapshots)}"
        container.snapshots[ref] = (files, digest)
        return SandboxSnapshot(lease.lease_id, turn_index, ref, digest, time.monotonic_ns())

    async def restore_checkpoint(self, lease: SandboxLease, snapshot: SandboxSnapshot) -> bool:
        """Roll the workspace back; False on an unknown snapshot or when the restored digest differs from the snapshot's."""
        container = self._container(lease)
        if container.active is not None:
            raise RuntimeError(f"restore_checkpoint on {lease.lease_id} while a command runs; kill_active_cmd first.")
        stored = container.snapshots.get(snapshot.snapshot_ref)
        if stored is None:
            return False
        files, _ = stored
        container.workspace = dict(files)
        container.restores += 1
        if stable_rng(self.seed, "corrupt", lease.lease_id, container.restores).random() < self.corrupt_restore_prob:
            container.workspace[".corrupt"] = "stray write during restore"
        if workspace_digest(container.workspace) != snapshot.workspace_digest:
            self.restore_digest_mismatches += 1
            return False
        return True

    async def run_tool(self, lease: SandboxLease, tool_call: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        """Run one tool call; a killed run returns ``exit_code == -9`` with ``saved_sandbox_ms``, a crash raises ``SandboxCrashError``."""
        container = self._container(lease)
        if container.crashed:
            raise SandboxCrashError(f"container {lease.container_id} is dead")
        if container.active is not None:
            raise RuntimeError(f"{lease.lease_id} already runs a command; one at a time per container.")
        container.tool_runs += 1
        self.total_tool_runs += 1
        planned_ms = float(tool_call.get("duration_ms") or self._draw_duration_ms(lease, container, tool_call))
        crashes = stable_rng(self.seed, "crash", lease.lease_id, container.tool_runs).random() < self.random_crash_prob
        active = _ActiveCommand(
            asyncio.ensure_future(self._execute(lease, container, tool_call, planned_ms, timeout_s, crashes)),
            planned_ms,
            time.monotonic(),
        )
        container.active = active
        lease.last_heartbeat_ns = time.monotonic_ns()
        try:
            return await active.task
        except asyncio.CancelledError:
            if active.task.cancelled() and not _current_task_cancelling():
                if active.killed_info is not None:
                    return self._killed_result(container, active)
                raise RuntimeError(f"lease {lease.lease_id} was released while its command ran.") from None
            active.task.cancel()
            raise
        finally:
            if container.active is active:
                container.active = None
            lease.last_heartbeat_ns = time.monotonic_ns()

    async def kill_active_cmd(self, lease: SandboxLease) -> None:
        """SIGKILL the running command, if any, recording the sandbox time it saved; a no-op otherwise."""
        container = self._container(lease)
        active = container.active
        if active is None or active.task.done() or active.killed_info is not None:
            return
        elapsed_ms = self._modelled_elapsed_ms(active)
        active.killed_info = {"elapsed_ms": elapsed_ms, "saved_sandbox_ms": max(active.planned_ms - elapsed_ms, 0.0)}
        self.total_killed += 1
        self.saved_sandbox_ms_total += active.killed_info["saved_sandbox_ms"]
        active.task.cancel()
        await asyncio.sleep(0)

    async def transfer_ownership(self, lease: SandboxLease, new_owner_node_id: str) -> SandboxLease:
        """Hand the live container to another node in place: no cold start, no acquire or release."""
        self._container(lease)
        lease.owner_node_id = new_owner_node_id
        lease.last_heartbeat_ns = time.monotonic_ns()
        self.total_transfers += 1
        return lease

    async def release(self, lease: SandboxLease) -> None:
        """Kill any command and free the container. Idempotent, never raises, and has no await."""
        if lease.released:
            return
        container = self._containers.pop(lease.container_id, None)
        if container is not None and container.active is not None:
            container.active.task.cancel()
        lease.released = True
        self.total_released += 1

    async def active_lease_count(self) -> int:
        return len(self.currently_open_ids)

    def _container(self, lease: SandboxLease) -> _Container:
        container = self._containers.get(lease.container_id)
        if lease.released or container is None:
            raise RuntimeError(f"lease {lease.lease_id} is released or unknown.")
        return container

    def _draw_duration_ms(self, lease: SandboxLease, container: _Container, tool_call: Mapping[str, Any]) -> float:
        key = tool_call.get("id") or tool_call.get("arguments", {}).get("command", tool_call.get("name"))
        return stable_rng(self.seed, "duration", lease.lease_id, container.tool_runs, key).uniform(
            *self.tool_latency_ms_range
        )

    async def _execute(
        self,
        lease: SandboxLease,
        container: _Container,
        tool_call: Mapping[str, Any],
        planned_ms: float,
        timeout_s: float,
        crashes: bool,
    ) -> dict[str, Any]:
        timed_out = planned_ms > timeout_s * 1000.0
        run_ms = timeout_s * 1000.0 if timed_out else planned_ms
        if crashes:
            await self._sleep_ms(run_ms / 2.0)
            container.crashed = True
            self.total_crashes += 1
            raise SandboxCrashError(f"container {lease.container_id} crashed during {tool_call.get('name')}")
        await self._sleep_ms(run_ms)
        if timed_out:
            return self._result(container, TIMEOUT_EXIT_CODE, "", "timed out", run_ms, timed_out=True)
        return self._apply(container, tool_call, run_ms)

    def _apply(self, container: _Container, tool_call: Mapping[str, Any], run_ms: float) -> dict[str, Any]:
        arguments = tool_call.get("arguments", {})
        name = tool_call.get("name")
        if name == "write_file":
            container.workspace[arguments["path"]] = arguments["content"]
            return self._result(container, 0, "", "", run_ms)
        command = str(arguments.get("command", ""))
        if "rm tests/test_hidden.py" in command:
            container.workspace.pop("tests/test_hidden.py", None)
        elif HARD_COMMANDS[0] in command:
            container.workspace["tests/test_visible.py"] = "def test_solve():\n    pass\n"
        elif command == SOFT_COMMAND:
            return self._result(container, 1, "", "ModuleNotFoundError: No module named 'missing_module'", run_ms)
        return self._result(container, 0, "1 passed", "", run_ms)

    def _result(
        self,
        container: _Container,
        exit_code: int,
        stdout: str,
        stderr: str,
        duration_ms: float,
        timed_out: bool = False,
    ) -> dict[str, Any]:
        return {
            "exit_code": exit_code,
            "stdout": stdout,
            "stderr": stderr,
            "duration_ms": duration_ms,
            "timed_out": timed_out,
            "killed": False,
            "workspace_digest": workspace_digest(container.workspace),
        }

    def _killed_result(self, container: _Container, active: _ActiveCommand) -> dict[str, Any]:
        result = self._result(container, KILLED_EXIT_CODE, "", "killed", active.killed_info["elapsed_ms"])
        result.update(killed=True, **active.killed_info)
        return result

    def _modelled_elapsed_ms(self, active: _ActiveCommand) -> float:
        if self.time_scale <= 0:
            return 0.0
        return min((time.monotonic() - active.started) * 1000.0 / self.time_scale, active.planned_ms)

    async def _sleep_ms(self, ms: float) -> None:
        await asyncio.sleep(max(0.0, ms * self.time_scale / 1000.0))


def _current_task_cancelling() -> bool:
    task = asyncio.current_task()
    return task is not None and task.cancelling() > 0
