"""Baseten sandbox provisioning and the workspace protocol shared with Modal."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import dataclasses
import json
import logging
import math
import shlex
import threading
import time
from collections import Counter
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import uuid4

from halo_spec_gate.contracts import SandboxLease, SandboxSnapshot
from halo_spec_gate.sandbox_reaper import SandboxReaper, sandbox_reaper

logger = logging.getLogger(__name__)

# Runs in the sandbox's control process. Tool commands use a separate uid and session.
_WORKSPACE_PROGRAM = r"""
import fcntl
import hashlib
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
from pathlib import Path

root = Path(sys.argv[1])
action, data = sys.argv[2], json.loads(sys.argv[3])
work = root / "workspace"
control = root / "control"

def entries(store=False):
    result = {}
    for directory, subdirs, files in os.walk(work, followlinks=False, onerror=raise_error):
        for name in sorted(subdirs + files):
            path = Path(directory) / name
            details = path.lstat()
            mode = stat.S_IMODE(details.st_mode) & 0o777
            if stat.S_ISLNK(details.st_mode):
                entry = ["link", os.readlink(path)]
            elif stat.S_ISDIR(details.st_mode):
                entry = ["directory", mode]
            elif stat.S_ISREG(details.st_mode):
                with path.open("rb") as source:
                    digest = hashlib.file_digest(source, "sha256").hexdigest()
                    blob = control / "blobs" / digest
                    if store and not blob.exists():
                        source.seek(0)
                        info = tarfile.TarInfo("content")
                        info.size = details.st_size
                        temporary = blob.with_suffix(".tmp")
                        with tarfile.open(temporary, "w") as archive:
                            archive.addfile(info, source)
                        temporary.replace(blob)
                entry = ["file", mode, digest]
            else:
                raise ValueError(f"unsupported workspace entry: {path.relative_to(work)}")
            result[path.relative_to(work).as_posix()] = entry
    result["."] = ["directory", stat.S_IMODE(work.stat().st_mode) & 0o777]
    return result

def raise_error(error):
    raise error

def encode(tree):
    return json.dumps(tree, sort_keys=True, separators=(",", ":")).encode()

def restore(expected, uid, gid):
    manifest = (control / "snapshots" / expected).read_bytes()
    if hashlib.sha256(manifest).hexdigest() != expected:
        raise ValueError("snapshot manifest SHA-256 mismatch")
    desired, current = json.loads(manifest), entries()
    # Remove missing entries and type changes bottom-up. Apply additions top-down.
    for name in sorted(current, key=lambda name: (name.count("/"), name), reverse=True):
        if name == ".":
            continue
        path = work / name
        old = current[name]
        new = desired.get(name)
        if new is None or new[0] != old[0] or (old[0] == "link" and new != old):
            if old[0] == "directory":
                path.rmdir()
            else:
                path.unlink()
    for name in sorted(desired, key=lambda name: (name.count("/"), name)):
        if desired[name] == current.get(name):
            continue
        path = work / name
        kind, *metadata = desired[name]
        if kind == "directory":
            path.mkdir(exist_ok=True)
        elif kind == "link":
            path.symlink_to(metadata[0])
        else:
            # Unlink first so a hard link in the current workspace cannot alter another path.
            path.unlink(missing_ok=True)
            with tarfile.open(control / "blobs" / metadata[1], "r") as archive:
                with archive.extractfile("content") as source, path.open("xb") as target:
                    shutil.copyfileobj(source, target)
        os.chown(path, uid, gid, follow_symlinks=False)
        if kind != "link":
            path.chmod(metadata[0])
    if hashlib.sha256(encode(entries())).hexdigest() != expected:
        raise ValueError("restored workspace SHA-256 mismatch")

def kill_group(pid):
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass

def command():
    marker = control / data["run_id"]
    with (control / "command.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # A kill can arrive while the tool's provider request is still starting.
        if marker.exists():
            print(json.dumps(dict(exit_code=-signal.SIGKILL, stdout="", stderr="")))
            return
        with subprocess.Popen(
            ["/bin/sh", "-c", data["command"]],
            cwd=work, start_new_session=True, user=data["uid"], group=data["gid"], extra_groups=[],
            env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(work), "TMPDIR": str(work)},
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        ) as process:
            marker.write_text(str(process.pid))
            fcntl.flock(lock, fcntl.LOCK_UN)
            timed_out = False
            try:
                stdout, stderr = process.communicate(timeout=data["timeout"])
            except subprocess.TimeoutExpired:
                timed_out = True
                kill_group(process.pid)
                stdout, stderr = process.communicate(timeout=data["cleanup_timeout"])
            finally:
                fcntl.flock(lock, fcntl.LOCK_EX)
                kill_group(process.pid)
                marker.write_text("")
            print(json.dumps(dict(exit_code=process.returncode, timed_out=timed_out,
                                  stdout=stdout.decode(errors="replace"), stderr=stderr.decode(errors="replace"))))

if action == "init":
    root.mkdir(mode=0o711)
    root.chmod(0o711)
    control.mkdir(mode=0o700)
    (control / "blobs").mkdir()
    (control / "snapshots").mkdir()
    work.mkdir(mode=0o700)
    os.chown(work, data["uid"], data["gid"])
elif action == "snapshot":
    manifest = encode(entries(store=True))
    digest = hashlib.sha256(manifest).hexdigest()
    (control / "snapshots" / digest).write_bytes(manifest)
    print(digest)
elif action == "restore":
    restore(data["digest"], data["uid"], data["gid"])
elif action == "run":
    command()
elif action == "kill":
    with (control / "command.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker = control / data["run_id"]
        pid = marker.read_text() if marker.exists() else ""
        if pid:
            kill_group(int(pid))
        marker.write_text("")
elif action == "forget":
    (control / data["run_id"]).unlink(missing_ok=True)
"""


@dataclass(frozen=True)
class RemoteSandbox:
    """Synchronous provider calls against a single Linux container or microVM."""

    backend: Literal["baseten", "modal"]
    container_id: str
    exec: Callable[[list[str], float], tuple[int, str, str]]
    close: Callable[[], None]


@dataclass
class _Workspace:
    remote: RemoteSandbox
    root: str
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    active: _Command | None = None
    reaped: bool = False
    snapshots: set[SandboxSnapshot] = field(default_factory=set)


@dataclass(frozen=True)
class _Command:
    run_id: str
    result: asyncio.Task


class RemoteSandboxAdapterBase:
    def __init__(
        self,
        *,
        provision: Callable[[dict[str, Any]], RemoteSandbox],
        reaper: SandboxReaper | None = None,
        tool_uid: int = 65534,
        tool_gid: int = 65534,
        operation_timeout_s: float = 15,
        workspace_parent: str = "/tmp",
        interpreter: str = "python3",
    ):
        if min(tool_uid, tool_gid) <= 0 or not math.isfinite(operation_timeout_s) or operation_timeout_s <= 0:
            raise ValueError("sandbox tools require an unprivileged uid/gid and a positive finite operation timeout")
        self._provision = provision
        self._reaper = reaper if reaper is not None else sandbox_reaper
        self._identity = {"uid": tool_uid, "gid": tool_gid}
        self._operation_timeout = operation_timeout_s
        self._workspace_parent = workspace_parent.rstrip("/")
        self._interpreter = interpreter
        self._workspaces: dict[str, _Workspace] = {}
        self.backend_counts: Counter[str] = Counter()

    async def acquire(self, owner_node_id: str, task_spec: dict[str, Any], ttl_s: float) -> SandboxLease:
        if not owner_node_id or not math.isfinite(ttl_s) or ttl_s <= 0:
            raise ValueError("sandbox acquisition requires an owner and a positive finite TTL")
        self._reaper.start()
        start = time.monotonic_ns()

        def open_lease() -> tuple[SandboxLease, _Workspace]:
            remote = self._provision(task_spec)
            self.backend_counts[remote.backend] += 1
            workspace = _Workspace(remote, f"{self._workspace_parent}/spec-gate-{uuid4().hex}")

            def close():
                remote.close()
                workspace.reaped = True

            try:
                lease = self._reaper.register(
                    remote.backend, remote.container_id, owner_node_id, ttl_s, start, self, close
                )
            except BaseException:
                remote.close()
                raise
            return lease, workspace

        provision = asyncio.create_task(asyncio.to_thread(open_lease))
        try:
            lease, workspace = await asyncio.shield(provision)
        except asyncio.CancelledError:
            # The worker can still finish provisioning after its caller was cancelled.
            provision.add_done_callback(self._release_cancelled_acquisition)
            raise
        self._drop_reaped_workspaces()
        self._workspaces[lease.lease_id] = workspace
        try:
            await self._exec(workspace, "init", self._identity)
            if setup := task_spec.get("setup_command"):
                prepared = await self.run_tool(
                    lease, {"command": setup}, task_spec.get("setup_timeout_s", self._operation_timeout)
                )
                if prepared["exit_code"] != 0:
                    raise RuntimeError("sandbox setup command failed")
            self.heartbeat(lease)
        except BaseException:
            await self.release(lease)
            raise
        return lease

    @asynccontextmanager
    async def leased(self, owner_node_id: str, task_spec: dict[str, Any], ttl_s: float):
        lease = await self.acquire(owner_node_id, task_spec, ttl_s)
        try:
            yield lease
        finally:
            await self.release(lease)

    def heartbeat(self, lease: SandboxLease) -> None:
        self._reaper.heartbeat(lease)

    async def checkpoint(self, lease: SandboxLease, turn_index: int) -> SandboxSnapshot:
        workspace = self._workspace(lease)
        async with workspace.lock:
            self._require_idle(lease, workspace)
            digest = (await self._edit_workspace(lease, workspace, "snapshot", {})).strip()
            if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
                await self.release(lease)
                raise RuntimeError("sandbox returned an invalid SHA-256 snapshot")
            snapshot = SandboxSnapshot(lease.lease_id, turn_index, digest, digest, time.monotonic_ns())
            workspace.snapshots.add(snapshot)
            return snapshot

    async def run_tool(self, lease: SandboxLease, tool_call: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("tool timeout must be positive and finite")
        command = _shell_command(tool_call)
        if command is None:
            # The model wrote the call, so it gets an error to react to; the rollout and its lease carry on.
            self.heartbeat(lease)
            return {"exit_code": MALFORMED_TOOL_CALL_EXIT, "stdout": "", "stderr": MALFORMED_TOOL_CALL_ERROR}
        workspace = self._workspace(lease)
        async with workspace.lock:
            self._require_idle(lease, workspace)
            run_id = uuid4().hex
            data = {
                **self._identity,
                "run_id": run_id,
                "command": command,
                "timeout": timeout_s,
                "cleanup_timeout": self._operation_timeout,
            }
            result = asyncio.create_task(self._exec(workspace, "run", data, timeout_s + 2 * self._operation_timeout))
            active = workspace.active = _Command(run_id, result)
        try:
            output = json.loads(await asyncio.shield(result))
            async with workspace.lock:
                if workspace.active is active:
                    await self._forget(workspace, active)
                    self.heartbeat(lease)
            return output
        except asyncio.CancelledError:
            await self.kill_active_cmd(lease)
            raise
        except Exception:
            await self.release(lease)
            raise

    async def kill_active_cmd(self, lease: SandboxLease) -> None:
        if lease.released:
            return
        workspace = self._workspace(lease)
        async with workspace.lock:
            self.heartbeat(lease)
            active = workspace.active
            if active is None:
                return
            try:
                await self._exec(workspace, "kill", {"run_id": active.run_id})
                async with asyncio.timeout(self._operation_timeout):
                    await asyncio.shield(active.result)
                await self._forget(workspace, active)
            except BaseException:
                await self.release(lease)
                raise

    async def restore_checkpoint(self, lease: SandboxLease, snapshot: SandboxSnapshot) -> bool:
        workspace = self._workspace(lease)
        async with workspace.lock:
            self._require_idle(lease, workspace)
            if snapshot not in workspace.snapshots or snapshot.snapshot_ref != snapshot.workspace_digest:
                await self.release(lease)
                return False
            try:
                await self._edit_workspace(
                    lease, workspace, "restore", {**self._identity, "digest": snapshot.workspace_digest}
                )
            except Exception:
                if not lease.released:
                    raise
                logger.exception("Sandbox restore failed for lease %s", lease.lease_id)
                return False
            return True

    async def transfer_ownership(self, lease: SandboxLease, new_owner_node_id: str) -> SandboxLease:
        workspace = self._workspace(lease)
        async with workspace.lock:
            self._require_idle(lease, workspace)
            return self._reaper.transfer(lease, new_owner_node_id)

    async def release(self, lease: SandboxLease) -> None:
        await asyncio.to_thread(self._reaper.release, lease)
        if lease.released:
            workspace = self._workspaces.pop(lease.lease_id, None)
            if workspace is not None and workspace.active is not None:
                workspace.active.result.add_done_callback(self._observe_command)

    async def active_lease_count(self) -> int:
        self._drop_reaped_workspaces()
        return self._reaper.active_count(self)

    def _drop_reaped_workspaces(self) -> None:
        self._workspaces = {
            lease_id: workspace for lease_id, workspace in self._workspaces.items() if not workspace.reaped
        }

    def _workspace(self, lease: SandboxLease) -> _Workspace:
        self.heartbeat(lease)
        return self._workspaces[lease.lease_id]

    def _require_idle(self, lease: SandboxLease, workspace: _Workspace) -> None:
        self.heartbeat(lease)
        if workspace.active is not None:
            raise RuntimeError("sandbox already has an active command")

    async def _edit_workspace(self, lease: SandboxLease, workspace: _Workspace, action: str, data: dict) -> str:
        try:
            value = await self._exec(workspace, action, data)
            self.heartbeat(lease)
            return value
        except BaseException:
            await self.release(lease)
            raise

    async def _forget(self, workspace: _Workspace, active: _Command) -> None:
        await self._exec(workspace, "forget", {"run_id": active.run_id})
        workspace.active = None

    async def _exec(self, workspace: _Workspace, action: str, data: dict, timeout: float | None = None) -> str:
        args = [self._interpreter, "-I", "-c", _WORKSPACE_PROGRAM, workspace.root, action, json.dumps(data)]
        code, stdout, stderr = await asyncio.to_thread(
            workspace.remote.exec, args, self._operation_timeout if timeout is None else timeout
        )
        if code != 0:
            raise RuntimeError(f"sandbox {action} failed (exit {code}): {stderr.strip()[-500:]}")
        return stdout

    def _release_cancelled_acquisition(self, task: asyncio.Task) -> None:
        if not task.cancelled() and task.exception() is None:
            lease, _ = task.result()
            asyncio.create_task(self.release(lease)).add_done_callback(self._observe_command)

    @staticmethod
    def _observe_command(task: asyncio.Task) -> None:
        if not task.cancelled() and (error := task.exception()) is not None:
            asyncio.get_running_loop().call_exception_handler(
                {"message": "Sandbox cleanup failed", "exception": error}
            )


MALFORMED_TOOL_CALL_EXIT = 127
MALFORMED_TOOL_CALL_ERROR = "tool call requires a non-empty shell command"


def _shell_command(tool_call: Any) -> str | None:
    """The command a model's tool call asks to run, or None when its arguments are missing, malformed or empty."""
    try:
        function = tool_call.get("function", tool_call)
        args = function.get("arguments", function)
        args = json.loads(args) if isinstance(args, str) else args
        command = args.get("command", args.get("cmd"))
    except (AttributeError, TypeError, ValueError):
        return None
    return command if isinstance(command, str) and command.strip() else None


class _Slot:
    """One of the adapter's concurrency slots, given back exactly once whichever of the paths that can end its sandbox
    runs first, from any thread."""

    def __init__(self, gate: asyncio.Semaphore, loop: asyncio.AbstractEventLoop):
        self._gate = gate
        self._loop = loop
        self._lock = threading.Lock()
        self._released = False

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
        with contextlib.suppress(RuntimeError):  # the loop is already closed at interpreter exit
            self._loop.call_soon_threadsafe(self._gate.release)


_SLOT: contextvars.ContextVar[_Slot | None] = contextvars.ContextVar("baseten_slot", default=None)


class BasetenSandboxAdapter(RemoteSandboxAdapterBase):
    def __init__(
        self,
        *,
        api: Any,
        image: str,
        cpu: int,
        idle_ttl: str,
        create_timeout_s: float,
        request_overhead_s: float,
        fallback: Callable[[dict[str, Any]], RemoteSandbox] | None = None,
        max_concurrency: int | None = None,
        provision_command: str | None = None,
        provision_timeout_s: float = 120.0,
        **workspace_options,
    ):
        """Provision via a Baseten API client. At most ``max_concurrency`` leases are open at once and a later
        ``acquire`` queues for a slot. The optional Modal provisioner takes a sandbox only when Baseten fails to
        supply one (a failed create or provision command), never for lack of capacity. ``provision_command`` runs once
        per new sandbox as root, before the workspace is set up."""
        if max_concurrency is not None and max_concurrency < 1:
            raise ValueError("max_concurrency must be positive")
        self._api = api
        self._image = image
        self._cpu = cpu
        self._idle_ttl = idle_ttl
        self._create_timeout = create_timeout_s
        self._request_overhead = request_overhead_s
        self._fallback = fallback
        self._gate = None if max_concurrency is None else asyncio.Semaphore(max_concurrency)
        self._provision_command = provision_command
        self._provision_timeout = provision_timeout_s
        super().__init__(provision=self._open, **workspace_options)

    async def acquire(self, owner_node_id: str, task_spec: dict[str, Any], ttl_s: float) -> SandboxLease:
        if self._gate is None:
            return await super().acquire(owner_node_id, task_spec, ttl_s)
        await self._gate.acquire()
        slot = _Slot(self._gate, asyncio.get_running_loop())
        token = _SLOT.set(slot)
        try:
            return await super().acquire(owner_node_id, task_spec, ttl_s)
        except BaseException:
            slot.release()
            raise
        finally:
            _SLOT.reset(token)

    def _open(self, task_spec: dict[str, Any]) -> RemoteSandbox:
        remote = self._open_remote(task_spec)
        slot = _SLOT.get()
        if slot is None:
            return remote

        def close():
            try:
                remote.close()
            finally:
                slot.release()

        return dataclasses.replace(remote, close=close)

    def _open_remote(self, task_spec: dict[str, Any]) -> RemoteSandbox:
        sandbox = None
        try:
            sandbox = self._api.create_sandbox(
                image=self._image, cpu=self._cpu, idle_ttl=self._idle_ttl, timeout=self._create_timeout
            )
            if self._provision_command:
                process = self._api.run(
                    sandbox,
                    self._provision_command,
                    deadline=self._provision_timeout,
                    timeout=self._provision_timeout + self._request_overhead,
                )
                if process.exit_code != 0:
                    detail = process.stderr[-200:]
                    raise RuntimeError(f"Baseten provision command exited with {process.exit_code}: {detail}")
        except Exception as error:
            if sandbox is not None:
                with contextlib.suppress(Exception):
                    self._api.delete_sandbox(sandbox.name)
            if self._fallback is None:
                raise
            logger.warning(
                "Baseten sandbox unavailable (%s: %s); using the Modal fallback", type(error).__name__, error
            )
            return self._fallback(task_spec)

        def execute(args, timeout):
            process = self._api.run(
                sandbox, shlex.join(args), deadline=timeout, timeout=timeout + self._request_overhead
            )
            if process.exit_code is None:
                raise RuntimeError(f"Baseten process ended with status {process.status!r}")
            return process.exit_code, process.stdout, process.stderr

        return RemoteSandbox("baseten", sandbox.name, execute, lambda: self._api.delete_sandbox(sandbox.name))
