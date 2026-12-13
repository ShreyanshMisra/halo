"""Halo's ``SandboxExecutor`` over the spec-gate sandbox adapter, so Halo's environments run on Baseten with the Modal
fallback. A session holds one lease for its episode and a node-wide slot, since each Ray actor builds its own adapter
and Baseten caps the organization, not the process."""

from __future__ import annotations

import asyncio
import base64
import fcntl
import logging
import os
import shlex
import threading
import time
from collections.abc import Coroutine
from pathlib import Path
from typing import Any
from uuid import uuid4

from halo.environments.sandbox.base import SANDBOX_DEFAULT_TIMEOUT, SandboxExecutor, SandboxSession
from halo.environments.sandbox.results import SandboxInfraError, SandboxResult
from halo_spec_gate.sandbox_counts import SandboxCounts

logger = logging.getLogger(__name__)

MISSING_FILE_EXIT = 3
MAX_LOGGED_FAILURES = 50
SOURCE_LANGUAGES = ("python", "bash")


class NodeSlots:
    """A counting semaphore across this node's processes: a slot is an ``flock`` its holder's death releases."""

    def __init__(self, directory: Path, count: int, *, acquire_timeout_s: float, poll_s: float = 0.5):
        if count < 1:
            raise ValueError(f"A slot pool needs at least one slot, got {count}.")
        self._directory = directory
        self._count = count
        self._timeout = acquire_timeout_s
        self._poll = poll_s

    def acquire(self) -> int:
        """The descriptor holding a slot; raises ``SandboxInfraError`` when none frees within the timeout."""
        self._directory.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self._timeout
        while True:
            for index in range(self._count):
                descriptor = os.open(self._directory / f"slot-{index}", os.O_CREAT | os.O_RDWR)
                try:
                    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    os.close(descriptor)
                else:
                    return descriptor
            if time.monotonic() >= deadline:
                raise SandboxInfraError(f"no sandbox slot of {self._count} freed within {self._timeout:.0f}s")
            time.sleep(self._poll)

    @staticmethod
    def release(descriptor: int) -> None:
        os.close(descriptor)


class SpecGateSandboxSession(SandboxSession):
    """One workspace for an episode. Its lease opens on the first call, so an episode that never uses a tool holds no
    sandbox."""

    def __init__(self, executor: SpecGateSandboxExecutor):
        self._executor = executor
        self._lease: Any = None
        self._slot: int | None = None

    def run(
        self,
        code: str,
        *,
        stdin: str = "",
        timeout: float = SANDBOX_DEFAULT_TIMEOUT,
        language: str = "python",
        files: dict[str, str] | None = None,
    ) -> SandboxResult:
        if language not in SOURCE_LANGUAGES:
            return SandboxResult(error=f"language {language!r} is not supported; use one of {SOURCE_LANGUAGES}")
        if files and (refused := self.refused_auxiliary_file(files)):
            return refused
        for name, content in (files or {}).items():
            self.write_file(name, content)
        command = code if language == "bash" else f"python3 -c {shlex.quote(code)}"
        if stdin:
            command = f"printf %s {shlex.quote(_encode(stdin))} | base64 -d | ( {command} )"
        output = self._shell(command, timeout)
        return SandboxResult(
            stdout=output["stdout"],
            stderr=output["stderr"],
            returncode=output["exit_code"],
            timed_out=bool(output.get("timed_out")),
        )

    def write_file(self, path: str, content: str) -> None:
        self.reject_unsafe_path(path)
        target = shlex.quote(path)
        command = f'mkdir -p "$(dirname {target})" && printf %s {shlex.quote(_encode(content))} | base64 -d > {target}'
        self._require_success(self._shell(command, SANDBOX_DEFAULT_TIMEOUT), f"write {path}")

    def read_file(self, path: str) -> str | None:
        self.reject_unsafe_path(path)
        target = shlex.quote(path)
        output = self._shell(
            f"if [ -f {target} ]; then cat {target}; else exit {MISSING_FILE_EXIT}; fi",
            SANDBOX_DEFAULT_TIMEOUT,
            expected_exits=(0, MISSING_FILE_EXIT),
        )
        if output["exit_code"] == MISSING_FILE_EXIT:
            return None
        self._require_success(output, f"read {path}")
        return output["stdout"]

    def list_files(self) -> list[str]:
        command = "find . -type f ! -path './.*' ! -path '*/__pycache__/*' | sed 's|^\\./||' | sort"
        output = self._shell(command, SANDBOX_DEFAULT_TIMEOUT)
        self._require_success(output, "list files")
        return output["stdout"].split()

    def checkpoint(self, turn: int):
        return self._executor.call(self._executor.adapter.checkpoint(self._open(), turn))

    def restore_checkpoint(self, snapshot) -> None:
        try:
            if not self._executor.call(self._executor.adapter.restore_checkpoint(self._lease, snapshot)):
                raise SandboxInfraError("pre-turn workspace failed SHA-256 verification")
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        lease, slot, self._lease, self._slot = self._lease, self._slot, None, None
        try:
            if lease is not None:
                self._executor.call(self._executor.adapter.release(lease))
                self._executor.record_release(lease)
        finally:
            if slot is not None:
                NodeSlots.release(slot)

    def _shell(self, command: str, timeout: float, expected_exits: tuple[int, ...] = (0,)) -> dict[str, Any]:
        lease = self._open()
        try:
            output = self._executor.call(self._executor.adapter.run_tool(lease, {"command": command}, timeout))
        except Exception as error:
            raise SandboxInfraError(f"sandbox command failed: {type(error).__name__}: {error}") from error
        self._executor.record_tool(command, output, failed=output["exit_code"] not in expected_exits)
        return output

    def _open(self) -> Any:
        if self._lease is None:
            self._slot = self._executor.slots.acquire()
            try:
                self._lease = self._executor.call(
                    self._executor.adapter.acquire(uuid4().hex, {}, self._executor.lease_ttl_s)
                )
                self._executor.record_open(self._lease)
            except Exception as error:
                NodeSlots.release(self._slot)
                self._slot = None
                raise SandboxInfraError(f"sandbox unavailable: {type(error).__name__}: {error}") from error
        return self._lease

    @staticmethod
    def _require_success(output: dict[str, Any], action: str) -> None:
        if output["exit_code"] != 0:
            raise SandboxInfraError(f"sandbox could not {action}: {output['stderr'][-200:]}")


class SpecGateSandboxExecutor(SandboxExecutor):
    """Sessions over ``adapter`` (a Baseten or Modal sandbox adapter), driven from one private event loop."""

    isolated = True

    def __init__(self, adapter: Any, *, lease_ttl_s: float, slots: NodeSlots, counts: SandboxCounts | None = None):
        self.adapter = adapter
        self.counts = counts
        self.lease_ttl_s = lease_ttl_s
        self.slots = slots
        self._failures_logged = 0
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, daemon=True, name="spec-gate-sandbox").start()

    def open_session(self) -> SandboxSession:
        return SpecGateSandboxSession(self)

    def record_open(self, lease: Any) -> None:
        backend = getattr(lease, "backend", "unknown")
        if self.counts is not None:
            self.counts.record_open(backend)
        logger.info("sandbox opened: backend=%s lease=%s", backend, getattr(lease, "lease_id", "?"))

    def record_release(self, lease: Any) -> None:
        if self.counts is not None:
            self.counts.record_release()
        logger.info(
            "sandbox released: backend=%s lease=%s",
            getattr(lease, "backend", "unknown"),
            getattr(lease, "lease_id", "?"),
        )

    def record_tool(self, command: str, output: dict[str, Any], *, failed: bool) -> None:
        """Counts every command and logs the first failed ones with their exit code and the end of stderr."""
        if self.counts is not None:
            self.counts.record_tool(failed=failed)
        if failed and self._failures_logged < MAX_LOGGED_FAILURES:
            self._failures_logged += 1
            logger.warning(
                "sandbox command failed: exit=%s timed_out=%s command=%r stderr=%r",
                output["exit_code"],
                bool(output.get("timed_out")),
                command[:120],
                str(output.get("stderr", ""))[-200:],
            )

    def call(self, coroutine: Coroutine[Any, Any, Any]) -> Any:
        return asyncio.run_coroutine_threadsafe(coroutine, self._loop).result()

    def close(self) -> None:
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)


def _encode(text: str) -> str:
    return base64.b64encode(text.encode()).decode()
