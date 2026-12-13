"""A node-wide tally of the sandboxes a run opened and released, kept in a locked file so every Ray actor adds to one
count and the runner reads the total, a leak being the opened ones never released. Imports nothing of Halo."""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

DEFAULT_COUNTS_PATH = Path("/tmp/spec-gate-sandbox-counts.json")


class SandboxCounts:
    def __init__(self, path: Path = DEFAULT_COUNTS_PATH):
        self._path = path

    def record_open(self, backend: str) -> None:
        with self._locked() as state:
            state["opened"][backend] = state["opened"].get(backend, 0) + 1

    def record_release(self) -> None:
        with self._locked() as state:
            state["released"] += 1

    def record_tool(self, *, failed: bool) -> None:
        with self._locked() as state:
            state["tool_calls"] = state.get("tool_calls", 0) + 1
            state["tool_errors"] = state.get("tool_errors", 0) + int(failed)

    def tool_totals(self) -> tuple[int, int]:
        """The sandbox commands run and the ones that exited non-zero, node-wide."""
        with self._locked() as state:
            return state.get("tool_calls", 0), state.get("tool_errors", 0)

    def reset(self) -> None:
        with self._locked() as state:
            state.update(self._fresh())

    def read(self) -> dict[str, Any]:
        """``opened`` by backend, ``released`` and ``leaked`` (opened less released)."""
        with self._locked() as state:
            opened = dict(state["opened"])
            return {
                "opened": opened,
                "released": state["released"],
                "leaked": sum(opened.values()) - state["released"],
            }

    @staticmethod
    def _fresh() -> dict[str, Any]:
        return {"opened": {}, "released": 0}

    @contextlib.contextmanager
    def _locked(self) -> Iterator[dict[str, Any]]:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self._path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            raw = os.read(descriptor, 1 << 16)
            try:
                state = json.loads(raw) if raw.strip() else self._fresh()
            except ValueError:
                state = self._fresh()
            yield state
            os.lseek(descriptor, 0, os.SEEK_SET)
            os.ftruncate(descriptor, 0)
            os.write(descriptor, json.dumps(state).encode())
        finally:
            os.close(descriptor)
