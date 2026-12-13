"""Halo's SWE environment over the Python source-repair suite: a task seeds its workspace on the first tool call and is
graded by the isolated hidden-test run the benchmark uses."""

from __future__ import annotations

import tempfile
import threading
from pathlib import Path
from typing import Any

from halo.environments.episodes.episode_keys import CONTEXT_KEY
from halo.environments.episodes.messages import Trajectory
from halo.environments.registry import register_environment
from halo.environments.sandbox.base import SandboxSession
from halo.environments.sandbox.results import SandboxInfraError
from halo.environments.tasks.coding.swe import SweEnvironment
from halo_spec_gate.adapters.halo_sandbox import NodeSlots, SpecGateSandboxExecutor
from halo_spec_gate.adapters.sandbox_factory import build_sandbox
from halo_spec_gate.python_task_rows import (
    CONTEXT_FIELDS,
    TASK_SYSTEM_PROMPT,
    grading_command,
    has_passed,
    task_from_context,
    workspace_files,
    write_prepared_rows,
)
from halo_spec_gate.sandbox_counts import SandboxCounts
from halo_spec_gate.spec_gate_config import SpecGateSettings

PYTHON_TASKS_ENVIRONMENT = "python_tasks"
GRADE_TIMEOUT_S = 120.0
# Local disk, not the cache volume TMPDIR names: every actor's flock must see the same lock files.
SLOT_DIRECTORY = Path("/tmp/spec-gate-sandbox-slots")
SLOT_WAIT_S = 1800.0

_executors: dict[str, SpecGateSandboxExecutor] = {}
_executors_lock = threading.Lock()


class PythonTaskEnvironment(SweEnvironment):
    def __init__(self, **kwargs: Any):
        super().__init__(system_prompt=TASK_SYSTEM_PROMPT, test_function=self._passes_hidden_tests, **kwargs)

    def _session_for(self, trajectory: Trajectory) -> SandboxSession:
        fresh = trajectory.info["episode_id"] not in self._sessions
        session = super()._session_for(trajectory)
        if fresh:
            task = task_from_context(trajectory.info.get(CONTEXT_KEY) or {})
            for name, content in workspace_files(task).items():
                session.write_file(name, content)
        return session

    def _passes_hidden_tests(self, trajectory: Trajectory) -> bool:
        """The episode's graded verdict; a sandbox failure raises, which grades the episode invalid, not failed."""
        task = task_from_context(trajectory.info.get(CONTEXT_KEY) or {})
        result = self._session_for(trajectory).run(grading_command(task), language="bash", timeout=GRADE_TIMEOUT_S)
        if result.error:
            raise SandboxInfraError(f"pytest grade lost to the sandbox: {result.error}")
        return has_passed(result.returncode, result.stdout)


def build_task_executor(settings: SpecGateSettings) -> SpecGateSandboxExecutor:
    """The process's one sandbox executor for ``settings``, capped by the node-wide slots every actor shares: the
    Modal app lookup, image build and event-loop thread happen once per Ray actor, not once per environment."""
    key = repr(settings)
    with _executors_lock:
        if key not in _executors:
            options = settings.sandbox if settings.sandbox_backend == "modal" else settings.sandbox.get("baseten", {})
            cap = int(options.get("max_concurrency", 10))
            _executors[key] = SpecGateSandboxExecutor(
                build_sandbox(settings),
                lease_ttl_s=settings.orchestrator.sandbox_ttl_s,
                slots=NodeSlots(SLOT_DIRECTORY, cap, acquire_timeout_s=SLOT_WAIT_S),
                counts=SandboxCounts(),
            )
        return _executors[key]


def register_python_tasks_environment(settings: SpecGateSettings) -> str:
    """Register ``python_tasks`` and return its registry name."""
    register_environment(
        PYTHON_TASKS_ENVIRONMENT,
        lambda config: PythonTaskEnvironment(sandbox=build_task_executor(settings), **config),
        override=True,
    )
    return PYTHON_TASKS_ENVIRONMENT


def prepare_task_datasets(halo_config: dict[str, Any]) -> None:
    """Point each local task JSONL of ``dataset`` at a copy carrying the prompt and context columns, and require the
    config to carry those columns to the environment."""
    if list(halo_config.get("context_fields") or ()) != list(CONTEXT_FIELDS):
        raise ValueError(f"python_tasks needs context_fields: {list(CONTEXT_FIELDS)}.")
    scratch = Path(tempfile.mkdtemp(prefix="spec-gate-tasks-"))
    halo_config["dataset"] = [
        str(write_prepared_rows(Path(path), scratch / f"{index}.jsonl"))
        for index, path in enumerate(halo_config["dataset"])
    ]
