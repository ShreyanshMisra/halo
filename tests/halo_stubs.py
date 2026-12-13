"""A stand-in for the slice of ``halo`` the spec-gate adapters import, so their logic runs where Halo cannot be
installed. Each class keeps the signature the adapters rely on, nothing more."""

from __future__ import annotations

import contextlib
import importlib
import sys
import types
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, NamedTuple

ADAPTER_MODULES = (
    "halo_spec_gate.adapters.halo_sandbox",
    "halo_spec_gate.adapters.python_tasks_env",
    "halo_spec_gate.adapters.rollout_routing",
    "halo_spec_gate.adapters.halo_hook",
)


class SandboxInfraError(RuntimeError):
    pass


@dataclass
class SandboxResult:
    stdout: str = ""
    stderr: str = ""
    returncode: int | None = None
    timed_out: bool = False
    compile_failed: bool = False
    error: str | None = None
    agent_fault: str | None = None


class SandboxSession:
    @staticmethod
    def reject_unsafe_path(path: str) -> None:
        if path in ("", ".", "..") or path.startswith("/") or ".." in path.split("/"):
            raise ValueError(f"unsafe session file path: {path!r}")

    @staticmethod
    def refused_auxiliary_file(files: dict[str, str]) -> SandboxResult | None:
        for name in files:
            try:
                SandboxSession.reject_unsafe_path(name)
            except ValueError:
                return SandboxResult(error=f"unsafe auxiliary file path: {name!r}")
        return None


class SandboxExecutor(ABC):
    isolated = False

    @abstractmethod
    def open_session(self) -> SandboxSession: ...


class Trajectory:
    def __init__(self, **info: Any):
        self.messages: list[Any] = []
        self.info: dict[str, Any] = dict(info)
        self.num_turns = 0


class StepOutcome(NamedTuple):
    trajectory: Any
    reward: float = 0.0
    done: bool = False
    truncated: bool = False
    info: dict = {}


class SweEnvironment:
    """Keeps what ``PythonTaskEnvironment`` reads: its sessions, the sandbox and the grader it was given."""

    def __init__(self, *, sandbox: SandboxExecutor | None = None, test_function=None, system_prompt=None, **kwargs):
        self.sandbox = sandbox
        self.test_function = test_function
        self.system_prompt = system_prompt
        self.kwargs = kwargs
        self.max_turns = kwargs.get("max_turns", 8)
        self._sessions: dict[int, SandboxSession] = {}

    def _finalize_step(self, episode_id, trajectory, reward, done, truncated, info, context):
        """Halo's rule: a turn count past ``max_turns`` closes an open episode truncated."""
        if trajectory.num_turns >= self.max_turns and not done:
            done = truncated = True
        return done, truncated

    def _session_for(self, trajectory: Trajectory) -> SandboxSession:
        episode_id = trajectory.info["episode_id"]
        if episode_id not in self._sessions:
            self._sessions[episode_id] = self.sandbox.open_session()
        return self._sessions[episode_id]

    def _step_single(self, trajectory, action, context=None):
        return StepOutcome(trajectory)

    def rollout_metrics(self, trajectory):
        return {}


class CodeContestsEnvironment(SweEnvironment):
    pass


class RolloutManager:
    """Round-robin as Halo's is: ``_play_leased`` takes the next server for the episode and answers with it."""

    def __init__(self, server_urls: list[str]):
        self.server_urls = server_urls
        self._url_idx = 0

    def _next_url(self, adapter: str | None = None) -> str:
        url = self.server_urls[self._url_idx % len(self.server_urls)]
        self._url_idx += 1
        return url

    async def _play_leased(self, prompt: str, ctx: dict | None, config: Any, adapter: str | None):
        return self._next_url(adapter)


class DistributedAsyncEnvironmentalGRPOTrainer:
    def __init__(self):
        self.logged: list[dict] = []
        self.state = types.SimpleNamespace(global_step=0)

    def log(self, logs, start_time=None):
        self.logged.append(dict(logs))

    def _collect_and_score_rollouts(self, *args, **kwargs):
        return "round"

    def _log_rollout_metrics(self, results, mode, reasoning_tokens):
        self.rolled = (results, mode)


class TurnRow(NamedTuple):
    loss_mask: Any = None


def _module(name: str, **attributes: Any) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    return module


@contextlib.contextmanager
def stubbed_halo(registry: dict[str, Any] | None = None):
    """Install the stub ``halo`` tree and yield ``(registry, import_adapter)``; the adapters import fresh each time."""
    registry = {} if registry is None else registry

    def register_environment(name, factory, override=False):
        registry[name] = factory

    modules = {
        "halo.environments.sandbox.base": _module(
            "halo.environments.sandbox.base",
            SANDBOX_DEFAULT_TIMEOUT=15.0,
            SandboxExecutor=SandboxExecutor,
            SandboxSession=SandboxSession,
        ),
        "halo.environments.sandbox.results": _module(
            "halo.environments.sandbox.results", SandboxInfraError=SandboxInfraError, SandboxResult=SandboxResult
        ),
        "halo.environments.episodes.episode_keys": _module(
            "halo.environments.episodes.episode_keys", CONTEXT_KEY="context"
        ),
        "halo.environments.episodes.messages": _module(
            "halo.environments.episodes.messages", Trajectory=Trajectory, StepOutcome=StepOutcome
        ),
        "halo.environments.registry": _module("halo.environments.registry", register_environment=register_environment),
        "halo.environments.tasks.coding.swe": _module(
            "halo.environments.tasks.coding.swe", SweEnvironment=SweEnvironment
        ),
        "halo.environments.tasks.coding.code_contests": _module(
            "halo.environments.tasks.coding.code_contests", CodeContestsEnvironment=CodeContestsEnvironment
        ),
        "halo.runtime.ranks": _module("halo.runtime.ranks", is_global_main_process=lambda: True),
        "halo.environments.rollouts.ray_actors": _module(
            "halo.environments.rollouts.ray_actors", RolloutManager=RolloutManager
        ),
        "halo.trainers.grpo.environmental.async_rollouts": _module(
            "halo.trainers.grpo.environmental.async_rollouts", RolloutManager=RolloutManager
        ),
        "halo.trainers.grpo.environmental.trainer": _module(
            "halo.trainers.grpo.environmental.trainer",
            DistributedAsyncEnvironmentalGRPOTrainer=DistributedAsyncEnvironmentalGRPOTrainer,
        ),
        "halo.trainers.grpo.environmental.trajectory_tokenize": _module(
            "halo.trainers.grpo.environmental.trajectory_tokenize", TurnRow=TurnRow
        ),
    }
    saved = {name: sys.modules.get(name) for name in (*modules, *ADAPTER_MODULES, "halo")}
    for name in {part for module in modules for part in _packages(module)}:
        sys.modules[name] = _module(name)
    sys.modules.update(modules)
    for name, module in sorted(modules.items()):
        parent, _, child = name.rpartition(".")
        setattr(sys.modules[parent], child, module)
    for name in ADAPTER_MODULES:
        sys.modules.pop(name, None)
    try:
        yield registry, importlib.import_module
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
        for name in [n for n in sys.modules if n.startswith("halo.") and n not in saved]:
            sys.modules.pop(name, None)


def _packages(dotted: str) -> list[str]:
    parts = dotted.split(".")
    return [".".join(parts[:end]) for end in range(1, len(parts))]
