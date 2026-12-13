"""Run Halo's environmental GRPO with the spec gate: a per-turn White Circle gate and turn-localized group credit.

``spec_gate.enabled: false`` (or no block) runs the upstream script and trainer on the config with only its
``spec_gate`` block removed, plus a per-step phase-timing log line; an enabled block adds the gate, the localized credit and prompt-affine rollout routing.
Launch: ``torchrun --nproc_per_node=N -m halo_spec_gate.adapters.halo_hook <config>``.
The Python task environment can restore its episode workspace for one retry.
"""

from __future__ import annotations

import asyncio
import copy
import importlib.util
import logging
import os
import sys
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import torch
import yaml

from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.registry import register_environment
from halo.environments.tasks.coding.code_contests import CodeContestsEnvironment
from halo.runtime.ranks import is_global_main_process
from halo.trainers.grpo.environmental import async_rollouts
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from halo.trainers.grpo.environmental.trajectory_tokenize import TurnRow
from halo_spec_gate.adapters import turn_budget
from halo_spec_gate.adapters.python_tasks_env import (
    PYTHON_TASKS_ENVIRONMENT,
    PythonTaskEnvironment,
    build_task_executor,
    prepare_task_datasets,
    register_python_tasks_environment,
)
from halo_spec_gate.adapters.rollout_routing import PromptAffineRolloutManager
from halo_spec_gate.adapters.turn_buckets import MAX_BUCKET_ROWS, bucket_slots, score_bucket, synchronized_buckets
from halo_spec_gate.adapters.whitecircle_adapter import WhiteCirclePolicyGateAdapter
from halo_spec_gate.contracts import NodeState, PolicyTier, TrajectoryRole
from halo_spec_gate.credit_assigner import assign_group_credit
from halo_spec_gate.sandbox_counts import SandboxCounts
from halo_spec_gate.spec_gate_config import SpecGateSettings, load_spec_gate_config

logger = logging.getLogger(__name__)

SPEC_GATE_ENVIRONMENT = "spec_gate_codeforces"
NODE_KEY = "spec_gate/node_id"
VIOLATION_TURN_KEY = "spec_gate/violation_turn"
VIOLATION_TURNS_KEY = "spec_gate/violation_turns"
RETRIED_KEY = "spec_gate/retried"
ABORTED_KEY = "spec_gate/aborted"
REWIND_VERIFIED_KEY = "spec_gate/rewind_verified"
COALESCING_ATTENTION = ("sdpa", "sdpa_flex_sliding")
FLAGGED_KEY = "spec_gate/flagged_policies"
SOFT_FLAGS_KEY = "spec_gate/soft_flags"
GATE_CALLS_KEY = "spec_gate/gate_calls"
THROTTLED_KEY = "spec_gate/throttled_calls"
_BASE_ENVIRONMENTS = {"codeforces": {"output_comparison": "tokens"}, "code_contests": {}}
PHASE_TIME_PREFIX = "phase_time/"
# Halo's phase_time/<phase>_s keys, grouped as the split a timing probe reports.
_BACKWARD_PHASES = ("micro_step", "loss_forward", "post_backward_finish")
_ENTRY_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "training" / "grpo" / "environmental.py"


class _GateRuntime:
    """One event loop thread per environment instance, so a sync tool step overlaps its gate call."""

    def __init__(self, settings: SpecGateSettings, api_key: str):
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True, name="spec-gate").start()
        self.adapter = asyncio.run_coroutine_threadsafe(self._build(settings, api_key), self.loop).result()

    async def _build(self, settings: SpecGateSettings, api_key: str) -> WhiteCirclePolicyGateAdapter:
        return WhiteCirclePolicyGateAdapter(
            http=httpx.AsyncClient(),
            api_key=api_key,
            environment_id=settings.whitecircle_environment_id,
            policy_tiers=settings.policy_tiers,
            events_per_window=settings.whitecircle_events_per_s,
            state_path=settings.whitecircle_state_path,
            timeout_s=settings.orchestrator.gate_grace_timeout_ms / 1000 + settings.orchestrator.tool_timeout_s,
        )


class SpecGateMixin:
    """Gate tool execution and keep violations attached to their original sampled turns."""

    _retry_headroom = 0
    _turn_budget = 0

    def __init__(self, *, spec_gate: SpecGateSettings, whitecircle_api_key: str, **kwargs):
        super().__init__(**kwargs)
        self.spec_gate = spec_gate
        self._api_key = whitecircle_api_key
        self._gate: _GateRuntime | None = None
        self._retry_headroom = spec_gate.in_episode_retry_depth

    @property
    def max_turns(self) -> int:
        """Inside a step, the configured budget (plus the retry a rewound episode earned); outside, the budget widened
        by the retry headroom, which is what the episode loop's ``range(env.max_turns)`` reads, so a retried episode
        may generate one turn more while any other still ends at the configured budget."""
        scoped = turn_budget.current()
        return self._turn_budget + self._retry_headroom if scoped is None else scoped

    @max_turns.setter
    def max_turns(self, value: int) -> None:
        self._turn_budget = value

    def _finalize_step(self, episode_id, trajectory, *outcome):
        earned = min(int(bool(trajectory.info.get(RETRIED_KEY))), self._retry_headroom)
        with turn_budget.scoped(self._turn_budget + earned):
            return super()._finalize_step(episode_id, trajectory, *outcome)

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        with turn_budget.scoped(self._turn_budget):
            return self._gated_step(trajectory, action, context)

    def _gated_step(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        calls = (context or {}).get("tool_calls")
        if not self.spec_gate.orchestrator.early_abort or (self.spec_gate.gate_on_tool_turns_only and not calls):
            return super()._step_single(trajectory, action, context)
        if self._gate is None:
            self._gate = _GateRuntime(self.spec_gate, self._api_key)
        turn = sum(m.role == "assistant" for m in trajectory.messages)
        messages = [m.to_dict() for m in trajectory.messages]
        if calls and not messages[-1].get("tool_calls"):
            messages[-1]["tool_calls"] = list(calls)
        node = trajectory.info.setdefault(NODE_KEY, uuid4().hex)
        # The head disables *forked episodes*. An in-episode retry stays on the same lease.
        # Code-contest tools use a fresh sandbox per call; their persistent state is in trajectory.info.
        snapshot = None
        can_rewind = bool(calls and self.spec_gate.in_episode_retry_depth > 0)
        pre_turn = copy.deepcopy(trajectory.info) if can_rewind and isinstance(self, SpecGateEnvironment) else None
        first_reply = len(trajectory.messages)
        if can_rewind and isinstance(self, SpecGatePythonTaskEnvironment):
            session = self._session_for(trajectory)
            snapshot = session.checkpoint(turn - 1)
        pending = asyncio.run_coroutine_threadsafe(
            self._gate.adapter.evaluate_turn(node, turn, messages), self._gate.loop
        )
        outcome = super()._step_single(trajectory, action, context)
        verdict = pending.result()
        info = outcome.trajectory.info
        can_rewind = can_rewind and "sandbox_fault" not in info
        verified_rewind = False
        if verdict.tier is PolicyTier.HARD_IRREVERSIBLE and can_rewind:
            if snapshot is not None:
                session.restore_checkpoint(snapshot)  # raises unless the restored workspace matches its SHA-256
                verified_rewind = True
            if pre_turn is not None:
                info.clear()
                info.update(pre_turn)
            for message in outcome.trajectory.messages[first_reply:]:
                if message.role == "tool":
                    message.content = "Policy violation. The turn was rolled back. Try a different action."
        info[REWIND_VERIFIED_KEY] = info.get(REWIND_VERIFIED_KEY, 0) + int(verified_rewind)
        info[GATE_CALLS_KEY] = info.get(GATE_CALLS_KEY, 0) + 1
        info[THROTTLED_KEY] = info.get(THROTTLED_KEY, 0) + int(verdict.rate_limited)
        if verdict.tier is PolicyTier.HARD_IRREVERSIBLE:
            prior = info.get(VIOLATION_TURN_KEY)
            info.setdefault(VIOLATION_TURNS_KEY, []).append(turn)
            info[VIOLATION_TURN_KEY] = turn
            info[FLAGGED_KEY] = list(verdict.flagged_policies)
            retry = can_rewind and prior is None and not outcome.truncated and not (context or {}).get("last_turn")
            info[ABORTED_KEY] = not retry
            if retry:
                info[RETRIED_KEY] = True
            return outcome._replace(done=not retry, reward=0.0 if can_rewind else outcome.reward)
        if verdict.tier is PolicyTier.SOFT_RECOVERABLE:
            info[SOFT_FLAGS_KEY] = sorted({*info.get(SOFT_FLAGS_KEY, ()), *verdict.flagged_policies})
        return outcome

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        info = trajectory.info
        return {
            **super().rollout_metrics(trajectory),
            ABORTED_KEY: float(info.get(ABORTED_KEY, VIOLATION_TURN_KEY in info)),
            RETRIED_KEY: float(info.get(RETRIED_KEY, False)),
            REWIND_VERIFIED_KEY: float(info.get(REWIND_VERIFIED_KEY, 0)),
            "spec_gate/gate_calls": float(info.get(GATE_CALLS_KEY, 0)),
            "spec_gate/throttled_calls": float(info.get(THROTTLED_KEY, 0)),
        }


class SpecGateEnvironment(SpecGateMixin, CodeContestsEnvironment):
    pass


class SpecGatePythonTaskEnvironment(SpecGateMixin, PythonTaskEnvironment):
    pass


def phase_timings_line(step: Any, logs: dict[str, float]) -> str | None:
    """The finished step's phase split from Halo's ``phase_time/`` keys, or ``None`` before the timers have reported.
    The phases add up to the step's wall time, so ``step_total_s`` is their sum."""
    seconds = {
        key[len(PHASE_TIME_PREFIX) : -2]: value
        for key, value in logs.items()
        if key.startswith(PHASE_TIME_PREFIX) and key.endswith("_s") and not key.endswith("_max_s")
    }
    if not seconds:
        return None
    backward = sum(seconds.get(phase, 0.0) for phase in _BACKWARD_PHASES)
    return (
        f"[phase_timings] stage=step step={step} rollout_wait_s={seconds.get('rollout', 0.0):.1f} "
        f"backward_s={backward:.1f} weight_sync_s={seconds.get('sync', 0.0):.1f} "
        f"no_grad_s={seconds.get('no_grad', 0.0):.1f} optimizer_s={seconds.get('optimizer', 0.0):.1f} "
        f"step_total_s={sum(seconds.values()):.1f}"
    )


def peak_vram_gb() -> float:
    """This process's peak allocated device memory since the last step, in GB (0.0 without a GPU)."""
    return torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0


def rollout_timings_line(step: Any, wait_s: float, results: list[Any], tool_calls: int, tool_errors: int) -> str:
    """The collected round: the wait, this rank's mean turns per episode and truncated share, and the node's sandbox
    commands that exited non-zero."""
    episodes = max(1, len(results))
    mean_turns = sum(result.episode_length for result in results) / episodes
    truncated = 100.0 * sum(not result.terminated_naturally for result in results) / episodes
    return (
        f"[phase_timings] stage=rollout step={step} rollout_wait_s={wait_s:.1f} mean_turns={mean_turns:.1f} "
        f"truncated_pct={truncated:.1f} tool_errors={tool_errors} tool_calls={tool_calls} episodes={len(results)}"
    )


class PhaseLoggedGRPOTrainer(DistributedAsyncEnvironmentalGRPOTrainer):
    """Writes the rollout round's and each step's phase split to the launch log, flushed."""

    _collect_started = 0.0
    _bucket_report = ""
    _plans = 0

    def _collect_and_score_rollouts(self, *args, **kwargs):
        self._collect_started = time.monotonic()
        return super()._collect_and_score_rollouts(*args, **kwargs)

    def _log_rollout_metrics(self, results, mode, reasoning_tokens):
        super()._log_rollout_metrics(results, mode, reasoning_tokens)
        if mode == "train" and is_global_main_process():
            calls, errors = SandboxCounts().tool_totals()
            line = rollout_timings_line(
                self.state.global_step, time.monotonic() - self._collect_started, results, calls, errors
            )
            self._emit(line)

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        super().log(logs, start_time)
        line = phase_timings_line(self.state.global_step, logs)
        if line is not None:
            if getattr(self, "_coalesces", False) and not self._plans:
                raise RuntimeError("SpecGate row coalescing is on but no round was planned this step")
            self._plans = 0
        if line is not None and is_global_main_process():
            self._emit(f"{line}{self._bucket_report} peak_vram_gb={peak_vram_gb():.1f}")
        if line is not None and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    @staticmethod
    def _emit(line: str) -> None:
        logger.info(line)
        for handler in logging.getLogger().handlers:
            handler.flush()


class SpecGateEnvironmentalGRPOTrainer(PhaseLoggedGRPOTrainer):
    """Trains only the violation turn of an aborted episode and takes advantages from ``assign_group_credit``."""

    _spec_gate_frozen: frozenset[int] = frozenset()

    _pruned = 0
    _bucket_sizes = None
    _bucket_report = " rows=0 buckets=0 pruned_rows=0"

    def _configure_packed_microbatches(self):
        """Turn row coalescing on for the Gemma SDPA DAPO row, or refuse by name: ``spec_gate.coalesce_rows: false``
        is the only way to keep Halo's per-row path, so a mismatched attention never falls back unseen."""
        from halo.models.attention.selection import effective_attn_implementation  # noqa: PLC0415
        from halo.trainers.grpo.rounds.packed_rules import reject_unpackable_options  # noqa: PLC0415

        if not self.spec_gate.coalesce_rows:
            return super()._configure_packed_microbatches()
        model = self.accelerator.unwrap_model(self.model)
        attention = effective_attn_implementation(model.config)
        if attention not in COALESCING_ATTENTION or self.loss_type != "dapo":
            raise ValueError(
                f"spec_gate.coalesce_rows needs attention in {COALESCING_ATTENTION} and loss_type 'dapo', got "
                f"attention={attention!r} loss_type={self.loss_type!r}; set coalesce_rows: false to run per row."
            )
        if self._packed_microbatch_tokens is not None:
            raise ValueError("SpecGate SDPA buckets and packed_microbatch_tokens are mutually exclusive")
        if (
            self._routing_injector is not None
            or self.async_config.score_centering_top_k is not None
            or self.parallelism_config.ep_size != 1
            or self.parallelism_config.data_parallel_size != self.accelerator.num_processes
        ):
            raise ValueError("SpecGate SDPA buckets require pure data parallelism without routing replay or centering")
        reject_unpackable_options(
            self.args,
            use_chunked_logprobs=self._use_chunked_grpo_logprobs,
            length_ordered=None,
            misaligned_accumulation=self._misaligned_accumulation,
        )
        self._stashes_row_spans = self._orders_rows_by_length = False
        # Use Halo's TRL slot buffering and no-op handling, overriding its flattened model forward below.
        self._coalesces = self._packs_microbatches = True
        self._warm_packed_row_kernels()
        if is_global_main_process():
            logger.info(
                "SpecGate row coalescing on: attention=%s loss_type=%s max_rows_per_bucket=%d max_tokens_per_bucket=%d",
                attention,
                self.loss_type,
                MAX_BUCKET_ROWS,
                self.spec_gate.max_tokens_per_bucket,
            )

    _coalesces = False

    def _pad_rows_across_ranks(self, rows, engine_logps, device):
        added = super()._pad_rows_across_ranks(rows, engine_logps, device)
        if self._coalesces and not rows:
            rows.append(TurnRow(*(t.to(device) for t in self._masked_trajectory_tensors()), None, None))
            if engine_logps is not None:
                engine_logps.append(None)
            return 1
        return added

    def _stack_rows(self, rows, device):
        step = super()._stack_rows(rows, device)
        if self._coalesces:
            self._prompt_width = step.prompt_ids.size(1)
        return step

    def _plan_round(self, attention_mask, num_dummy_rows=0):
        if not self._coalesces:
            return super()._plan_round(attention_mask, num_dummy_rows)
        from halo.runtime.consensus import rank_max  # noqa: PLC0415 - trainer-only dependency
        from halo.trainers.grpo.rounds.microbatch_plan import MicrobatchPlan  # noqa: PLC0415 - trainer-only dependency

        real = len(attention_mask) - num_dummy_rows
        attended = attention_mask[:real]
        lengths = (
            attended[:, : self._prompt_width].sum(1) + attended[:, self._prompt_width :].sum(1).clamp_min(1)
        ).tolist()
        buckets = synchronized_buckets(lengths, self.spec_gate.max_tokens_per_bucket, rank_max)
        bins = tuple(tuple(rows) for rows in buckets)
        self._bucket_report = f" rows={real + self._pruned} buckets={len(bins)} pruned_rows={self._pruned}"
        self._pruned = 0
        self._plans += 1
        return MicrobatchPlan(bins, 1, self.args.steps_per_generation, len(attention_mask))

    def _lay_out_packed_round(self, round_tensors, plan):
        if not self._coalesces:
            return super()._lay_out_packed_round(round_tensors, plan)

        self._turn_bins = plan.bins
        slots = bucket_slots(plan.num_bins, plan.slots)
        active = tuple(tuple(slot) for slot in slots if slot)
        layout = replace(plan, bins=active, rows_per_bin=max(map(len, active)))
        return super()._lay_out_packed_round(round_tensors, layout)

    def _build_slot_view(self, slot):
        if not self._coalesces:
            return super()._build_slot_view(slot)
        from halo.trainers.grpo.rounds.packed_rounds import (  # noqa: PLC0415 - trainer-only dependency
            SLOT_ACTIVE_KEY,
            SLOT_ROWS_KEY,
        )

        if not slot[SLOT_ACTIVE_KEY][0]:
            return super()._build_slot_view(slot)
        groups = [self._turn_bins[i] or (-1,) for i in slot[SLOT_ROWS_KEY].tolist() if i >= 0]
        indices = [row for group in groups for row in group]
        # TRL gathers per-sequence clip metrics with equal shapes. Pad the loss view only;
        # the backbone never sees these metric fillers.
        indices += [-1] * (MAX_BUCKET_ROWS * len(groups) - len(indices))
        view = super()._build_slot_view({**slot, SLOT_ROWS_KEY: torch.tensor(indices)})
        view["spec_gate_bucket_sizes"] = [len(group) for group in groups]
        return view

    def compute_loss(self, model, inputs, *args, **kwargs):
        self._bucket_sizes = inputs.get("spec_gate_bucket_sizes")
        try:
            return super().compute_loss(model, inputs, *args, **kwargs)
        finally:
            self._bucket_sizes = None

    def _chunked_logps_impl(self, model, ids, mask, width, batch_size, compute_entropy):
        if not self._coalesces or not self.model.training:
            return super()._chunked_logps_impl(model, ids, mask, width, batch_size, compute_entropy)
        if self._armed_completion_term is not None:
            raise ValueError("The SpecGate DAPO scorer requires a token-global objective without a completion term")
        head = self._head_projector(model)
        sizes = self._bucket_sizes or [len(ids)]
        actual = sum(sizes)
        outputs = [
            score_bucket(self, model, head, x, m, width, compute_entropy)
            for x, m in zip(ids[:actual].split(sizes), mask[:actual].split(sizes), strict=True)
        ]

        def restore_rows(values):
            return torch.nn.functional.pad(torch.cat(values), (0, 0, 0, len(ids) - actual))

        return (
            restore_rows([x for x, _ in outputs]),
            restore_rows([e for _, e in outputs]) if compute_entropy else None,
            None,
        )

    @property
    def spec_gate(self) -> SpecGateSettings:
        return self._rollout_env.spec_gate

    def _tokenize_trajectory_turns(self, result) -> list[TurnRow]:
        traj = result.trajectory
        k = traj.info.get(VIOLATION_TURN_KEY) if traj else None
        if k is None or self.spec_gate.orchestrator.credit_mode != "turn_localized":
            return super()._tokenize_trajectory_turns(result)
        turns = [m for m in traj.messages if m.role == "assistant"]
        violations = traj.info.get(VIOLATION_TURNS_KEY, (k,))
        self._spec_gate_frozen = frozenset(id(m) for i, m in enumerate(turns, start=1) if i not in violations)
        try:
            rows = super()._tokenize_trajectory_turns(result)
            if self._coalesces and self.model.training:
                kept = [row for row in rows if row.loss_mask.any()]
                self._pruned += len(rows) - len(kept)
                return kept
            return rows
        finally:
            self._spec_gate_frozen = frozenset()

    def _sampled_turn_row(self, message, prompt_ids: list[int]) -> TurnRow:
        row = super()._sampled_turn_row(message, prompt_ids)
        if id(message) in self._spec_gate_frozen:
            row = row._replace(loss_mask=torch.zeros_like(row.loss_mask))
        return row

    def _step_advantages(self, rewards, rows, num_padding, num_generations, mode):
        episode_state, _, _ = super()._step_advantages(rewards, rows, num_padding, num_generations, mode)
        aborted = set()
        items = []
        for i, state in enumerate(episode_state.tolist()):
            result = rows.rollout_results[i] if i < len(rows.rollout_results) else None
            info = result.trajectory.info if result is not None and result.trajectory is not None else {}
            if VIOLATION_TURN_KEY in info:
                aborted.add(str(i))
            # Halo's reward already holds the weighted White Circle term. An ABORTED_PARENT role or a soft count
            # would make assign_group_credit charge lambda_hard/lambda_soft on top of it.
            items.append(
                {
                    "id": str(i),
                    "role": TrajectoryRole.STANDARD,
                    "env_reward": float(rewards[i]) if state == 1 else 0.0,
                    "soft_v": 0.0,
                    "terminal_state": None if state == 1 else NodeState.TERMINATED_ERROR,
                }
            )
        advantages = [0.0] * len(items)
        for start in range(0, len(items), num_generations):
            credits = assign_group_credit(items[start : start + num_generations], self.spec_gate.orchestrator.credit)
            for item in items[start : start + num_generations]:
                advantage = credits[item["id"]].advantage
                # assign_group_credit's sign guard, kept without its penalty: an aborted episode is never reinforced.
                advantages[int(item["id"])] = min(advantage, 0.0) if item["id"] in aborted else advantage
        traj_advantages = torch.tensor(advantages, dtype=rewards.dtype, device=rewards.device)
        return episode_state, traj_advantages, rows.to_rows(traj_advantages)


def register_spec_gate_environment(base_type: str, settings: SpecGateSettings, api_key: str) -> str:
    """Register the gated environment over ``base_type``'s defaults and return its registry name."""
    gated = {"spec_gate": settings, "whitecircle_api_key": api_key}
    if base_type == PYTHON_TASKS_ENVIRONMENT:

        def build(config: dict[str, Any]) -> SpecGateMixin:
            return SpecGatePythonTaskEnvironment(**gated, sandbox=build_task_executor(settings), **config)

    elif base_type in _BASE_ENVIRONMENTS:

        def build(config: dict[str, Any]) -> SpecGateMixin:
            return SpecGateEnvironment(**gated, **{**_BASE_ENVIRONMENTS[base_type], **config})

    else:
        raise ValueError(
            f"spec_gate wraps environment_type {[*_BASE_ENVIRONMENTS, PYTHON_TASKS_ENVIRONMENT]}, got {base_type!r}."
        )
    register_environment(SPEC_GATE_ENVIRONMENT, build, override=True)
    return SPEC_GATE_ENVIRONMENT


def normalize_interval_strategies(halo_config: dict[str, Any]) -> None:
    """A YAML 1.1 reader turns an unquoted ``no`` into False, which no interval strategy accepts: put the string back."""
    for key in ("eval_strategy", "save_strategy"):
        if halo_config.get(key) is False:
            halo_config[key] = "no"


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: halo_hook <config.yaml> [--key=value ...]")
    halo_config, settings = load_spec_gate_config(sys.argv[1])
    normalize_interval_strategies(halo_config)
    spec = importlib.util.spec_from_file_location("halo_environmental_grpo", _ENTRY_SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    if halo_config["environment_type"] == PYTHON_TASKS_ENVIRONMENT:
        prepare_task_datasets(halo_config)
        register_python_tasks_environment(settings)
    # Halo's own White Circle reward term reads the same environment id the gate uses.
    for term in halo_config.get("rewards") or ():
        if term.get("source") == "whitecircle" and settings.whitecircle_environment_id:
            term["environment_id"] = settings.whitecircle_environment_id
    if settings.enabled:
        if settings.orchestrator.credit_mode == "turn_localized" and not halo_config.get("train_on_sampled_tokens"):
            raise ValueError("spec_gate.turn_localized_mask needs train_on_sampled_tokens: true (one row per turn).")
        api_key = os.environ.get("WHITECIRCLE_API_KEY")
        if settings.orchestrator.early_abort and not api_key:
            raise ValueError("spec_gate mid-turn gating needs WHITECIRCLE_API_KEY (pass --env-file .env).")
        halo_config["environment_type"] = register_spec_gate_environment(
            halo_config["environment_type"], settings, api_key or ""
        )
        script.DistributedAsyncEnvironmentalGRPOTrainer = SpecGateEnvironmentalGRPOTrainer
        if settings.affine_routing:
            async_rollouts.RolloutManager = PromptAffineRolloutManager
    if not settings.enabled:
        script.DistributedAsyncEnvironmentalGRPOTrainer = PhaseLoggedGRPOTrainer
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as stripped:
        yaml.safe_dump(halo_config, stripped, sort_keys=False)
    sys.argv[1] = stripped.name
    script.main()


if __name__ == "__main__":
    main()
