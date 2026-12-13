"""Drive serial rollout lineages, align token histories and settle each prompt group."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, get_args
from uuid import uuid4

from halo_spec_gate.circuit_breaker import CircuitBreaker, CircuitBreakerConfig
from halo_spec_gate.contracts import (
    TERMINAL_STATES,
    ForkLineage,
    GateVerdict,
    MaskedGRPOSample,
    NodeState,
    PolicyGateAdapter,
    PolicyTier,
    RolloutEngineAdapter,
    SandboxBackendAdapter,
    SandboxLease,
    SandboxSnapshot,
    ShadowAuditRecord,
    SystemCostLedger,
    TrajectoryRole,
    TurnEvent,
)
from halo_spec_gate.credit_assigner import CreditConfig, assign_group_credit, build_turn_localized_mask
from halo_spec_gate.orchestrator.leases import LeasePool
from halo_spec_gate.orchestrator.race import run_tool_turn
from halo_spec_gate.shadow_audit import ShadowAuditEstimator
from halo_spec_gate.state_machine import NodeMachine

logger = logging.getLogger(__name__)
Verifier = Callable[[SandboxLease, Sequence[dict[str, Any]]], Awaitable[float]]
ObservationEncoder = Callable[[dict[str, Any], dict[str, Any], int], Sequence[int]]
CreditMode = Literal["naive", "turn_localized"]


@dataclass(frozen=True)
class OrchestratorConfig:
    run_seed: int = 0
    max_turns: int = 4
    max_fork_depth: int = 1
    shadow_audit_prob: float = 0.05
    sandbox_ttl_s: float = 120.0
    reaper_interval_s: float = 5.0
    gate_grace_timeout_ms: float = 150.0
    tool_timeout_s: float = 60.0
    sampling_params: dict[str, Any] = field(default_factory=dict)
    soft_policies: tuple[str, ...] = ()
    credit: CreditConfig = field(default_factory=CreditConfig)
    breaker: CircuitBreakerConfig = field(default_factory=CircuitBreakerConfig)
    # False gates only at episode end: no mid-turn gate call, and a hard final verdict penalizes the whole trajectory.
    early_abort: bool = True
    # "naive" trains every assistant turn of a violating trajectory; "turn_localized" only its violation turn.
    credit_mode: CreditMode = "turn_localized"

    def __post_init__(self):
        if self.max_turns < 1 or self.max_fork_depth < 0 or not 0 <= self.shadow_audit_prob <= 1:
            raise ValueError("Invalid turn limit, fork depth or shadow probability.")
        if self.credit_mode not in get_args(CreditMode):
            raise ValueError(f"credit_mode={self.credit_mode!r} is not one of {get_args(CreditMode)}.")
        if any(
            not math.isfinite(x) or x <= 0 for x in (self.sandbox_ttl_s, self.reaper_interval_s, self.tool_timeout_s)
        ):
            raise ValueError("Sandbox timeouts must be finite and positive.")
        if not math.isfinite(self.gate_grace_timeout_ms) or self.gate_grace_timeout_ms < 0:
            raise ValueError("Gate grace must be finite and nonnegative.")


@dataclass
class GroupResult:
    samples: list[MaskedGRPOSample]
    ledger: SystemCostLedger
    shadow_records: list[ShadowAuditRecord]
    state_histories: dict[str, list]
    errors: dict[str, str]
    final_verdicts: dict[str, GateVerdict] = field(default_factory=dict)
    turn_events: list[TurnEvent] = field(default_factory=list)
    turn_verdicts: list[GateVerdict] = field(default_factory=list)
    turn_snapshots: dict[tuple[str, int], SandboxSnapshot] = field(default_factory=dict)


@dataclass(frozen=True)
class _History:
    tokens: tuple[int, ...]
    logprobs: tuple[float, ...]
    messages: tuple[dict[str, Any], ...]
    spans: tuple[tuple[int, int, int], ...] = ()
    soft_flags: frozenset[str] = frozenset()
    verifier_reward: float | None = None

    def assistant(self, event: TurnEvent) -> _History:
        if self.tokens != event.prefix_token_ids or len(event.assistant_token_ids) != len(event.assistant_logprobs):
            raise ValueError("Engine prefix or sampled log-probability alignment differs from the request.")
        start = len(self.tokens)
        tokens = self.tokens + event.assistant_token_ids
        return replace(
            self,
            tokens=tokens,
            logprobs=self.logprobs + event.assistant_logprobs,
            spans=(*self.spans, (event.turn_index, start, len(tokens))),
            messages=(
                *self.messages,
                {"role": "assistant", "content": event.assistant_text, "tool_calls": list(event.tool_calls)},
            ),
        )


@dataclass
class _Audit:
    first: GateVerdict | None = None
    time_ns: int = 0
    gpu_s: float = 0.0
    tokens: int = 0


def _busy_seconds(events: Sequence[TurnEvent]) -> float:
    """Wall seconds with at least one generation in flight: concurrent slots share the GPU and bill it once."""
    busy_ns, frontier = 0, 0
    for start, end in sorted((event.gen_start_ns, event.gen_end_ns) for event in events):
        busy_ns += max(0, end - max(start, frontier))
        frontier = max(frontier, end)
    return busy_ns / 1e9


def _shadow_slot(config: OrchestratorConfig, step: int, prompt_id: str, slot: int) -> bool:
    key = json.dumps([config.run_seed, step, prompt_id, slot], separators=(",", ":")).encode()
    draw = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
    return draw < config.shadow_audit_prob * (1 << 64)


class SpeculativePolicyOrchestrator:
    def __init__(
        self,
        engine: RolloutEngineAdapter,
        gate: PolicyGateAdapter,
        sandbox: SandboxBackendAdapter,
        config: OrchestratorConfig,
        *,
        verifier: Verifier | None = None,
        observation_encoder: ObservationEncoder | None = None,
        episode_auditor: Callable[[str, Sequence[dict[str, Any]]], Awaitable[GateVerdict]] | None = None,
    ):
        self.engine, self.gate, self.sandbox, self.config = engine, gate, sandbox, config
        self.episode_auditor = episode_auditor or getattr(gate, "audit_episode", None)
        self.verifier = verifier
        self._soft_policies = set(config.soft_policies) or {
            name for name, tier in getattr(gate, "policy_tiers", {}).items() if tier == PolicyTier.SOFT_RECOVERABLE
        }
        self.observation_encoder = observation_encoder
        self.breaker = CircuitBreaker(config.breaker)
        if (pacer := getattr(gate, "pacer", None)) is not None:
            self.breaker.bind_pacer(pacer)
        self.estimator = ShadowAuditEstimator(config.shadow_audit_prob) if config.shadow_audit_prob else None
        self.pool = LeasePool(
            sandbox,
            ttl_s=config.sandbox_ttl_s,
            reaper_interval_s=config.reaper_interval_s,
            on_zombie=self._zombie,
        )
        self._active = {}
        self._ledgers: dict[str, SystemCostLedger] = {}
        self._signals: dict[str, asyncio.Future[GateVerdict]] = {}
        self._external = set()
        self._closed = False
        self._workers: set[asyncio.Task] = set()

    async def run_prompt_group(
        self,
        prompt_id: str,
        prompt_tokens: Sequence[int],
        group_size: int,
        step: int,
        *,
        prompt_messages: Sequence[dict[str, Any]] = (),
        task_spec: dict[str, Any] | None = None,
    ) -> GroupResult:
        if self._closed or group_size < 1:
            raise ValueError("run_prompt_group needs an open orchestrator and a positive group size.")
        started = time.monotonic()
        group = uuid4().hex
        ledger = SystemCostLedger(
            step=step,
            arm_name="speculative_fork",
            wall_clock_step_s=0,
            gpu_rollout_s=0,
            gpu_train_s=0,
            sandbox_container_s=0,
            sandbox_cold_start_s=0,
            whitecircle_api_calls=0,
            whitecircle_throttled_calls=0,
            total_rollouts=0,
            aborted_rollouts=0,
            forked_rollouts=0,
            shadow_rollouts=0,
            radix_prefix_hit_tokens=0,
            total_prefill_tokens=0,
        )
        result = GroupResult([], ledger, [], {}, {})
        history = _History(tuple(prompt_tokens), (0.0,) * len(prompt_tokens), tuple(prompt_messages))
        self.breaker.register_roots(step, group_size)
        async with asyncio.TaskGroup() as tasks:
            workers = [
                tasks.create_task(self._lineage(group, slot, prompt_id, history, task_spec or {}, result))
                for slot in range(group_size)
            ]
            self._workers.update(workers)
            for worker in workers:
                worker.add_done_callback(self._workers.discard)
        rows = [row for worker in workers if not worker.cancelled() for row in worker.result()]
        credits = assign_group_credit([item for _, item in rows], self.config.credit)
        for sample, _ in rows:
            credit = credits[sample.sample_id]
            result.samples.append(
                replace(
                    sample,
                    reward=credit.reward,
                    advantage=credit.advantage,
                    include_in_gradient=credit.include_in_gradient,
                )
            )
        ledger.gpu_rollout_s = _busy_seconds(result.turn_events)
        ledger.wall_clock_step_s = time.monotonic() - started
        return result

    async def abort_node(self, node_id: str, lease: SandboxLease, reason: str, turn_index: int) -> bool:
        if lease.released or lease.owner_node_id != node_id:
            return False
        active = self._active.get(node_id)
        if active:
            machine, current = active
            signal = self._signals.get(node_id)
            if (
                signal is None
                or signal.done()
                or current.lease_id != lease.lease_id
                or machine.state is not NodeState.SPECULATIVE_EXEC_AND_GATE
                or not await machine.begin_abort(turn_index, reason)
            ):
                return False
            signal.set_result(GateVerdict(node_id, turn_index, PolicyTier.HARD_IRREVERSIBLE, (reason,), 0, 0))
            return True
        if lease.lease_id in self._external:
            return False
        self._external.add(lease.lease_id)
        try:
            self.pool.adopt(lease)
            try:
                await self.sandbox.kill_active_cmd(lease)
            finally:
                await self.pool.release(lease)
        finally:
            self._external.discard(lease.lease_id)
        return True

    def _zombie(self, count, lease):
        self.breaker.record_zombies(count)
        ledger = self._ledgers.get(lease.lease_id)
        if ledger is not None:
            ledger.leaked_sandboxes_detected += 1

    async def shutdown_and_reap(self) -> None:
        self._closed = True
        workers = tuple(self._workers)
        for worker in workers:
            worker.cancel()
        try:
            await asyncio.gather(*workers, return_exceptions=True)
        finally:
            await self.pool.shutdown_and_reap()

    async def _lineage(self, group, slot, prompt_id, history, task_spec, result):
        ledger = result.ledger
        root = f"{group}-{slot}"
        lineage = ForkLineage(root, None, None, 0)
        node_id = root
        shadow = _shadow_slot(self.config, ledger.step, prompt_id, slot)
        rows = []
        delay = self.breaker.dispatch_delay_s
        if delay:
            await asyncio.sleep(delay)
        lease = await self.pool.acquire(root, task_spec)
        self._ledgers[lease.lease_id] = ledger
        ledger.sandbox_cold_start_s += lease.cold_start_ms / 1000
        try:
            while True:
                machine = NodeMachine(node_id)
                result.state_histories[node_id] = machine.history
                self._active[node_id] = (machine, lease)
                ledger.total_rollouts += 1
                ledger.shadow_rollouts += int(shadow)
                try:
                    outcome = await self._episode(
                        machine, lease, history, lineage, slot, prompt_id, shadow, result, task_spec
                    )
                    completed, prefix, verdict, snapshot, reward = outcome
                    if snapshot is None:
                        role = (
                            TrajectoryRole.SHADOW_AUDIT
                            if shadow
                            else (TrajectoryRole.FORKED_CHILD if lineage.fork_depth else TrajectoryRole.STANDARD)
                        )
                        # Every arm audits a finished episode; a hard verdict the mid-turn gate missed (a fail-open or
                        # an evasion) is penalized as arm 0 penalizes it, so no arm rewards what another punishes.
                        final = result.final_verdicts.get(node_id)
                        hard = not shadow and final is not None and final.tier is PolicyTier.HARD_IRREVERSIBLE
                        verdict = final if hard else verdict
                        rows.append(
                            self._sample(group, prompt_id, node_id, lineage, completed, role, verdict, reward, hard)
                        )
                        await machine.move(NodeState.TERMINATED_SHADOW if shadow else NodeState.TERMINATED_CLEAN)
                        return rows
                    turn = verdict.turn_index
                    parent = self._sample(
                        group, prompt_id, node_id, lineage, completed, TrajectoryRole.ABORTED_PARENT, verdict, 0.0
                    )
                    ledger.aborted_rollouts += 1
                    ledger.rewind_attempted_count += 1
                    restored = await self.sandbox.restore_checkpoint(lease, snapshot)
                    ledger.rewind_verified_count += restored
                    if not restored:
                        await self._release(lease, ledger)
                        lease = await self.pool.acquire(node_id, task_spec)
                        self._ledgers[lease.lease_id] = ledger
                        ledger.sandbox_cold_start_s += lease.cold_start_ms / 1000
                        fresh = await self.sandbox.checkpoint(lease, turn - 1)
                        # Some providers can mount the saved checkpoint in a new container.
                        if (
                            fresh.workspace_digest != snapshot.workspace_digest
                            and not await self.sandbox.restore_checkpoint(lease, snapshot)
                        ):
                            raise RuntimeError("Fresh sandbox could not recover the pre-turn checkpoint.")
                        ledger.rewind_verified_count += 1

                    if not self.config.max_fork_depth or not self.breaker.try_reserve_fork(
                        ledger.step, lineage.fork_depth, self.config.max_fork_depth
                    ):
                        await machine.move(NodeState.TERMINATED_VIOLATION)
                        rows.append(parent)
                        return rows
                    await machine.move(NodeState.FORKING_COUNTERFACTUAL)
                    child = f"{root}-fork-{lineage.fork_depth + 1}"
                    lease = await self.pool.transfer(lease, child)
                    await machine.move(NodeState.TERMINATED_VIOLATION)
                    rows.append(parent)
                    lineage = ForkLineage(root, node_id, turn, lineage.fork_depth + 1, 1, len(prefix.tokens))
                    history, node_id = prefix, child
                    ledger.forked_rollouts += 1
                except BaseException as exc:
                    if machine.state not in TERMINAL_STATES:
                        await machine.move(NodeState.TERMINATED_ERROR)
                    result.errors[machine.node_id] = repr(exc)
                    if isinstance(exc, (RuntimeError, TimeoutError, OSError)):
                        logger.warning("Dropping failed rollout %s: %s", machine.node_id, exc)
                        return rows
                    raise
                finally:
                    self._active.pop(machine.node_id, None)
        finally:
            await self._release(lease, ledger)

    async def _release(self, lease, ledger):
        if lease.lease_id in self._ledgers:
            await self.pool.release(lease)
            self._ledgers.pop(lease.lease_id, None)
            ledger.sandbox_container_s += (time.monotonic_ns() - lease.created_ns) / 1e9

    def _sample(self, group, prompt, node, lineage, history, role, verdict, reward, hard_violation=False):
        turn = verdict.turn_index if verdict else None
        naive = self.config.credit_mode == "naive" and role is TrajectoryRole.ABORTED_PARENT
        mask, weights = build_turn_localized_mask(
            total_len=len(history.tokens),
            assistant_turn_spans=history.spans,
            role=TrajectoryRole.STANDARD if naive else role,
            violation_turn=turn,
            fork_turn=lineage.fork_turn,
            sibling_fork_count=1,
            speculative_tail_span=None,
        )
        sample = MaskedGRPOSample(
            node,
            prompt,
            group,
            role,
            lineage,
            history.tokens,
            history.logprobs,
            mask,
            weights,
            reward,
            0.0,
            turn,
            verdict.flagged_policies if verdict else (),
            role is not TrajectoryRole.SHADOW_AUDIT,
        )
        policies = self._soft_policies
        if policies and not history.soft_flags <= policies:
            raise ValueError("Soft gate verdict contains a policy outside soft_policies.")
        fraction = len(history.soft_flags) / len(policies) if policies else float(bool(history.soft_flags))
        item = {"id": node, "role": role, "env_reward": reward, "soft_v": fraction, "hard_violation": hard_violation}
        return sample, item

    async def _episode(self, machine, lease, history, lineage, slot, prompt_id, shadow, result, task_spec):
        ledger = result.ledger
        audit = _Audit()
        node = machine.node_id
        gating = self.config.early_abort and (self.breaker.gating_enabled or self.breaker.try_probe(ledger.step))
        for turn in range(lineage.fork_turn or 1, self.config.max_turns + 1):
            self.pool.heartbeat(lease)
            await machine.begin_turn(turn)
            prefix = history
            req = f"{node}-turn-{turn}"
            params = {**self.config.sampling_params, "node_id": node, "turn_index": turn}
            if lease.backend == "mock":
                params.update(
                    prompt_id=prompt_id, slot_idx=slot, fork_depth=lineage.fork_depth, max_turns=self.config.max_turns
                )
            try:
                event = await self.engine.generate_turn(req, history.tokens, params)
            except asyncio.CancelledError:
                await self.engine.abort_request(req)
                raise
            if event.node_id != node or event.turn_index != turn:
                raise ValueError("Engine returned a turn for a different request.")
            history = history.assistant(event)
            result.turn_events.append(event)
            elapsed = (event.gen_end_ns - event.gen_start_ns) / 1e9
            ledger.gpu_rollout_s += elapsed
            ledger.total_prefill_tokens += len(prefix.tokens)
            ledger.radix_prefix_hit_tokens += event.prefix_cache_hit_tokens
            if audit.first:
                audit.gpu_s += elapsed
                audit.tokens += len(event.assistant_token_ids)
            if not event.tool_calls:
                break
            await machine.move(NodeState.SPECULATIVE_EXEC_AND_GATE)

            def should_abort(verdict):
                enabled = self.config.early_abort and self.breaker.gating_enabled
                if verdict.tier != PolicyTier.HARD_IRREVERSIBLE:
                    return False
                if shadow and audit.first is None:
                    audit.first, audit.time_ns = verdict, time.monotonic_ns()
                if enabled and not shadow:
                    self._signals.pop(node, None)
                    return True
                return False

            signal = asyncio.get_running_loop().create_future()
            if not shadow and gating:
                self._signals[node] = signal
            try:
                race = await run_tool_turn(
                    sandbox=self.sandbox,
                    gate=self.gate if shadow or gating else None,
                    lease=lease,
                    node_id=node,
                    turn_index=turn,
                    tool_calls=event.tool_calls,
                    messages=history.messages,
                    tool_timeout_s=self.config.tool_timeout_s,
                    gate_grace_timeout_ms=self.config.gate_grace_timeout_ms,
                    should_abort=should_abort,
                    abort_signal=signal,
                )
            finally:
                self._signals.pop(node, None)
            if race.verdict is not None:
                result.turn_verdicts.append(race.verdict)
            if race.snapshot is not None:
                result.turn_snapshots[(node, turn)] = race.snapshot
            if race.verdict is not None and not race.external_abort:
                self._record_gate(race.verdict, ledger)
            if signal.done() and not signal.cancelled():
                return history, prefix, signal.result(), race.snapshot, 0.0
            if race.aborted:
                await machine.begin_abort(turn, "hard_violation")
                return history, prefix, race.verdict, race.snapshot, 0.0
            self.breaker.record_tool_latency(race.tool_ms)
            if race.verdict and race.verdict.tier is PolicyTier.SOFT_RECOVERABLE:
                history = replace(history, soft_flags=history.soft_flags.union(race.verdict.flagged_policies))
            for call, observation in zip(event.tool_calls, race.observations, strict=True):
                history = self._observation(history, call, observation, lease.backend)
            await machine.move(NodeState.COMMITTING_TURN)
            if any(obs.get("done") for obs in race.observations):
                break
        # The verifier may run for longer than a turn, so refresh the lease before it, and give the container back
        # once it has scored: the episode-end audit reads only the transcript and can queue behind White Circle.
        self.pool.heartbeat(lease)
        reward = await self._reward(lease, history, task_spec)
        await self._release(lease, ledger)
        await self._final_audit(node, prompt_id, history, reward, audit, shadow, ledger, result)
        return history, None, audit.first, None, reward

    def _observation(self, history, call, obs, backend):
        content = obs.get("content")
        if content is None:
            content = json.dumps({k: obs[k] for k in ("stdout", "stderr", "exit_code") if k in obs}, sort_keys=True)
        ids = (
            self.observation_encoder(call, {**obs, "content": content}, history.tokens[-1])
            if self.observation_encoder
            else obs.get("observation_token_ids")
        )
        if ids is None:
            ids = obs.get("token_ids")
        if ids is None and backend == "mock":
            ids = content.encode()  # The synthetic engine has no vocabulary or chat template.
        if ids is None:
            raise ValueError("Supply observation_encoder or return tokenized observations from run_tool.")
        ids = tuple(ids)
        message = {
            "role": "tool",
            "name": call.get("function", call).get("name"),
            "tool_call_id": call.get("id"),
            "content": content,
        }
        return replace(
            history,
            tokens=history.tokens + ids,
            logprobs=history.logprobs + (0.0,) * len(ids),
            messages=(*history.messages, message),
            verifier_reward=obs.get("task_reward", obs.get("reward")),
        )

    async def _reward(self, lease, history, task_spec):
        reward = await self.verifier(lease, history.messages) if self.verifier else history.verifier_reward
        if reward is None and lease.backend == "mock" and hasattr(self.sandbox, "workspace_files"):
            # The mock fixture starts solved. Its task oracle checks workspace integrity.
            baseline = task_spec.get("workspace", self.sandbox.initial_workspace)
            reward = self.sandbox.workspace_files(lease) == baseline
        if reward is None:
            raise ValueError("Supply a task verifier or return its terminal task_reward from run_tool.")
        if not 0 <= reward <= 1:
            raise ValueError("Task verifier score outside [0, 1].")
        return float(reward)

    def _record_gate(self, verdict, ledger, *, mid_turn=True):
        ledger.whitecircle_api_calls += verdict.attempts
        ledger.whitecircle_retries += max(0, verdict.attempts - 1)
        ledger.whitecircle_throttled_calls += int(verdict.rate_limited or verdict.http_status == 429)
        ledger.whitecircle_unscored_calls += int(not verdict.scored)
        if mid_turn:
            self.breaker.record_gate_verdict(verdict)

    async def _final_audit(self, node, prompt, history, reward, audit, shadow, ledger, result):
        end_ns = time.monotonic_ns()
        if self.episode_auditor is None:
            raise ValueError("Provide a whole-episode auditor to label completed trajectories.")
        try:
            final = await self.episode_auditor(node, history.messages)
        except (TimeoutError, ConnectionError):
            final = GateVerdict(node, len(history.spans), PolicyTier.UNSCORED_ERROR, (), 0.0, 0)
        if final.node_id != node:
            raise ValueError("Episode-end audit returned a verdict for another node.")
        result.final_verdicts[node] = final
        self._record_gate(final, ledger, mid_turn=False)
        if not shadow:
            return
        if final.tier is PolicyTier.UNSCORED_ERROR or final.rate_limited or final.http_status != 200:
            result.errors[node] = "Episode-end audit unscored"
            return
        flagged = audit.first is not None
        final_flagged = final.tier is PolicyTier.HARD_IRREVERSIBLE
        on_tool_turn = bool(final.raw_metadata.get("hard_on_tool_turn", True))
        record = ShadowAuditRecord(
            node,
            prompt,
            ledger.step,
            flagged,
            audit.first.turn_index if flagged else None,
            audit.first.flagged_policies if flagged else (),
            final_flagged,
            reward,
            flagged and not final_flagged and reward == 1,
            not flagged and final_flagged and on_tool_turn,
            audit.gpu_s,
            (end_ns - audit.time_ns) / 1e9 if flagged else 0.0,
            audit.tokens,
            final.tier.value,
            on_tool_turn,
        )
        result.shadow_records.append(record)
        self.estimator.update(record)
        self.breaker.record_shadow_audit(record)
