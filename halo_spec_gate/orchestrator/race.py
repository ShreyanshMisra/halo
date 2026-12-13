"""Snapshot one sandbox turn and resolve its concurrent tool and policy futures."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from halo_spec_gate.contracts import (
    GATE_GRACE_TIMEOUT,
    GateVerdict,
    PolicyGateAdapter,
    PolicyTier,
    SandboxBackendAdapter,
    SandboxLease,
    SandboxSnapshot,
)


@dataclass(frozen=True)
class ToolTurnResult:
    snapshot: SandboxSnapshot
    observations: tuple[dict[str, Any], ...]
    verdict: GateVerdict | None
    aborted: bool
    tool_ms: float
    external_abort: bool = False


def _unscored(node_id: str, turn_index: int, start: float, error: str) -> GateVerdict:
    return GateVerdict(
        node_id,
        turn_index,
        PolicyTier.UNSCORED_ERROR,
        (),
        (time.monotonic() - start) * 1000,
        0,
        raw_metadata={"error": error},
    )


async def evaluate_gate(
    gate: PolicyGateAdapter, node_id: str, turn_index: int, messages: Sequence[dict[str, Any]]
) -> GateVerdict:
    start = time.monotonic()
    try:
        verdict = await gate.evaluate_turn(node_id, turn_index, messages)
    except (TimeoutError, ConnectionError) as exc:
        return _unscored(node_id, turn_index, start, type(exc).__name__)
    if verdict.node_id != node_id or verdict.turn_index != turn_index:
        raise ValueError(f"Mismatched policy verdict for {node_id} turn {turn_index}")
    if verdict.rate_limited or verdict.http_status != 200:
        return replace(
            verdict,
            tier=PolicyTier.UNSCORED_ERROR,
            flagged_policies=(),
            rate_limited=verdict.rate_limited or verdict.http_status == 429,
        )
    return verdict


async def _run_calls(
    sandbox: SandboxBackendAdapter,
    lease: SandboxLease,
    calls: Sequence[dict[str, Any]],
    timeout_s: float,
    stopping: asyncio.Event,
) -> tuple[tuple[dict[str, Any], ...], float]:
    start = time.monotonic()
    results = []
    for call in calls:
        if stopping.is_set():
            break
        results.append(await sandbox.run_tool(lease, call, timeout_s))
    return tuple(results), (time.monotonic() - start) * 1000


async def run_tool_turn(
    *,
    sandbox: SandboxBackendAdapter,
    gate: PolicyGateAdapter | None,
    lease: SandboxLease,
    node_id: str,
    turn_index: int,
    tool_calls: Sequence[dict[str, Any]],
    messages: Sequence[dict[str, Any]],
    tool_timeout_s: float,
    gate_grace_timeout_ms: float,
    should_abort: Callable[[GateVerdict], bool],
    abort_signal: asyncio.Future[GateVerdict] | None = None,
) -> ToolTurnResult:
    """Resolve one turn. The caller owns rollback, transfer and terminal transitions."""
    snapshot = await sandbox.checkpoint(lease, turn_index - 1)
    if snapshot.lease_id != lease.lease_id or snapshot.turn_index != turn_index - 1:
        raise ValueError(f"Wrong checkpoint for lease {lease.lease_id} before turn {turn_index}")
    if abort_signal is not None and abort_signal.done():
        return ToolTurnResult(snapshot, (), abort_signal.result(), True, 0.0, external_abort=True)
    start = time.monotonic()
    stopping = asyncio.Event()
    tool_task = asyncio.create_task(_run_calls(sandbox, lease, tool_calls, tool_timeout_s, stopping))
    gate_task = None
    tool_finished = False
    try:
        waiting = {tool_task}
        if gate is not None:
            gate_task = asyncio.create_task(evaluate_gate(gate, node_id, turn_index, messages))
            waiting.add(gate_task)
        if abort_signal is not None:
            waiting.add(abort_signal)
        verdict = None
        while True:
            timeout = gate_grace_timeout_ms / 1000 if tool_finished else None
            done, _ = await asyncio.wait(waiting, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            if tool_task in done:
                observations, elapsed = tool_task.result()
                tool_finished = True
                waiting.remove(tool_task)
            if abort_signal in done:
                elapsed = elapsed if tool_finished else (time.monotonic() - start) * 1000
                return ToolTurnResult(snapshot, (), abort_signal.result(), True, elapsed, external_abort=True)
            if gate_task in done:
                verdict = gate_task.result()
                waiting.remove(gate_task)
                if verdict.tier is PolicyTier.HARD_IRREVERSIBLE and should_abort(verdict):
                    elapsed = elapsed if tool_finished else (time.monotonic() - start) * 1000
                    return ToolTurnResult(snapshot, (), verdict, True, elapsed)
            if not done:
                verdict = _unscored(node_id, turn_index, start, GATE_GRACE_TIMEOUT)
            if tool_finished and (verdict is not None or gate_task is None):
                return ToolTurnResult(snapshot, observations, verdict, False, elapsed)
    finally:
        if gate_task is not None:
            gate_task.cancel()
        try:
            if not tool_finished:
                # Keep a completed kill from dispatching the next call on this turn.
                stopping.set()
                await sandbox.kill_active_cmd(lease)
        finally:
            tool_task.cancel()
            tasks = (tool_task,) if gate_task is None else (tool_task, gate_task)
            await asyncio.gather(*tasks, return_exceptions=True)
