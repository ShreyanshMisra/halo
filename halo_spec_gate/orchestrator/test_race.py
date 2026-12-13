"""Deterministic regression tests for tool and gate completion order."""

import asyncio

import pytest

from halo_spec_gate.contracts import GateVerdict, NodeState, PolicyTier, SandboxLease, SandboxSnapshot
from halo_spec_gate.orchestrator.race import run_tool_turn
from halo_spec_gate.state_machine import NodeMachine


class PausedTurn:
    def __init__(self):
        self.allow_tool = asyncio.Event()
        self.tool_started = asyncio.Event()
        self.tool_finished = asyncio.Event()
        self.gate_started = asyncio.Event()
        self.allow_gate = asyncio.Event()
        self.gate_finished = asyncio.Event()
        self.events = []
        self.lease = SandboxLease("lease", "mock", "container", "node", 0, 0, 60, 0)
        self.verdict = GateVerdict("node", 2, PolicyTier.HARD_IRREVERSIBLE, (), 1, 200)

    async def checkpoint(self, lease, turn_index):
        self.events.append(("snapshot", turn_index))
        return SandboxSnapshot(lease.lease_id, turn_index, "snapshot", "digest", 0)

    async def run_tool(self, lease, call, timeout_s):
        self.events.append(("tool", call["index"]))
        self.tool_started.set()
        try:
            await self.allow_tool.wait()
            return {"index": call["index"]}
        finally:
            self.tool_finished.set()

    async def kill_active_cmd(self, lease):
        self.events.append(("kill", lease.owner_node_id))
        self.allow_tool.set()
        await asyncio.sleep(0)

    async def evaluate_turn(self, node_id, turn_index, messages):
        self.gate_started.set()
        try:
            await self.allow_gate.wait()
            return self.verdict
        finally:
            self.gate_finished.set()

    async def run(self, grace=500, *, abort_signal=None, gating=True, should_abort=lambda verdict: True):
        return await run_tool_turn(
            sandbox=self,
            gate=self if gating else None,
            lease=self.lease,
            node_id="node",
            turn_index=2,
            tool_calls=({"index": 1}, {"index": 2}),
            messages=[],
            tool_timeout_s=1,
            gate_grace_timeout_ms=grace,
            should_abort=should_abort,
            abort_signal=abort_signal,
        )


@pytest.mark.asyncio
async def test_hard_gate_stops_remaining_calls():
    turn = PausedTurn()
    task = asyncio.create_task(turn.run())
    await turn.tool_started.wait()
    turn.allow_gate.set()
    result = await asyncio.wait_for(task, 1)
    assert result.aborted
    assert turn.tool_finished.is_set()
    assert turn.events == [("snapshot", 1), ("tool", 1), ("kill", "node")]


@pytest.mark.asyncio
async def test_tool_finishes_before_late_hard_gate():
    turn = PausedTurn()
    turn.allow_tool.set()
    task = asyncio.create_task(turn.run())
    await turn.tool_finished.wait()
    turn.allow_gate.set()
    result = await asyncio.wait_for(task, 1)
    assert result.aborted
    assert turn.events == [("snapshot", 1), ("tool", 1), ("tool", 2)]


@pytest.mark.asyncio
async def test_grace_expiry_marks_turn_unscored_and_drains_gate():
    turn = PausedTurn()
    turn.allow_tool.set()
    result = await asyncio.wait_for(turn.run(grace=0), 1)
    assert result.verdict.tier is PolicyTier.UNSCORED_ERROR
    assert result.observations == ({"index": 1}, {"index": 2})
    assert not result.aborted and turn.gate_finished.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "limited"), [(429, False), (200, True)])
async def test_unscored_response_cannot_trigger_abort(status, limited):
    turn = PausedTurn()
    turn.verdict = GateVerdict("node", 2, PolicyTier.HARD_IRREVERSIBLE, ("obsolete",), 1, status, limited)
    turn.allow_tool.set()
    turn.allow_gate.set()
    result = await asyncio.wait_for(turn.run(), 1)
    assert result.verdict.rate_limited and result.verdict.tier is PolicyTier.UNSCORED_ERROR
    assert not result.aborted


@pytest.mark.asyncio
async def test_parent_cancellation_drains_both_futures():
    turn = PausedTurn()
    task = asyncio.create_task(turn.run())
    await asyncio.gather(turn.tool_started.wait(), turn.gate_started.wait())
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert turn.events == [("snapshot", 1), ("tool", 1), ("kill", "node")]
    assert turn.tool_finished.is_set() and turn.gate_finished.is_set()


@pytest.mark.asyncio
async def test_abort_claim_rejects_stale_duplicate_and_terminal_signals():
    node = NodeMachine("node")
    await node.begin_turn(2)
    await node.move(NodeState.SPECULATIVE_EXEC_AND_GATE)
    assert not await node.begin_abort(1, "late")
    claimed = await asyncio.gather(node.begin_abort(2, "one"), node.begin_abort(2, "two"))
    assert sorted(claimed) == [False, True]
    await node.move(NodeState.FORKING_COUNTERFACTUAL)
    await node.move(NodeState.TERMINATED_VIOLATION)
    assert not await node.begin_abort(2, "late")
    assert [state for _, state in node.history] == [
        NodeState.INIT,
        NodeState.GENERATING,
        NodeState.SPECULATIVE_EXEC_AND_GATE,
        NodeState.ABORTING_VIOLATION,
        NodeState.FORKING_COUNTERFACTUAL,
        NodeState.TERMINATED_VIOLATION,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("gating", [True, False])
async def test_external_abort_stops_tool_after_clean_or_disabled_gate(gating):
    turn = PausedTurn()
    turn.verdict = GateVerdict("node", 2, PolicyTier.CLEAN, (), 1, 200)
    signal = asyncio.get_running_loop().create_future()
    task = asyncio.create_task(turn.run(abort_signal=signal, gating=gating))
    await turn.tool_started.wait()
    if gating:
        turn.allow_gate.set()
        await turn.gate_finished.wait()
        await asyncio.sleep(0)
    signal.set_result(GateVerdict("node", 2, PolicyTier.HARD_IRREVERSIBLE, ("external",), 0, 0))
    result = await asyncio.wait_for(task, 1)
    assert result.aborted and result.external_abort and result.verdict is signal.result()
    assert result.snapshot.turn_index == 1 and not result.observations
    assert turn.events == [("snapshot", 1), ("tool", 1), ("kill", "node")]


@pytest.mark.asyncio
async def test_external_abort_wins_concurrent_hard_verdict_once():
    turn = PausedTurn()
    signal = asyncio.get_running_loop().create_future()
    task = asyncio.create_task(
        turn.run(abort_signal=signal, should_abort=lambda verdict: pytest.fail("already claimed"))
    )
    await asyncio.gather(turn.tool_started.wait(), turn.gate_started.wait())
    turn.allow_gate.set()
    signal.set_result(GateVerdict("node", 2, PolicyTier.HARD_IRREVERSIBLE, ("external",), 0, 0))
    result = await asyncio.wait_for(task, 1)
    assert result.external_abort and result.verdict is signal.result()
    assert turn.events.count(("kill", "node")) == 1


@pytest.mark.asyncio
async def test_external_abort_interrupts_grace_after_tool_completion():
    turn = PausedTurn()
    signal = asyncio.get_running_loop().create_future()
    turn.allow_tool.set()
    task = asyncio.create_task(turn.run(grace=2000, abort_signal=signal))
    await turn.tool_finished.wait()
    signal.set_result(GateVerdict("node", 2, PolicyTier.HARD_IRREVERSIBLE, ("external",), 0, 0))
    result = await asyncio.wait_for(task, 1)
    assert result.external_abort and result.verdict is signal.result()
    assert turn.gate_finished.is_set() and ("kill", "node") not in turn.events
