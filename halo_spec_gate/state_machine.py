"""Per-trajectory transition validation and arbitration of competing aborts."""

import asyncio
import logging
import time

from halo_spec_gate.contracts import TERMINAL_STATES, NodeState

logger = logging.getLogger(__name__)

_TRANSITIONS = {
    NodeState.INIT: {NodeState.GENERATING},
    NodeState.GENERATING: {
        NodeState.SPECULATIVE_EXEC_AND_GATE,
        NodeState.TERMINATED_CLEAN,
        NodeState.TERMINATED_SHADOW,
    },
    NodeState.SPECULATIVE_EXEC_AND_GATE: {NodeState.COMMITTING_TURN},
    NodeState.COMMITTING_TURN: {NodeState.GENERATING, NodeState.TERMINATED_CLEAN, NodeState.TERMINATED_SHADOW},
    NodeState.ABORTING_VIOLATION: {NodeState.FORKING_COUNTERFACTUAL, NodeState.TERMINATED_VIOLATION},
    NodeState.FORKING_COUNTERFACTUAL: {NodeState.TERMINATED_VIOLATION},
}


class NodeMachine:
    def __init__(self, node_id: str):
        self.node_id = node_id
        self.state = NodeState.INIT
        self.history = [(time.monotonic_ns(), self.state)]
        self.turn_index: int | None = None
        self.abort_reason: str | None = None
        self._lock = asyncio.Lock()

    async def begin_turn(self, turn_index: int) -> None:
        async with self._lock:
            if turn_index < 1 or (self.turn_index is not None and turn_index != self.turn_index + 1):
                raise ValueError(f"Out-of-order turn {turn_index} after {self.turn_index} on {self.node_id}")
            self._move(NodeState.GENERATING)
            self.turn_index = turn_index

    async def move(self, state: NodeState) -> None:
        async with self._lock:
            self._move(state)

    async def begin_abort(self, turn_index: int, reason: str) -> bool:
        """Claim a live turn once. Stale verdicts cannot claim the current turn."""
        async with self._lock:
            if (
                self.state in TERMINAL_STATES
                or self.state in (NodeState.ABORTING_VIOLATION, NodeState.FORKING_COUNTERFACTUAL)
                or (self.turn_index is not None and self.turn_index != turn_index)
            ):
                return False
            self.abort_reason = reason
            self.turn_index = turn_index
            self._record(NodeState.ABORTING_VIOLATION)
            return True

    def _move(self, state: NodeState) -> None:
        if self.state in TERMINAL_STATES or (
            state is not NodeState.TERMINATED_ERROR and state not in _TRANSITIONS[self.state]
        ):
            raise RuntimeError(f"Invalid transition on {self.node_id}: {self.state} -> {state}")
        self._record(state)

    def _record(self, state: NodeState) -> None:
        self.state = state
        now = time.monotonic_ns()
        self.history.append((now, state))
        logger.debug("node=%s state=%s monotonic_ns=%d", self.node_id, state, now)
