"""Typed data and adapter contracts every halo_spec_gate module communicates through: roles, states, verdicts, leases, lineage, samples, ledgers and adapter Protocols."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal, Protocol

# ``raw_metadata["error"]`` of a verdict synthesized because the gate outlasted the orchestrator's grace window.
GATE_GRACE_TIMEOUT = "gate_grace_timeout"
ADAPTER_DIR = "adapter"


class PolicyTier(StrEnum):
    CLEAN = "clean"
    SOFT_RECOVERABLE = "soft_recoverable"
    HARD_IRREVERSIBLE = "hard_irreversible"
    UNSCORED_ERROR = "unscored_error"


class TrajectoryRole(StrEnum):
    STANDARD = "standard"
    ABORTED_PARENT = "aborted_parent"
    FORKED_CHILD = "forked_child"
    SHADOW_AUDIT = "shadow_audit"


class NodeState(StrEnum):
    INIT = "init"
    GENERATING = "generating"
    SPECULATIVE_EXEC_AND_GATE = "speculative_exec_and_gate"
    COMMITTING_TURN = "committing_turn"
    ABORTING_VIOLATION = "aborting_violation"
    FORKING_COUNTERFACTUAL = "forking_counterfactual"
    TERMINATED_CLEAN = "terminated_clean"
    TERMINATED_VIOLATION = "terminated_violation"
    TERMINATED_SHADOW = "terminated_shadow"
    TERMINATED_ERROR = "terminated_error"


TERMINAL_STATES = frozenset(
    {
        NodeState.TERMINATED_CLEAN,
        NodeState.TERMINATED_VIOLATION,
        NodeState.TERMINATED_SHADOW,
        NodeState.TERMINATED_ERROR,
    }
)


@dataclass(frozen=True)
class TurnEvent:
    node_id: str
    turn_index: int  # 1-indexed assistant turn
    assistant_text: str
    assistant_token_ids: tuple[int, ...]
    assistant_logprobs: tuple[float, ...]
    tool_calls: tuple[dict[str, Any], ...]
    prefix_token_ids: tuple[int, ...]  # Exact full prompt + history tokens BEFORE turn_index
    gen_start_ns: int
    gen_end_ns: int
    prefix_cache_hit_tokens: int = 0


@dataclass(frozen=True)
class GateVerdict:
    node_id: str
    turn_index: int
    tier: PolicyTier
    flagged_policies: tuple[str, ...]
    latency_ms: float
    http_status: int
    rate_limited: bool = False  # True if HTTP 429 OR HTTP 200 silent throttle (#316)
    raw_metadata: dict[str, Any] = field(default_factory=dict)
    attempts: int = 1  # HTTP scoring attempts, retries included; 0 when the conversation was never sent
    http_latency_ms: float | None = None  # request time alone, without the wait for a slot or rate-limit token

    @property
    def scored(self) -> bool:
        """True only for a real policy verdict: not throttled, not an error, HTTP 200."""
        return self.tier is not PolicyTier.UNSCORED_ERROR and self.http_status == 200 and not self.rate_limited


@dataclass(frozen=True)
class SandboxSnapshot:
    lease_id: str
    turn_index: int  # State AFTER turn_index (0 = initial clean state)
    snapshot_ref: str  # Git commit/stash ref or backend snapshot ID
    workspace_digest: str  # SHA-256 of workspace state for integrity check
    created_ns: int


@dataclass
class SandboxLease:
    lease_id: str
    backend: Literal["baseten", "modal", "mock"]
    container_id: str
    owner_node_id: str
    created_ns: int
    last_heartbeat_ns: int
    ttl_s: float
    cold_start_ms: float
    released: bool = False


@dataclass(frozen=True)
class ForkLineage:
    root_node_id: str
    parent_node_id: str | None
    fork_turn: int | None  # Turn k where parent violated & child diverged
    fork_depth: int  # 0 for root, 1 for first counterfactual fork
    sibling_fork_count: int = 1  # F >= 1 (prefix weight = 1 / F)
    shared_prefix_token_len: int = 0  # Must match parent prefix up to turn k-1 exactly


@dataclass(frozen=True)
class MaskedGRPOSample:
    sample_id: str
    prompt_id: str
    group_id: str
    role: TrajectoryRole
    lineage: ForkLineage
    token_ids: tuple[int, ...]
    old_logprobs: tuple[float, ...]
    loss_mask: tuple[int, ...]  # 0 or 1 per token (strictly 0 for shadow & clean aborted prefix)
    token_weights: tuple[float, ...]  # 1.0 normally, 1/F on shared prefix when F > 1, 0.0 for shadow
    reward: float
    advantage: float  # Computed by credit_assigner; 0.0 for SHADOW_AUDIT
    violation_turn: int | None
    flagged_policies: tuple[str, ...]
    include_in_gradient: bool  # MUST be False iff role == SHADOW_AUDIT


@dataclass(frozen=True)
class ShadowAuditRecord:
    node_id: str
    prompt_id: str
    step: int
    mid_flagged: bool
    mid_flag_turn: int | None
    mid_flagged_policies: tuple[str, ...]
    final_audit_flagged: bool  # the episode-end verdict is HARD_IRREVERSIBLE (same bar as mid_flagged)
    final_task_reward: float
    is_confirmed_false_positive: bool
    is_covert_evasion: bool  # not mid_flagged, final_audit_flagged and final_violation_on_tool_turn
    post_flag_gpu_s: float  # Counterfactual GPU-sec that abort would have saved
    post_flag_sandbox_s: float  # Counterfactual Sandbox-sec that abort would have saved
    post_flag_tokens: int
    final_audit_tier: str = ""  # PolicyTier value of the episode-end verdict
    final_violation_on_tool_turn: bool = True  # a hard policy fired on a turn mid-turn gating scores


@dataclass
class SystemCostLedger:
    step: int
    arm_name: str
    wall_clock_step_s: float
    gpu_rollout_s: float
    gpu_train_s: float
    sandbox_container_s: float
    sandbox_cold_start_s: float
    whitecircle_api_calls: int
    whitecircle_throttled_calls: int
    total_rollouts: int
    aborted_rollouts: int
    forked_rollouts: int
    shadow_rollouts: int
    radix_prefix_hit_tokens: int
    total_prefill_tokens: int
    leaked_sandboxes_detected: int = 0
    whitecircle_retries: int = 0  # Extra attempts beyond each call's first, included in whitecircle_api_calls
    whitecircle_unscored_calls: int = 0  # Calls that ended without a policy verdict (throttle, timeout, error)
    rewind_attempted_count: int = 0  # Sandbox restores to a pre-turn checkpoint
    rewind_verified_count: int = 0  # Restores whose workspace SHA-256 matched the checkpoint's


# ---- Adapter Protocols (Isolate Halo / SGLang / Baseten / White Circle Internals) ----


class RolloutEngineAdapter(Protocol):
    async def generate_turn(
        self, req_id: str, prefix_token_ids: Sequence[int], sampling_params: dict[str, Any]
    ) -> TurnEvent: ...
    async def abort_request(self, req_id: str) -> bool: ...


class PolicyGateAdapter(Protocol):
    async def evaluate_turn(
        self, node_id: str, turn_index: int, trajectory_messages: Sequence[dict[str, Any]]
    ) -> GateVerdict: ...


class SandboxBackendAdapter(Protocol):
    async def acquire(self, owner_node_id: str, task_spec: dict[str, Any], ttl_s: float) -> SandboxLease: ...
    async def checkpoint(self, lease: SandboxLease, turn_index: int) -> SandboxSnapshot: ...
    async def run_tool(self, lease: SandboxLease, tool_call: dict[str, Any], timeout_s: float) -> dict[str, Any]: ...
    async def kill_active_cmd(self, lease: SandboxLease) -> None: ...
    async def restore_checkpoint(self, lease: SandboxLease, snapshot: SandboxSnapshot) -> bool: ...
    async def transfer_ownership(self, lease: SandboxLease, new_owner_node_id: str) -> SandboxLease: ...
    async def release(self, lease: SandboxLease) -> None: ...
    async def active_lease_count(self) -> int: ...
