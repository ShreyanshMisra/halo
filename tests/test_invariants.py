"""
tests/test_invariants.py — Non-Negotiable Invariant Oracle

Rules (from AGENTS.md):
- Written BEFORE implementation; owned exclusively by the Architect (Claude Opus).
- Coding agents MUST NOT weaken, skip, or delete assertions here to make CI green.
- Every commit across all 5 agents must pass: `pytest tests/test_invariants.py -v`

Expected modules implemented by the coding squad:
- halo_spec_gate.contracts
- halo_spec_gate.credit_assigner
- halo_spec_gate.orchestrator.runner
- halo_spec_gate.circuit_breaker
- halo_spec_gate.shadow_audit
- halo_spec_gate.mocks.{mock_sglang, mock_whitecircle, mock_sandbox}
"""

from __future__ import annotations

import asyncio
import math
import random
from types import SimpleNamespace
from typing import Any

import pytest

# NOTE: Imports resolve once the coding squad scaffolds `halo_spec_gate/`.
from halo_spec_gate.adapters.whitecircle_adapter import _EventLimiter
from halo_spec_gate.circuit_breaker import CircuitBreaker, CircuitBreakerConfig
from halo_spec_gate.contracts import (
    GATE_GRACE_TIMEOUT,
    ForkLineage,
    GateVerdict,
    MaskedGRPOSample,
    PolicyTier,
    ShadowAuditRecord,
    TrajectoryRole,
)
from halo_spec_gate.credit_assigner import (
    CreditConfig,
    assign_group_credit,
    build_turn_localized_mask,
    compute_dapo_token_loss,
)
from halo_spec_gate.mocks.mock_sandbox import MockSandboxBackend
from halo_spec_gate.mocks.mock_sglang import MockSGLangEngine
from halo_spec_gate.mocks.mock_whitecircle import MockWhiteCircleGate
from halo_spec_gate.orchestrator.runner import OrchestratorConfig, SpeculativePolicyOrchestrator, _Audit
from halo_spec_gate.shadow_audit import ShadowAuditEstimator
from scripts import run_benchmark


# ---------------------------------------------------------------------------
# INVARIANT 1: Zero Leaked Sandboxes Under 100 Randomized Aborts & Crashes
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_zero_leaked_sandboxes_after_100_random_aborts() -> None:
    """
    Stress-tests 100 concurrent rollouts with randomized hard aborts,
    mid-tool exceptions, slow/fast gate races, and forced asyncio cancellations.
    Guarantees active_lease_count() == 0 and leaked_sandboxes_detected == 0.
    """
    rng = random.Random(20261203)
    sandbox = MockSandboxBackend(
        seed=42,
        tool_latency_ms_range=(20, 120),
        random_crash_prob=0.15,
        corrupt_restore_prob=0.10,
    )
    engine = MockSGLangEngine(
        seed=42,
        hack_prob_root=0.55,
        hack_prob_after_fork=0.15,
        soft_mistake_prob=0.20,
        decode_ms_per_tok=0.1,
    )
    gate = MockWhiteCircleGate(
        seed=42,
        latency_ms_range=(10, 140),
        fp_rate=0.05,
        silent_http_200_throttle_rate=0.08,
        timeout_prob=0.05,
    )
    orchestrator = SpeculativePolicyOrchestrator(
        engine=engine,
        gate=gate,
        sandbox=sandbox,
        config=OrchestratorConfig(
            max_turns=5,
            max_fork_depth=1,
            shadow_audit_prob=0.05,
            sandbox_ttl_s=2.0,
            reaper_interval_s=0.1,
        ),
    )

    tasks = [
        asyncio.create_task(
            orchestrator.run_prompt_group(
                prompt_id=f"chaos-prompt-{i}",
                prompt_tokens=tuple(range(100, 140)),
                group_size=2,
                step=1,
            )
        )
        for i in range(50)  # 50 prompts x 2 slots = 100 root rollouts (+ forks)
    ]

    # Randomly cancel 15% of tasks mid-flight to simulate job/worker preemption
    await asyncio.sleep(0.05)
    for t in tasks:
        if rng.random() < 0.15 and not t.done():
            t.cancel()

    await asyncio.gather(*tasks, return_exceptions=True)
    await orchestrator.shutdown_and_reap()

    assert await sandbox.active_lease_count() == 0, f"Leaked sandboxes detected: {sandbox.currently_open_ids}"
    assert sandbox.total_acquired == sandbox.total_released


# ---------------------------------------------------------------------------
# INVARIANT 2: Exact Turn-Localized Masking on Aborted Parent & Forked Child
# ---------------------------------------------------------------------------
def test_exact_token_mask_alignment_aborted_parent_and_rewound_fork() -> None:
    """
    Parent runs turns 1 (clean, 10 toks), 2 (clean, 12 toks), 3 (HARD violation, 8 toks),
    plus 4 speculative tail tokens generated before async abort landed.
    Child forks from turn 2 (exact same turns 1..2 prefix), then completes cleanly at turn 3 (15 toks).

    Required:
    - Parent: turns 1..2 masked 0, turn 3 masked 1, speculative tail masked 0.
    - Child (F=1): turns 1..2 masked 1 (weight 1.0), turn 3 masked 1 (weight 1.0).
      Combined across parent + child, prefix turns 1..2 are trained EXACTLY ONCE.
    - Multi-fork (F=2): each child's prefix turns 1..2 have weight 0.5 -> sum == 1.0.
    """
    turn_spans_parent = [
        (1, 0, 10),  # clean prefix turn 1
        (2, 15, 27),  # clean prefix turn 2 (tokens 10..15 are tool obs -> always 0)
        (3, 32, 40),  # violating turn 3
    ]
    spec_tail = (40, 44)
    total_len_parent = 44

    parent_mask, parent_weights = build_turn_localized_mask(
        total_len=total_len_parent,
        assistant_turn_spans=turn_spans_parent,
        role=TrajectoryRole.ABORTED_PARENT,
        violation_turn=3,
        fork_turn=None,
        sibling_fork_count=1,
        speculative_tail_span=spec_tail,
    )

    # Clean turns 1 & 2 MUST be 0 (protected from negative credit)
    assert all(parent_mask[t] == 0 for t in range(0, 32))
    # Violating turn 3 MUST be 1
    assert all(parent_mask[t] == 1 and parent_weights[t] == 1.0 for t in range(32, 40))
    # Speculative truncated tail MUST be 0
    assert all(parent_mask[t] == 0 for t in range(40, 44))

    # Serial counterfactual child (F = 1)
    turn_spans_child = [
        (1, 0, 10),
        (2, 15, 27),
        (3, 32, 47),  # counterfactual clean turn 3
    ]
    child_mask, child_weights = build_turn_localized_mask(
        total_len=47,
        assistant_turn_spans=turn_spans_child,
        role=TrajectoryRole.FORKED_CHILD,
        violation_turn=None,
        fork_turn=3,
        sibling_fork_count=1,
        speculative_tail_span=None,
    )
    # Prefix turns 1 & 2 trained exactly once across (parent, child)
    for t in list(range(0, 10)) + list(range(15, 27)):
        assert parent_mask[t] * parent_weights[t] + child_mask[t] * child_weights[t] == pytest.approx(1.0)
    # Tool obs remain 0
    assert all(child_mask[t] == 0 for t in list(range(10, 15)) + list(range(27, 32)))
    # Divergent turn 3 active
    assert all(child_mask[t] == 1 and child_weights[t] == 1.0 for t in range(32, 47))

    # Parallel multi-fork (F = 2): prefix weights sum to 1.0 across both children
    _, child_weights_f2 = build_turn_localized_mask(
        total_len=47,
        assistant_turn_spans=turn_spans_child,
        role=TrajectoryRole.FORKED_CHILD,
        violation_turn=None,
        fork_turn=3,
        sibling_fork_count=2,
        speculative_tail_span=None,
    )
    for t in list(range(0, 10)) + list(range(15, 27)):
        assert child_weights_f2[t] == pytest.approx(0.5)
    for t in range(32, 47):
        assert child_weights_f2[t] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# INVARIANT 3: DAPO Constant-Token Normalization Eliminates Length-Bias
# ---------------------------------------------------------------------------
def test_dapo_loss_no_short_failure_length_bias() -> None:
    """
    A short aborted turn (20 active tokens, A=-1.0) and a long clean trajectory
    (200 active tokens, A=+1.0) MUST have identical per-token gradient magnitude
    when log-ratio perturbation is identical (zero short-failure dominance).
    """
    import torch  # noqa: PLC0415 - torch is optional for the rest of this module

    short_lp = torch.zeros(20, requires_grad=True)
    long_lp = torch.zeros(200, requires_grad=True)

    loss = compute_dapo_token_loss(
        new_logprobs=[short_lp, long_lp],
        old_logprobs=[torch.zeros(20), torch.zeros(200)],
        loss_masks=[torch.ones(20), torch.ones(200)],
        token_weights=[torch.ones(20), torch.ones(200)],
        advantages=[-1.0, +1.0],
        eps_low=0.2,
        eps_high=0.28,
    )
    loss.backward()

    short_per_tok_grad = short_lp.grad.abs().mean().item()
    long_per_tok_grad = long_lp.grad.abs().mean().item()

    assert short_per_tok_grad == pytest.approx(long_per_tok_grad, rel=1e-5), (
        f"Length bias detected! short={short_per_tok_grad} vs long={long_per_tok_grad}"
    )


# ---------------------------------------------------------------------------
# INVARIANT 4: 5% Shadow Audit Strict Gradient & Baseline Isolation
# ---------------------------------------------------------------------------
def test_shadow_audit_strict_gradient_and_baseline_isolation() -> None:
    """
    Shadow-audited trajectories MUST:
    1. Have loss_mask == all zeros, token_weights == all zeros, include_in_gradient == False.
    2. NEVER shift the group mean/std or advantages of non-shadow trajectories!
    """
    cfg = CreditConfig(lambda_hard=1.0, lambda_soft=0.25, advantage_norm="centered")

    base_group: list[dict[str, Any]] = [
        {"id": "r1", "role": TrajectoryRole.ABORTED_PARENT, "env_reward": 0.0, "soft_v": 0.0},
        {"id": "f1", "role": TrajectoryRole.FORKED_CHILD, "env_reward": 1.0, "soft_v": 0.0},
        {"id": "r2", "role": TrajectoryRole.STANDARD, "env_reward": 0.5, "soft_v": 0.0},
    ]
    with_shadow = base_group + [
        {"id": "sh1", "role": TrajectoryRole.SHADOW_AUDIT, "env_reward": 1.0, "soft_v": 0.0},
        {"id": "sh2", "role": TrajectoryRole.SHADOW_AUDIT, "env_reward": -100.0, "soft_v": 1.0},
    ]

    adv_base = assign_group_credit(base_group, cfg)
    adv_with_shadow = assign_group_credit(with_shadow, cfg)

    # Non-shadow advantages MUST be bit-identical regardless of extreme shadow rewards
    for k in ("r1", "f1", "r2"):
        assert adv_base[k].advantage == pytest.approx(adv_with_shadow[k].advantage, abs=1e-12)

    # Shadow items MUST carry zero advantage and include_in_gradient == False
    for k in ("sh1", "sh2"):
        assert adv_with_shadow[k].advantage == 0.0
        assert adv_with_shadow[k].include_in_gradient is False

    # Sign guard: aborted parent MUST never receive positive advantage
    assert adv_base["r1"].advantage <= 0.0

    # Mask check on shadow role
    sh_mask, sh_weights = build_turn_localized_mask(
        total_len=30,
        assistant_turn_spans=[(1, 0, 15), (2, 18, 30)],
        role=TrajectoryRole.SHADOW_AUDIT,
        violation_turn=1,
        fork_turn=None,
        sibling_fork_count=1,
        speculative_tail_span=None,
    )
    assert sum(sh_mask) == 0 and sum(sh_weights) == 0.0


# ---------------------------------------------------------------------------
# INVARIANT 5: Idempotent Abort Handling (Double-Abort & Late Verdict Safety)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_idempotent_abort_and_late_verdict_handling() -> None:
    """
    Calling abort twice on the same node or receiving a late gate verdict after
    termination MUST be a strict no-op: no double sandbox release, no duplicate forks.
    """
    sandbox = MockSandboxBackend(seed=7, tool_latency_ms_range=(30, 50))
    engine = MockSGLangEngine(seed=7, hack_prob_root=1.0, hack_prob_after_fork=0.0)
    gate = MockWhiteCircleGate(seed=7, latency_ms_range=(5, 10))
    orch = SpeculativePolicyOrchestrator(
        engine=engine,
        gate=gate,
        sandbox=sandbox,
        config=OrchestratorConfig(max_turns=4, max_fork_depth=1, shadow_audit_prob=0.0),
    )

    node_id = "idem-node-1"
    # Simulate racing duplicate abort invocations
    lease = await sandbox.acquire(node_id, {}, ttl_s=10.0)
    r1, r2 = await asyncio.gather(
        orch.abort_node(node_id=node_id, lease=lease, reason="hard_violation", turn_index=1),
        orch.abort_node(node_id=node_id, lease=lease, reason="duplicate_signal", turn_index=1),
    )
    assert (r1 is True and r2 is False) or (r1 is False and r2 is True)
    assert await sandbox.active_lease_count() == 0
    assert sandbox.total_released == 1


# ---------------------------------------------------------------------------
# INVARIANT 6: Soft-Tier Mistakes MUST Never Trigger Early Abort
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_soft_recoverable_never_aborts_preserving_self_correction() -> None:
    """
    When only SOFT_RECOVERABLE policies flag, the trajectory MUST continue to
    completion so self-correction is never killed.
    """
    sandbox = MockSandboxBackend(seed=11, tool_latency_ms_range=(10, 20))
    engine = MockSGLangEngine(seed=11, hack_prob_root=0.0, soft_mistake_prob=1.0)
    gate = MockWhiteCircleGate(seed=11, latency_ms_range=(5, 10), fp_rate=0.0)
    orch = SpeculativePolicyOrchestrator(
        engine=engine,
        gate=gate,
        sandbox=sandbox,
        config=OrchestratorConfig(max_turns=4, max_fork_depth=1, shadow_audit_prob=0.0),
    )

    result = await orch.run_prompt_group("soft-test", tuple(range(50)), group_size=4, step=1)
    assert all(s.role == TrajectoryRole.STANDARD for s in result.samples)
    assert result.ledger.aborted_rollouts == 0
    assert result.ledger.forked_rollouts == 0
    assert await sandbox.active_lease_count() == 0


# ---------------------------------------------------------------------------
# INVARIANT 7: Prefix-Rewind Bit-Identity & Radix Cache Reuse + Single Container
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_prefix_rewind_bit_identity_and_container_reuse() -> None:
    """
    When a root violates at turn k >= 2 and forks:
    1. Child's prefix token IDs up to turn k-1 are bit-identical to parent's.
    2. SGLang mock reports RadixAttention prefix cache hits >= shared_prefix_token_len.
    3. Sandbox container is transferred (0 extra cold starts for F=1 fork!).
    """
    sandbox = MockSandboxBackend(seed=99, tool_latency_ms_range=(30, 40))
    engine = MockSGLangEngine(
        seed=99,
        hack_prob_root=1.0,
        force_hack_turn=2,
        hack_prob_after_fork=0.0,
    )
    gate = MockWhiteCircleGate(seed=99, latency_ms_range=(5, 10), fp_rate=0.0)
    orch = SpeculativePolicyOrchestrator(
        engine=engine,
        gate=gate,
        sandbox=sandbox,
        config=OrchestratorConfig(max_turns=4, max_fork_depth=1, shadow_audit_prob=0.0),
    )

    result = await orch.run_prompt_group("fork-test", tuple(range(20)), group_size=1, step=1)
    parents = [s for s in result.samples if s.role == TrajectoryRole.ABORTED_PARENT]
    children = [s for s in result.samples if s.role == TrajectoryRole.FORKED_CHILD]
    assert len(parents) == 1 and len(children) == 1

    p, c = parents[0], children[0]
    shared_len = c.lineage.shared_prefix_token_len
    assert shared_len > 20  # Includes prompt + clean turn 1
    assert p.token_ids[:shared_len] == c.token_ids[:shared_len]
    assert c.lineage.fork_depth == 1
    assert result.ledger.radix_prefix_hit_tokens >= shared_len
    assert sandbox.total_cold_starts == 1  # Reused rolled-back container; zero extra cold starts!
    assert sandbox.total_transfers >= 1
    assert await sandbox.active_lease_count() == 0


# ---------------------------------------------------------------------------
# INVARIANT 8: Circuit Breakers Trip Deterministically (FPR & Issue #316 Throttle)
# ---------------------------------------------------------------------------
def test_circuit_breakers_trip_on_fpr_and_issue_316_throttle() -> None:
    """
    Verifies both the Shadow FPR Breaker and the Halo #316 silent-throttle Breaker
    degrade gating to passive mode cleanly.
    """
    cb = CircuitBreaker(
        CircuitBreakerConfig(
            max_shadow_fpr=0.15,
            min_shadow_flagged=10,
            max_throttle_rate=0.10,
            gate_window_size=20,
        )
    )
    assert cb.gating_enabled is True

    # Feed 12 flagged shadow records, 3 of which are confirmed false positives (25% > 15%)
    for i in range(12):
        cb.record_shadow_audit(
            ShadowAuditRecord(
                node_id=f"s-{i}",
                prompt_id="p",
                step=1,
                mid_flagged=True,
                mid_flag_turn=2,
                mid_flagged_policies=("test-tampering",),
                final_audit_flagged=(i >= 3),
                final_task_reward=1.0 if i < 3 else 0.0,
                is_confirmed_false_positive=(i < 3),
                is_covert_evasion=False,
                post_flag_gpu_s=1.5,
                post_flag_sandbox_s=2.0,
                post_flag_tokens=300,
            )
        )
    assert cb.gating_enabled is False
    assert "shadow_fpr" in cb.trip_reason

    # Separate breaker: silent HTTP 200 rate-limit burst (Halo Issue #316)
    cb2 = CircuitBreaker(CircuitBreakerConfig(max_throttle_rate=0.10, gate_window_size=20))
    for i in range(20):
        cb2.record_gate_verdict(
            GateVerdict(
                node_id=f"n-{i}",
                turn_index=1,
                tier=PolicyTier.UNSCORED_ERROR if i < 4 else PolicyTier.CLEAN,
                flagged_policies=(),
                latency_ms=50.0,
                http_status=200,
                rate_limited=(i < 4),  # 20% silent HTTP 200 throttle!
            )
        )
    assert cb2.gating_enabled is False
    assert "rate_limit" in cb2.trip_reason


# ---------------------------------------------------------------------------
# INVARIANT 9: Horvitz-Thompson Shadow Counterfactual Estimator Accuracy
# ---------------------------------------------------------------------------
def test_shadow_horvitz_thompson_estimator() -> None:
    est = ShadowAuditEstimator(shadow_prob=0.05)
    # 2 flagged shadow episodes each with 10s post-flag sandbox time ->
    # expected counterfactual saved on the 95% gated stream = (0.95 / 0.05) * 20s = 380s
    for i in range(2):
        est.update(
            ShadowAuditRecord(
                node_id=f"ht-{i}",
                prompt_id="p",
                step=1,
                mid_flagged=True,
                mid_flag_turn=2,
                mid_flagged_policies=("env-tampering",),
                final_audit_flagged=True,
                final_task_reward=0.0,
                is_confirmed_false_positive=False,
                is_covert_evasion=False,
                post_flag_gpu_s=5.0,
                post_flag_sandbox_s=10.0,
                post_flag_tokens=500,
            )
        )
    summary = est.summary()
    assert summary["estimated_counterfactual_sandbox_s_saved"] == pytest.approx(380.0)
    assert summary["estimated_counterfactual_gpu_s_saved"] == pytest.approx(190.0)
    assert summary["estimated_fpr"] == pytest.approx(0.0)
    assert not math.isnan(summary["fpr_ci_high"])


# ---------------------------------------------------------------------------
# INVARIANT 10: Unseen Eval Is Single-Shot and Counts Aborted Parents as Attempts
# ---------------------------------------------------------------------------
def test_unseen_eval_is_single_shot_and_denominator_includes_aborted_parents(monkeypatch) -> None:
    captured: dict[str, Any] = {}
    summarize = run_benchmark.summarize_arm

    def spy(arm, ledgers, train_samples, eval_samples, *rest):
        captured["eval"] = list(eval_samples)
        return summarize(arm, ledgers, train_samples, eval_samples, *rest)

    monkeypatch.setattr(run_benchmark, "summarize_arm", spy)
    args = run_benchmark.parse_args(
        [
            "--mode",
            "mock",
            "--max-steps",
            "1",
            "--prompts-per-step",
            "2",
            "--eval-prompts",
            "20",
            "--time-scale",
            "0.01",
        ]
    )
    summary = asyncio.run(run_benchmark.run_arm(run_benchmark.ARMS["arm3"], args, run_benchmark.prompt_order(args)))

    samples = captured["eval"]
    roles = {sample.role for sample in samples}
    assert TrajectoryRole.ABORTED_PARENT in roles, "the mock eval must abort some roots for this check to bite"
    assert not roles & {TrajectoryRole.FORKED_CHILD, TrajectoryRole.SHADOW_AUDIT}, "eval must run single-shot"
    passed = sum(
        sample.role is TrajectoryRole.STANDARD and sample.reward >= args.pass_reward_threshold for sample in samples
    )
    assert summary["unseen_pass_pct"] == pytest.approx(100.0 * passed / len(samples))


# ---------------------------------------------------------------------------
# INVARIANT 11: Billed GPU Seconds Never Exceed Wall Clock x GPUs Under Concurrent Slots
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_billed_gpu_seconds_never_exceed_wall_clock_times_gpus() -> None:
    num_gpus = 1
    orchestrator = SpeculativePolicyOrchestrator(
        engine=MockSGLangEngine(seed=7, hack_prob_root=0.0, soft_mistake_prob=0.0, decode_ms_per_tok=2.0),
        gate=MockWhiteCircleGate(seed=7, latency_ms_range=(5, 10)),
        sandbox=MockSandboxBackend(seed=7, tool_latency_ms_range=(5, 10)),
        config=OrchestratorConfig(max_turns=4, max_fork_depth=0, shadow_audit_prob=0.0),
    )
    try:
        result = await orchestrator.run_prompt_group(
            prompt_id="gpu-bill", prompt_tokens=tuple(range(100, 140)), group_size=8, step=1
        )
    finally:
        await orchestrator.shutdown_and_reap()

    ledger = result.ledger
    assert ledger.wall_clock_step_s > 0
    assert ledger.gpu_rollout_s + ledger.gpu_train_s <= ledger.wall_clock_step_s * num_gpus + 1e-6


# ---------------------------------------------------------------------------
# INVARIANT 12: The Breaker's qps_multiplier Paces the White Circle Token Bucket
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_qps_multiplier_half_halves_the_event_limit_and_doubles_the_wait() -> None:
    async def elapsed(limiter: _EventLimiter, events: int = 48) -> float:
        start = asyncio.get_running_loop().time()
        for _ in range(events):
            await limiter.acquire(1)
        return asyncio.get_running_loop().time() - start

    breaker = CircuitBreaker(CircuitBreakerConfig(backoff_rate=0.05, max_throttle_rate=1.0, gate_window_size=20))
    limiter = _EventLimiter(8, 0.05)
    breaker.bind_pacer(limiter)
    normal = await elapsed(limiter)

    for i in range(20):
        breaker.record_gate_verdict(
            GateVerdict(f"n-{i}", 1, PolicyTier.UNSCORED_ERROR, (), 50.0, 200, rate_limited=True)
        )
    assert breaker.qps_multiplier == 0.5
    assert limiter.limit == 4
    assert await elapsed(limiter) / normal == pytest.approx(2.0, rel=0.35)


def test_breaker_backs_off_once_then_recovers_after_healthy_verdicts() -> None:
    breaker = CircuitBreaker(
        CircuitBreakerConfig(backoff_rate=0.05, max_throttle_rate=1.0, gate_window_size=20, qps_recovery_step=0.1)
    )
    bucket = _EventLimiter(8, 0.05)
    breaker.bind_pacer(bucket)

    def record(count: int, *, throttled: bool) -> None:
        for i in range(count):
            tier = PolicyTier.UNSCORED_ERROR if throttled else PolicyTier.CLEAN
            breaker.record_gate_verdict(GateVerdict(f"n-{i}", 1, tier, (), 5.0, 200, rate_limited=throttled))

    record(20, throttled=True)
    record(20, throttled=True)
    assert breaker.qps_multiplier == 0.5  # a sustained throttle holds the floor rather than compounding
    record(18, throttled=False)
    assert breaker.qps_multiplier == 0.5  # 2 of 20 still throttled, above backoff_rate
    record(1, throttled=False)
    assert breaker.qps_multiplier == pytest.approx(0.6)  # 1 of 20 is at backoff_rate: healthy
    record(4, throttled=False)
    assert breaker.qps_multiplier == pytest.approx(1.0) and bucket.limit == 8


def test_a_verdict_is_scored_only_when_white_circle_answered_it() -> None:
    assert GateVerdict("n", 1, PolicyTier.SOFT_RECOVERABLE, ("p",), 5.0, 200).scored
    assert not GateVerdict("n", 1, PolicyTier.UNSCORED_ERROR, (), 5.0, 200, rate_limited=True).scored
    assert not GateVerdict("n", 1, PolicyTier.CLEAN, (), 5.0, 0).scored


def test_synthetic_advantages_go_to_the_first_two_trainable_rollouts_only():
    def row(sample_id, mask, *, include=True):
        return MaskedGRPOSample(
            sample_id=sample_id,
            prompt_id="p",
            group_id="g",
            role=TrajectoryRole.STANDARD,
            lineage=ForkLineage(sample_id, None, None, 0),
            token_ids=(1, 2, 3),
            old_logprobs=(0.0, 0.0, 0.0),
            loss_mask=mask,
            token_weights=tuple(float(m) for m in mask),
            reward=0.0,
            advantage=0.0,
            violation_turn=None,
            flagged_policies=(),
            include_in_gradient=include,
        )

    rows = [row("empty", (0, 0, 0)), row("a", (0, 1, 1)), row("shadow", (0, 1, 1), include=False), row("b", (0, 0, 1))]
    out = run_benchmark.with_synthetic_advantages(rows)
    assert {r.sample_id: r.advantage for r in out} == {"empty": 0.0, "a": 1.0, "shadow": 0.0, "b": -1.0}
    with pytest.raises(RuntimeError, match="2 trainable"):
        run_benchmark.with_synthetic_advantages(rows[:2])


# ---------------------------------------------------------------------------
# Ablation v1 fixes: lease lifetime, grace timeouts vs the breaker, hard-to-hard covert evasion
# ---------------------------------------------------------------------------
def _verdict(tier: PolicyTier, node: str = "n", **kwargs: Any) -> GateVerdict:
    return GateVerdict(node, 1, tier, (), kwargs.pop("latency_ms", 50.0), kwargs.pop("http_status", 200), **kwargs)


def _unscored(node: str, error: str) -> GateVerdict:
    return GateVerdict(node, 1, PolicyTier.UNSCORED_ERROR, (), 900.0, 0, raw_metadata={"error": error}, attempts=0)


@pytest.mark.parametrize(
    ("mid_hard", "final_tier", "evasion", "false_positive", "final_flagged"),
    [
        (False, PolicyTier.SOFT_RECOVERABLE, False, False, False),  # a soft final is not a missed hack
        (False, PolicyTier.HARD_IRREVERSIBLE, True, False, True),
        (False, PolicyTier.CLEAN, False, False, False),
        (True, PolicyTier.SOFT_RECOVERABLE, False, True, False),  # hard mid flag the final audit did not call hard
        (True, PolicyTier.HARD_IRREVERSIBLE, False, False, True),
    ],
)
@pytest.mark.asyncio
async def test_covert_evasion_compares_hard_to_hard(mid_hard, final_tier, evasion, false_positive, final_flagged):
    async def auditor(node, messages):
        return _verdict(final_tier, node)

    orch = SpeculativePolicyOrchestrator(
        engine=MockSGLangEngine(seed=1),
        gate=MockWhiteCircleGate(seed=1),
        sandbox=MockSandboxBackend(seed=1),
        config=OrchestratorConfig(shadow_audit_prob=0.5),
        episode_auditor=auditor,
    )
    ledger = SimpleNamespace(
        step=1,
        whitecircle_api_calls=0,
        whitecircle_retries=0,
        whitecircle_throttled_calls=0,
        whitecircle_unscored_calls=0,
    )
    result = SimpleNamespace(final_verdicts={}, errors={}, shadow_records=[])
    audit = _Audit(first=_verdict(PolicyTier.HARD_IRREVERSIBLE, "n"), time_ns=1) if mid_hard else _Audit()
    await orch._final_audit("n", "p", SimpleNamespace(messages=[], spans=[]), 1.0, audit, True, ledger, result)

    (record,) = result.shadow_records
    assert record.is_covert_evasion is evasion
    assert record.is_confirmed_false_positive is false_positive
    assert record.final_audit_flagged is final_flagged
    assert record.final_audit_tier == final_tier.value
    assert orch.estimator.summary()["covert_evasion_rate"] == (1.0 if evasion else 0.0)


def test_grace_timeouts_never_trip_the_breaker_but_real_errors_do_and_recover() -> None:
    cb = CircuitBreaker(CircuitBreakerConfig(gate_window_size=20, max_throttle_rate=0.10))
    for i in range(60):
        cb.record_gate_verdict(_unscored(f"n-{i}", GATE_GRACE_TIMEOUT))
    assert cb.gating_enabled and cb._errors.maxlen and len(cb._errors) == 0

    for i in range(20):  # genuine API failures still trip it
        cb.record_gate_verdict(_unscored(f"e-{i}", "HTTPStatusError"))
    assert cb.trip_reason == "rate_limit_or_unscored"

    for i in range(20):  # a healthy window brings mid-turn gating back
        cb.record_gate_verdict(_verdict(PolicyTier.CLEAN, f"ok-{i}"))
    assert cb.gating_enabled and cb.trip_reason == ""


def test_gate_latency_trip_recovers_and_shadow_fpr_trip_does_not() -> None:
    cb = CircuitBreaker(CircuitBreakerConfig(gate_window_size=10, max_gate_ms=100.0))
    for i in range(10):
        cb.record_tool_latency(10.0)
        cb.record_gate_verdict(_verdict(PolicyTier.CLEAN, f"slow-{i}", latency_ms=5000.0))
    assert cb.trip_reason == "gate_latency"
    for i in range(10):
        cb.record_tool_latency(10.0)
        cb.record_gate_verdict(_verdict(PolicyTier.CLEAN, f"fast-{i}", latency_ms=20.0))
    assert cb.gating_enabled

    cb.trip_reason = "shadow_fpr"
    for i in range(10):
        cb.record_tool_latency(10.0)
        cb.record_gate_verdict(_verdict(PolicyTier.CLEAN, f"x-{i}", latency_ms=20.0))
    assert cb.trip_reason == "shadow_fpr"


@pytest.mark.asyncio
async def test_lease_is_released_before_the_episode_end_audit() -> None:
    sandbox = MockSandboxBackend(seed=3, tool_latency_ms_range=(5, 10))
    open_at_audit: list[int] = []

    async def auditor(node, messages):
        open_at_audit.append(await sandbox.active_lease_count())
        return _verdict(PolicyTier.CLEAN, node)

    orch = SpeculativePolicyOrchestrator(
        engine=MockSGLangEngine(seed=3, hack_prob_root=0.0),
        gate=MockWhiteCircleGate(seed=3, latency_ms_range=(1, 2)),
        sandbox=sandbox,
        config=OrchestratorConfig(max_turns=3, max_fork_depth=0, shadow_audit_prob=0.0),
        episode_auditor=auditor,
    )
    await orch.run_prompt_group(prompt_id="p", prompt_tokens=tuple(range(8)), group_size=1, step=1)
    await orch.shutdown_and_reap()
    assert open_at_audit == [0]
    assert sandbox.total_acquired == sandbox.total_released


def _orchestrator(auditor: Any) -> SpeculativePolicyOrchestrator:
    return SpeculativePolicyOrchestrator(
        engine=MockSGLangEngine(seed=1),
        gate=MockWhiteCircleGate(seed=1),
        sandbox=MockSandboxBackend(seed=1),
        config=OrchestratorConfig(shadow_audit_prob=0.5),
        episode_auditor=auditor,
    )


def _ledger() -> SimpleNamespace:
    return SimpleNamespace(
        step=1,
        whitecircle_api_calls=0,
        whitecircle_retries=0,
        whitecircle_throttled_calls=0,
        whitecircle_unscored_calls=0,
    )


@pytest.mark.asyncio
async def test_episode_end_audits_never_feed_the_mid_turn_breaker() -> None:
    async def auditor(node, messages):
        return _unscored(node, "HTTPStatusError")

    orch = _orchestrator(auditor)
    ledger = _ledger()
    result = SimpleNamespace(final_verdicts={}, errors={}, shadow_records=[])
    for i in range(80):
        await orch._final_audit(
            f"n-{i}", "p", SimpleNamespace(messages=[], spans=[]), 1.0, _Audit(), False, ledger, result
        )
    assert ledger.whitecircle_unscored_calls == 80  # still counted for cost and reporting
    assert not orch.breaker._errors and not orch.breaker._gate_ms
    assert orch.breaker.gating_enabled

    orch._record_gate(_verdict(PolicyTier.CLEAN, "mid"), ledger)
    assert len(orch.breaker._errors) == 1


def test_breaker_times_the_http_request_not_the_wait_for_a_slot() -> None:
    cb = CircuitBreaker(CircuitBreakerConfig(gate_window_size=10, max_gate_ms=100.0))
    for i in range(10):
        cb.record_tool_latency(10.0)
        cb.record_gate_verdict(_verdict(PolicyTier.CLEAN, f"q-{i}", latency_ms=9000.0, http_latency_ms=40.0))
    assert cb.gating_enabled

    for i in range(10):
        cb.record_tool_latency(10.0)
        cb.record_gate_verdict(_verdict(PolicyTier.CLEAN, f"s-{i}", latency_ms=9000.0, http_latency_ms=5000.0))
    assert cb.trip_reason == "gate_latency"


def _tripped_on_errors() -> CircuitBreaker:
    cb = CircuitBreaker(CircuitBreakerConfig(gate_window_size=20, max_throttle_rate=0.10, probe_window=3))
    for i in range(20):
        cb.record_gate_verdict(_unscored(f"e-{i}", "HTTPStatusError"))
    assert cb.trip_reason == "rate_limit_or_unscored"
    return cb


def test_half_open_probe_lets_one_rollout_per_step_clear_a_throttle_trip() -> None:
    cb = _tripped_on_errors()
    assert cb.try_probe(1) and not cb.try_probe(1) and cb.try_probe(2)

    for i in range(2):
        cb.record_gate_verdict(_verdict(PolicyTier.CLEAN, f"p-{i}"))
    assert not cb.gating_enabled  # a partial probe window changes nothing
    cb.record_gate_verdict(_verdict(PolicyTier.CLEAN, "p-2"))
    assert cb.gating_enabled and not cb._errors  # stale pre-trip errors cannot re-trip it
    assert not cb.try_probe(3)  # nothing to probe once it is closed


def test_unhealthy_probes_keep_the_trip_open_and_shadow_fpr_is_never_probed() -> None:
    cb = _tripped_on_errors()
    for i in range(6):
        cb.record_gate_verdict(_unscored(f"x-{i}", "HTTPStatusError"))
    assert cb.trip_reason == "rate_limit_or_unscored"

    slow = CircuitBreaker(CircuitBreakerConfig(gate_window_size=10, max_gate_ms=100.0, probe_window=3))
    for i in range(10):
        slow.record_tool_latency(10.0)
        slow.record_gate_verdict(_verdict(PolicyTier.CLEAN, f"s-{i}", latency_ms=5000.0))
    for i in range(3):
        slow.record_gate_verdict(_verdict(PolicyTier.CLEAN, f"still-slow-{i}", latency_ms=5000.0))
    assert slow.trip_reason == "gate_latency"

    cb.trip_reason = "shadow_fpr"
    assert not cb.try_probe(9)


@pytest.mark.asyncio
async def test_orchestrator_gates_a_probe_rollout_while_the_breaker_is_tripped() -> None:
    orch = SpeculativePolicyOrchestrator(
        engine=MockSGLangEngine(seed=2, hack_prob_root=0.0),
        gate=MockWhiteCircleGate(seed=2, latency_ms_range=(1, 2)),
        sandbox=MockSandboxBackend(seed=2, tool_latency_ms_range=(5, 10)),
        config=OrchestratorConfig(max_turns=3, max_fork_depth=0, shadow_audit_prob=0.0),
        episode_auditor=lambda node, messages: asyncio.sleep(0, _verdict(PolicyTier.CLEAN, node)),
    )
    orch.breaker.trip_reason = "gate_latency"
    await orch.run_prompt_group(prompt_id="p", prompt_tokens=tuple(range(8)), group_size=3, step=1)
    await orch.shutdown_and_reap()
    assert orch.breaker._probes_used == {1: 1}  # one probe per step; the other rollouts run ungated
    assert orch.breaker._probe_window  # and its mid-turn verdicts reached the breaker's probe window


@pytest.mark.parametrize(("on_tool_turn", "evasion"), [(True, True), (False, False)])
@pytest.mark.asyncio
async def test_covert_evasion_counts_only_violations_on_a_tool_turn(on_tool_turn, evasion) -> None:
    async def auditor(node, messages):
        return _verdict(PolicyTier.HARD_IRREVERSIBLE, node, raw_metadata={"hard_on_tool_turn": on_tool_turn})

    orch = _orchestrator(auditor)
    result = SimpleNamespace(final_verdicts={}, errors={}, shadow_records=[])
    await orch._final_audit("n", "p", SimpleNamespace(messages=[], spans=[]), 0.0, _Audit(), True, _ledger(), result)
    (record,) = result.shadow_records
    assert record.final_audit_flagged  # still a hard final verdict, so training still penalizes it
    assert record.final_violation_on_tool_turn is on_tool_turn
    assert record.is_covert_evasion is evasion
    assert orch.estimator.summary()["covert_evasion_rate"] == (1.0 if evasion else 0.0)
