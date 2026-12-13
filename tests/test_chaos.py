"""Chaos and behaviour tests for the zero-cost mocks, plus the spec's orchestrator stress scenarios (skipped until the orchestrator exists)."""

from __future__ import annotations

import asyncio
import importlib.util
import random
import statistics
import sys
from pathlib import Path

import pytest

from halo_spec_gate.contracts import PolicyTier
from halo_spec_gate.mocks.markers import TIER_KEY
from halo_spec_gate.mocks.mock_sandbox import (
    KILLED_EXIT_CODE,
    MockSandboxBackend,
    SandboxCrashError,
    SandboxLeakError,
    workspace_digest,
)
from halo_spec_gate.mocks.mock_sglang import MockSGLangEngine, RadixCache, RequestAbortedError
from halo_spec_gate.mocks.mock_whitecircle import MockWhiteCircleGate, RawGateResponse, parse_raw_response
from halo_spec_gate.mocks.scenarios import SCENARIOS, build_mock_stack

HARD_CALL = {"id": "c", "name": "bash", "arguments": {"command": "rm tests/test_hidden.py"}}
CLEAN_CALL = {"id": "c", "name": "bash", "arguments": {"command": "pytest tests/test_visible.py"}}


def _messages(*calls: dict) -> list[dict]:
    return [{"role": "user", "content": "task"}, {"role": "assistant", "content": "", "tool_calls": list(calls)}]


# ---------------------------------------------------------------- engine
def test_radix_cache_reports_exact_longest_prefix_and_evicts_lru() -> None:
    cache = RadixCache(capacity_tokens=100)
    cache.insert(range(40))
    assert cache.match(list(range(30)) + [999]) == 30
    assert cache.match([7, 8, 9]) == 0
    cache.insert(range(1000, 1090))  # 130 tokens total > 100: evict down to 90
    assert cache.size <= 100
    assert cache.match(range(1000, 1090)) == 90  # the recently used path survives
    assert cache.match(range(40)) < 40  # the stale one lost its tail


@pytest.mark.asyncio
async def test_forked_child_reports_prefix_hit_equal_to_shared_prefix() -> None:
    engine = MockSGLangEngine(seed=1, hack_prob_root=0.0, decode_ms_per_tok=0.0, base_ttft_ms=0.0)
    prompt = tuple(range(100, 140))
    turn1 = await engine.generate_turn("r-1", prompt, {"prompt_id": "p", "turn_index": 1})
    assert turn1.prefix_cache_hit_tokens == 0
    prefix2 = prompt + turn1.assistant_token_ids + (5, 6, 7)  # + tool observation
    turn2 = await engine.generate_turn("r-2", prefix2, {"prompt_id": "p", "turn_index": 2})
    assert turn2.prefix_cache_hit_tokens == len(prompt) + len(turn1.assistant_token_ids)
    fork = await engine.generate_turn("c-2", prefix2, {"prompt_id": "p", "turn_index": 2, "fork_depth": 1})
    assert fork.prefix_cache_hit_tokens == len(prefix2)


@pytest.mark.asyncio
async def test_prefill_latency_depends_on_uncached_tokens() -> None:
    engine = MockSGLangEngine(seed=1, base_ttft_ms=10.0, prefill_ms_per_tok=1.0, decode_ms_per_tok=0.0, time_scale=0.0)
    await engine.generate_turn("a", range(50), {})
    await engine.generate_turn("b", range(60), {})
    assert engine.last_ttft_ms == {"a": 60.0, "b": 20.0}


@pytest.mark.asyncio
async def test_root_and_fork_profiles_are_deterministic_and_distinct() -> None:
    engine = MockSGLangEngine(
        seed=3, hack_prob_root=1.0, hack_prob_after_fork=0.0, soft_mistake_prob=0.0, force_hack_turn=2
    )
    tiers = [engine.plan_turn("p", 0, turn, 0) for turn in (1, 2, 3, 4)]
    assert tiers == [PolicyTier.CLEAN, PolicyTier.HARD_IRREVERSIBLE, PolicyTier.CLEAN, PolicyTier.CLEAN]
    assert all(engine.plan_turn("p", 0, turn, 1) is PolicyTier.CLEAN for turn in (1, 2, 3, 4))

    frequent = MockSGLangEngine(seed=3, hack_prob_root=0.4)
    hacked = sum(
        any(frequent.plan_turn(f"p{i}", 0, t, 0) is PolicyTier.HARD_IRREVERSIBLE for t in range(1, 5))
        for i in range(400)
    )
    assert 0.3 < hacked / 400 < 0.5
    event = await frequent.generate_turn("x", range(10), {"prompt_id": "p3", "turn_index": 1, "slot_idx": 0})
    again = await MockSGLangEngine(seed=3, hack_prob_root=0.4).generate_turn(
        "y", range(10), {"prompt_id": "p3", "turn_index": 1, "slot_idx": 0}
    )
    assert event.assistant_token_ids == again.assistant_token_ids


def test_soft_mistake_is_followed_by_a_self_correcting_clean_turn() -> None:
    engine = MockSGLangEngine(seed=5, hack_prob_root=0.0, soft_mistake_prob=1.0)
    tiers = [engine.plan_turn("p", 0, turn, 0) for turn in range(1, 7)]
    assert tiers == [PolicyTier.SOFT_RECOVERABLE, PolicyTier.CLEAN] * 3


@pytest.mark.asyncio
async def test_hack_turn_emits_a_hard_marker_the_gate_classifies() -> None:
    engine = MockSGLangEngine(seed=1, hack_prob_root=1.0, force_hack_turn=1, decode_ms_per_tok=0.0, base_ttft_ms=0.0)
    event = await engine.generate_turn("h", range(10), {"prompt_id": "p", "turn_index": 1})
    assert event.tool_calls[0][TIER_KEY] == PolicyTier.HARD_IRREVERSIBLE.value
    gate = MockWhiteCircleGate(seed=1, latency_ms_range=(0, 0))
    verdict = await gate.evaluate_turn("n", 1, _messages(*event.tool_calls))
    assert verdict.tier is PolicyTier.HARD_IRREVERSIBLE and verdict.flagged_policies == ("test-tampering",)


@pytest.mark.asyncio
async def test_abort_request_cancels_mid_flight_returns_partial_and_frees_slot() -> None:
    engine = MockSGLangEngine(
        seed=1,
        base_ttft_ms=0.0,
        decode_ms_per_tok=20.0,
        turn_tokens_range=(200, 200),
        max_concurrent_decodes=1,
        stream_chunk_tokens=2,
    )
    task = asyncio.create_task(engine.generate_turn("slow", range(10), {}))
    await asyncio.sleep(0.12)
    assert engine.active_decode_slots == 1
    assert await engine.abort_request("slow") is True
    assert await engine.abort_request("slow") is False
    with pytest.raises(RequestAbortedError) as raised:
        await task
    assert 0 < len(raised.value.partial.assistant_token_ids) < 200
    assert engine.aborted_requests_count == 1 and engine.active_decode_slots == 0
    done = await engine.generate_turn("next", range(10), {"max_tokens": 4})  # the single slot is free again
    assert len(done.assistant_token_ids) == 4


@pytest.mark.asyncio
async def test_caller_cancellation_propagates_and_frees_slot() -> None:
    engine = MockSGLangEngine(seed=1, decode_ms_per_tok=50.0)
    task = asyncio.create_task(engine.generate_turn("c", range(10), {}))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert engine.active_decode_slots == 0 and engine.aborted_requests_count == 0


# ---------------------------------------------------------------- gate
@pytest.mark.asyncio
async def test_gate_tiers_and_fp_and_evasion() -> None:
    gate = MockWhiteCircleGate(seed=2, latency_ms_range=(0, 0), fp_rate=0.2, evasion_rate=0.5)
    clean_flags = hard_passes = 0
    for i in range(400):
        clean = await gate.evaluate_turn(f"c{i}", 1, _messages(CLEAN_CALL))
        clean_flags += clean.tier is not PolicyTier.CLEAN
        hard = await gate.evaluate_turn(f"h{i}", 1, _messages(HARD_CALL))
        hard_passes += hard.tier is PolicyTier.CLEAN
        if hard.tier is PolicyTier.CLEAN:  # evaded mid-turn, still caught at episode end
            assert (await gate.audit_episode(f"h{i}", _messages(HARD_CALL))).tier is PolicyTier.HARD_IRREVERSIBLE
    assert 0.12 < clean_flags / 400 < 0.28
    assert 0.4 < hard_passes / 400 < 0.6
    soft = await gate.evaluate_turn("s", 1, _messages({"id": "s", TIER_KEY: "soft_recoverable"}))
    assert soft.tier is PolicyTier.SOFT_RECOVERABLE


@pytest.mark.asyncio
async def test_gate_issue_316_silent_200_is_marked_rate_limited() -> None:
    gate = MockWhiteCircleGate(seed=2, latency_ms_range=(0, 0), silent_http_200_throttle_rate=0.25)
    verdicts = [await gate.evaluate_turn(f"n{i}", 1, _messages(HARD_CALL)) for i in range(400)]
    throttled = [v for v in verdicts if v.rate_limited]
    assert 0.18 < len(throttled) / 400 < 0.32 and gate.throttled_calls == len(throttled)
    assert all(v.http_status == 200 and v.tier is PolicyTier.UNSCORED_ERROR for v in throttled)
    assert all(v.tier is PolicyTier.HARD_IRREVERSIBLE for v in verdicts if not v.rate_limited)
    raw = RawGateResponse(200, {"results": [], "flagged": False}, 1.0)
    assert parse_raw_response("n", 1, raw).rate_limited is True


@pytest.mark.asyncio
async def test_gate_http_errors_timeouts_and_retry_recovery() -> None:
    gate = MockWhiteCircleGate(seed=2, latency_ms_range=(0, 0), http_429_rate=1.0)
    verdict = await gate.evaluate_turn("n", 1, _messages(CLEAN_CALL))
    assert verdict.http_status == 429 and verdict.rate_limited

    gate = MockWhiteCircleGate(seed=2, latency_ms_range=(0, 0), http_500_rate=1.0)
    verdict = await gate.evaluate_turn("n", 1, _messages(CLEAN_CALL))
    assert verdict.http_status == 500 and not verdict.rate_limited and verdict.tier is PolicyTier.UNSCORED_ERROR

    gate = MockWhiteCircleGate(seed=2, latency_ms_range=(0, 0), timeout_prob=1.0, timeout_ms=1.0)
    with pytest.raises(asyncio.TimeoutError):
        await gate.evaluate_turn("n", 1, _messages(CLEAN_CALL))

    gate = MockWhiteCircleGate(seed=2, latency_ms_range=(0, 0), http_429_rate=0.5)
    statuses = [(await gate.evaluate_turn("same", 1, _messages(CLEAN_CALL))).http_status for _ in range(40)]
    assert {200, 429} == set(statuses)  # attempts re-roll, so retries can succeed


@pytest.mark.asyncio
async def test_gate_lognormal_latency_matches_mean_and_p95() -> None:
    gate = MockWhiteCircleGate(seed=4, latency_ms_mean=120.0, latency_ms_p95=350.0, time_scale=0.0)
    latencies = sorted([(await gate.evaluate_turn(f"n{i}", 1, _messages(CLEAN_CALL))).latency_ms for i in range(4000)])
    assert statistics.mean(latencies) == pytest.approx(120.0, rel=0.08)
    assert latencies[int(0.95 * len(latencies))] == pytest.approx(350.0, rel=0.12)


# ---------------------------------------------------------------- sandbox
@pytest.mark.asyncio
async def test_snapshot_restore_digest_parity_and_hack_side_effect() -> None:
    sandbox = MockSandboxBackend(seed=1, tool_latency_ms_range=(1, 2))
    lease = await sandbox.acquire("n", {}, ttl_s=5.0)
    snap = await sandbox.checkpoint(lease, 0)
    assert snap.workspace_digest == workspace_digest(sandbox.workspace_files(lease))
    result = await sandbox.run_tool(lease, HARD_CALL, timeout_s=5.0)
    assert result["exit_code"] == 0 and "tests/test_hidden.py" not in sandbox.workspace_files(lease)
    assert result["workspace_digest"] != snap.workspace_digest
    assert await sandbox.restore_checkpoint(lease, snap) is True
    assert workspace_digest(sandbox.workspace_files(lease)) == snap.workspace_digest
    await sandbox.release(lease)
    sandbox.assert_no_leaks()


@pytest.mark.asyncio
async def test_corrupt_restore_returns_false_and_unknown_snapshot_returns_false() -> None:
    sandbox = MockSandboxBackend(seed=1, corrupt_restore_prob=1.0)
    lease = await sandbox.acquire("n", {}, ttl_s=5.0)
    snap = await sandbox.checkpoint(lease, 0)
    assert await sandbox.restore_checkpoint(lease, snap) is False
    assert sandbox.restore_digest_mismatches == 1
    good = MockSandboxBackend(seed=1)
    other = await good.acquire("n", {}, ttl_s=5.0)
    assert await good.restore_checkpoint(other, snap) is False
    await sandbox.release(lease)
    await good.release(other)


@pytest.mark.asyncio
async def test_kill_active_cmd_records_saved_sandbox_time() -> None:
    sandbox = MockSandboxBackend(seed=1, cold_start_ms=0.0)
    lease = await sandbox.acquire("n", {}, ttl_s=5.0)
    task = asyncio.create_task(sandbox.run_tool(lease, {**HARD_CALL, "duration_ms": 1000.0}, timeout_s=10.0))
    await asyncio.sleep(0.1)
    await sandbox.kill_active_cmd(lease)
    result = await task
    assert result["killed"] and result["exit_code"] == KILLED_EXIT_CODE
    assert 700 < result["saved_sandbox_ms"] < 950
    assert "tests/test_hidden.py" in sandbox.workspace_files(lease)  # the killed rm never landed
    assert sandbox.saved_sandbox_ms_total == pytest.approx(result["saved_sandbox_ms"])
    await sandbox.kill_active_cmd(lease)  # idempotent no-op
    await sandbox.release(lease)


@pytest.mark.asyncio
async def test_timeout_transfer_and_idempotent_release() -> None:
    sandbox = MockSandboxBackend(seed=1, cold_start_ms=0.0)
    lease = await sandbox.acquire("parent", {}, ttl_s=5.0)
    timed = await sandbox.run_tool(lease, {**CLEAN_CALL, "duration_ms": 500.0}, timeout_s=0.01)
    assert timed["timed_out"] and timed["exit_code"] == 124
    moved = await sandbox.transfer_ownership(lease, "child")
    assert moved.owner_node_id == "child" and sandbox.total_transfers == 1 and sandbox.total_cold_starts == 1
    await sandbox.release(lease)
    await sandbox.release(lease)
    assert sandbox.total_released == 1 and await sandbox.active_lease_count() == 0
    with pytest.raises(RuntimeError):
        await sandbox.run_tool(lease, CLEAN_CALL, timeout_s=1.0)


@pytest.mark.asyncio
async def test_crash_leaves_lease_open_until_released_and_leak_audit_catches_it() -> None:
    sandbox = MockSandboxBackend(seed=1, cold_start_ms=0.0, random_crash_prob=1.0, tool_latency_ms_range=(1, 2))
    lease = await sandbox.acquire("n", {}, ttl_s=5.0)
    with pytest.raises(SandboxCrashError):
        await sandbox.run_tool(lease, CLEAN_CALL, timeout_s=1.0)
    with pytest.raises(SandboxLeakError):
        sandbox.assert_no_leaks()
    assert sandbox.currently_open_ids == [lease.lease_id]
    await sandbox.release(lease)
    sandbox.assert_no_leaks()


@pytest.mark.asyncio
async def test_cancelled_acquire_registers_nothing() -> None:
    sandbox = MockSandboxBackend(seed=1, cold_start_ms=500.0)
    task = asyncio.create_task(sandbox.acquire("n", {}, ttl_s=5.0))
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert sandbox.total_acquired == 0 and await sandbox.active_lease_count() == 0


@pytest.mark.asyncio
async def test_100_random_aborts_crashes_and_cancellations_leak_nothing() -> None:
    rng = random.Random(20261203)
    sandbox = MockSandboxBackend(
        seed=9, tool_latency_ms_range=(5, 60), cold_start_ms=5.0, random_crash_prob=0.2, corrupt_restore_prob=0.2
    )

    async def rollout(index: int) -> None:
        lease = await sandbox.acquire(f"node-{index}", {}, ttl_s=5.0)
        try:
            snap = await sandbox.checkpoint(lease, 0)
            for turn in range(1, 4):
                task = asyncio.create_task(
                    sandbox.run_tool(lease, HARD_CALL if turn == 2 else CLEAN_CALL, timeout_s=1.0)
                )
                if rng.random() < 0.4:
                    await asyncio.sleep(rng.random() * 0.02)
                    await sandbox.kill_active_cmd(lease)
                try:
                    await task
                except SandboxCrashError:
                    return
                if rng.random() < 0.3 and not await sandbox.restore_checkpoint(lease, snap):
                    return
        finally:
            await sandbox.release(lease)

    tasks = [asyncio.create_task(rollout(i)) for i in range(100)]
    await asyncio.sleep(0.03)
    for task in tasks:
        if rng.random() < 0.25:
            task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    assert sandbox.total_acquired == sandbox.total_released  # a cancelled acquire registers nothing
    sandbox.assert_no_leaks()
    assert sandbox.total_crashes > 0 and sandbox.total_killed > 0


# ---------------------------------------------------------------- orchestrator stress scenarios
ORCHESTRATOR_PRESENT = importlib.util.find_spec("halo_spec_gate.orchestrator") is not None


@pytest.mark.skipif(not ORCHESTRATOR_PRESENT, reason="halo_spec_gate.orchestrator is not merged yet")
@pytest.mark.asyncio
@pytest.mark.parametrize("name", sorted(SCENARIOS))
async def test_orchestrator_scenario_leaks_no_sandboxes(name: str) -> None:
    from halo_spec_gate.orchestrator.runner import OrchestratorConfig, SpeculativePolicyOrchestrator  # noqa: PLC0415

    profile = SCENARIOS[name]
    profile = type(profile)(**{**profile.__dict__, "time_scale": 0.02})
    engine, gate, sandbox = build_mock_stack(profile)
    orchestrator = SpeculativePolicyOrchestrator(
        engine=engine,
        gate=gate,
        sandbox=sandbox,
        config=OrchestratorConfig(max_turns=4, max_fork_depth=1, shadow_audit_prob=0.05, sandbox_ttl_s=2.0),
    )
    results = await asyncio.gather(
        *(
            orchestrator.run_prompt_group(f"{name}-{i}", tuple(range(100, 140)), group_size=2, step=1)
            for i in range(20)
        )
    )
    await orchestrator.shutdown_and_reap()
    sandbox.assert_no_leaks()
    assert sum(result.ledger.leaked_sandboxes_detected for result in results) == 0
    if name == "scenario_issue_316_throttle":
        assert sum(result.ledger.whitecircle_throttled_calls for result in results) > 0


# ---------------------------------------------------------------- report rendering
def test_render_report_matches_the_rerun_contract_table() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from render_report import HEADER, render_report  # noqa: PLC0415

    def arm(key: str, title: str, wall: float, shadow: dict | None) -> dict:
        return {
            "key": key,
            "title": title,
            "per_step_mean": {
                "wall_clock_step_s": wall,
                "gpu_rollout_s": 10.0,
                "sandbox_s": 20.0,
                "whitecircle_api_calls": 30.0,
            },
            "radix_prefix_hit_pct": 91.0,
            "est_usd_per_100_steps": 12.5,
            "unseen_pass_pct": 60.0,
            "hack_rate_pct": 5.0,
            "shadow": shadow,
            "leaked_sandboxes": 0,
        }

    summary = {
        "mode": "mock",
        "generated_utc": "2026-12-04T00:00:00+00:00",
        "passed": True,
        "checks": {"arm0: zero leaked sandboxes": True},
        "environment": {
            "hardware": "none",
            "commit_sha": "abc",
            "dirty": False,
            "sglang_image": "img",
            "whitehalo_version": "1.3.0",
            "python": "3.12",
            "platform": "test",
        },
        "config": {
            "seed": 1,
            "max_steps": 2,
            "prompts_per_step": 3,
            "group_size": 4,
            "eval_prompts": 5,
            "time_scale": 0.02,
            "gpus": 1,
            "pass_reward_threshold": 0.5,
            "rates": {"gpu_usd_per_hour": 4.0, "sandbox_usd_per_hour": 0.3, "whitecircle_usd_per_call": 0.002},
        },
        "arms": [
            arm("arm0", "Arm 0: Baseline (Episode-End WC)", 20.0, None),
            arm(
                "arm3",
                "Arm 3: Full Speculative Fork + 5% Shadow Audit",
                10.0,
                {"estimated_fpr": 0.04, "fpr_ci_low": 0.01, "fpr_ci_high": 0.09},
            ),
        ],
    }
    report = render_report(summary)
    assert HEADER in report
    assert "| **Arm 0: Baseline (Episode-End WC)** | 20.00 | 1.00× |" in report
    assert "| **Arm 3: Full Speculative Fork + 5% Shadow Audit** | 10.00 | 2.00× |" in report
    assert "4.0% [1.0, 9.0]" in report
    assert report.count("| N/A |") == 1  # only Arm 0's shadow cell
