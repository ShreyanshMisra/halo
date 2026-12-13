"""Lineage-level checks against the competition's local adapter fixtures."""

import asyncio

import pytest

from halo_spec_gate.circuit_breaker import CircuitBreakerConfig
from halo_spec_gate.contracts import NodeState, TrajectoryRole
from halo_spec_gate.mocks.mock_sandbox import MockSandboxBackend
from halo_spec_gate.mocks.mock_sglang import MockSGLangEngine
from halo_spec_gate.mocks.mock_whitecircle import MockWhiteCircleGate
from halo_spec_gate.orchestrator.runner import OrchestratorConfig, SpeculativePolicyOrchestrator


def stack(probability, **config):
    sandbox = MockSandboxBackend(time_scale=0)
    engine = MockSGLangEngine(
        hack_prob_root=1, force_hack_turn=2, hack_prob_after_fork=1, soft_mistake_prob=0, time_scale=0
    )
    gate = MockWhiteCircleGate(fp_rate=0, time_scale=0)
    orch = SpeculativePolicyOrchestrator(
        engine, gate, sandbox, OrchestratorConfig(shadow_audit_prob=probability, max_turns=3, **config)
    )
    return orch, sandbox


@pytest.mark.asyncio
async def test_second_serial_fork_reuses_the_same_container_and_clean_prefix():
    orch, sandbox = stack(0, max_fork_depth=2, breaker=CircuitBreakerConfig(max_step_fork_ratio=1))
    try:
        result = await orch.run_prompt_group("nested", (1,), 1, 1)
        assert not result.errors
        assert [s.lineage.fork_depth for s in result.samples] == [0, 1, 2]
        parent, child, last = result.samples
        assert last.lineage.parent_node_id == child.sample_id
        length = last.lineage.shared_prefix_token_len
        assert length > 1
        assert last.token_ids[:length] == child.token_ids[:length] == parent.token_ids[:length]
        assert sandbox.total_transfers == 2
        assert sandbox.total_cold_starts == sandbox.total_released == 1
    finally:
        await orch.shutdown_and_reap()


@pytest.mark.asyncio
async def test_flagged_shadow_runs_to_final_audit_with_no_training_credit():
    orch, sandbox = stack(1)
    try:
        result = await orch.run_prompt_group("shadow", (1,), 1, 1)
        assert not result.errors
        (sample,) = result.samples
        (record,) = result.shadow_records
        assert sample.role is TrajectoryRole.SHADOW_AUDIT and not sample.include_in_gradient
        assert not any(sample.loss_mask) and not any(sample.token_weights)
        assert record.mid_flag_turn == 2 and record.final_audit_flagged
        assert record.post_flag_tokens > 0 and record.post_flag_gpu_s > 0
        assert sandbox.total_transfers == 0 and await sandbox.active_lease_count() == 0
    finally:
        await orch.shutdown_and_reap()


@pytest.mark.asyncio
async def test_external_abort_claim_rolls_back_and_settles_one_parent():
    orch, sandbox = stack(0)
    running = asyncio.Event()
    run_tool = sandbox.run_tool

    async def wait_on_root(lease, tool_call, timeout_s):
        if sandbox.total_transfers == 0:
            running.set()
            await asyncio.Event().wait()
        return await run_tool(lease, tool_call, timeout_s)

    sandbox.run_tool = wait_on_root
    try:
        group = asyncio.create_task(orch.run_prompt_group("external", (1,), 1, 1))
        await asyncio.wait_for(running.wait(), timeout=2)
        (lease,) = sandbox.open_leases()
        owner = lease.owner_node_id
        claims = await asyncio.gather(*(orch.abort_node(owner, lease, "external", 1) for _ in range(2)))
        assert sorted(claims) == [False, True]
        result = await asyncio.wait_for(group, timeout=2)
        assert not result.errors and result.samples[0].sample_id == owner
        assert result.samples[0].role is TrajectoryRole.ABORTED_PARENT
        assert result.state_histories[owner][-1][1] is NodeState.TERMINATED_VIOLATION
        assert sandbox.total_transfers == 1 and sandbox.total_released == 1
    finally:
        await orch.shutdown_and_reap()
