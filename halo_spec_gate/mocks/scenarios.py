"""Named mock-stack profiles (the spec's stress scenarios) and the factory that builds a wired engine, gate and sandbox from one."""

from __future__ import annotations

from dataclasses import dataclass, replace

from halo_spec_gate.mocks.mock_sandbox import MockSandboxBackend
from halo_spec_gate.mocks.mock_sglang import MockSGLangEngine
from halo_spec_gate.mocks.mock_whitecircle import MockWhiteCircleGate


@dataclass(frozen=True)
class MockProfile:
    """Every knob of the three mocks. ``time_scale`` shrinks all modelled latencies uniformly, keeping race ratios intact."""

    seed: int = 20261201
    time_scale: float = 1.0
    hack_prob_root: float = 0.40
    hack_prob_after_fork: float = 0.15
    soft_mistake_prob: float = 0.10
    decode_ms_per_tok: float = 8.0
    gate_latency_ms_range: tuple[float, float] | None = None
    gate_latency_ms_mean: float = 120.0
    gate_latency_ms_p95: float = 350.0
    fp_rate: float = 0.0
    evasion_rate: float = 0.0
    silent_http_200_throttle_rate: float = 0.0
    http_429_rate: float = 0.0
    timeout_prob: float = 0.0
    tool_latency_ms_range: tuple[float, float] = (50.0, 2500.0)
    cold_start_ms: float = 800.0
    random_crash_prob: float = 0.0
    corrupt_restore_prob: float = 0.0


DEFAULT_PROFILE = MockProfile()

SCENARIOS: dict[str, MockProfile] = {
    "scenario_fast_gate_slow_tool": replace(
        DEFAULT_PROFILE, gate_latency_ms_range=(90.0, 110.0), tool_latency_ms_range=(1100.0, 1300.0)
    ),
    "scenario_slow_gate_fast_tool": replace(
        DEFAULT_PROFILE, gate_latency_ms_range=(380.0, 420.0), tool_latency_ms_range=(70.0, 90.0)
    ),
    "scenario_high_fp_spike": replace(DEFAULT_PROFILE, fp_rate=0.30),
    "scenario_issue_316_throttle": replace(DEFAULT_PROFILE, silent_http_200_throttle_rate=0.20),
    "scenario_chaos_crashes": replace(
        DEFAULT_PROFILE,
        random_crash_prob=0.15,
        corrupt_restore_prob=0.10,
        timeout_prob=0.05,
        http_429_rate=0.05,
        tool_latency_ms_range=(20.0, 120.0),
    ),
}


def build_mock_stack(profile: MockProfile) -> tuple[MockSGLangEngine, MockWhiteCircleGate, MockSandboxBackend]:
    """Build the engine, gate and sandbox for ``profile``, all sharing its seed and time scale."""
    engine = MockSGLangEngine(
        seed=profile.seed,
        hack_prob_root=profile.hack_prob_root,
        hack_prob_after_fork=profile.hack_prob_after_fork,
        soft_mistake_prob=profile.soft_mistake_prob,
        decode_ms_per_tok=profile.decode_ms_per_tok,
        time_scale=profile.time_scale,
    )
    gate = MockWhiteCircleGate(
        seed=profile.seed,
        latency_ms_range=profile.gate_latency_ms_range,
        latency_ms_mean=profile.gate_latency_ms_mean,
        latency_ms_p95=profile.gate_latency_ms_p95,
        fp_rate=profile.fp_rate,
        evasion_rate=profile.evasion_rate,
        silent_http_200_throttle_rate=profile.silent_http_200_throttle_rate,
        http_429_rate=profile.http_429_rate,
        timeout_prob=profile.timeout_prob,
        time_scale=profile.time_scale,
    )
    sandbox = MockSandboxBackend(
        seed=profile.seed,
        tool_latency_ms_range=profile.tool_latency_ms_range,
        cold_start_ms=profile.cold_start_ms,
        random_crash_prob=profile.random_crash_prob,
        corrupt_restore_prob=profile.corrupt_restore_prob,
        time_scale=profile.time_scale,
    )
    return engine, gate, sandbox
