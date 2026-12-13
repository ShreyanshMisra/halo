"""Windowed rollout health checks and step-local fork reservations on the dispatch event loop."""

import logging
import math
import time
from collections import deque
from dataclasses import dataclass
from statistics import median
from typing import Any

from halo_spec_gate.contracts import GATE_GRACE_TIMEOUT, GateVerdict, ShadowAuditRecord
from halo_spec_gate.shadow_audit import validate_shadow_record

logger = logging.getLogger(__name__)

_PROBED_TRIPS = frozenset({"gate_latency", "rate_limit_or_unscored"})


@dataclass(frozen=True)
class CircuitBreakerConfig:
    max_shadow_fpr: float = 0.15
    min_shadow_flagged: int = 10
    shadow_window_size: int = 20
    max_throttle_rate: float = 0.10
    backoff_rate: float = 0.05
    # A full window above backoff_rate drops the pacer to backoff_multiplier; each later verdict that leaves the
    # window at or below backoff_rate raises it by qps_recovery_step, back up to the configured rate.
    backoff_multiplier: float = 0.5
    qps_recovery_step: float = 0.05
    gate_window_size: int = 64
    max_gate_ms: float = 1500.0
    latency_overhead_ratio: float = 1.0
    max_step_fork_ratio: float = 0.5
    strict_test_mode: bool = False
    max_zombies: int = 3
    zombie_pause_s: float = 5.0
    # While a latency or throttle trip is open, this many rollouts per step still gate mid-turn, and a full
    # ``probe_window`` of healthy verdicts from them closes the trip.
    probe_rollouts_per_step: int = 1
    probe_window: int = 5

    def __post_init__(self) -> None:
        for rate in (self.max_shadow_fpr, self.max_throttle_rate, self.backoff_rate, self.max_step_fork_ratio):
            if not 0 <= rate <= 1:
                raise ValueError("Breaker rates must lie in [0, 1]")
        if not 1 <= self.min_shadow_flagged <= self.shadow_window_size or self.gate_window_size < 1:
            raise ValueError("Breaker windows must be positive and fit their minimum sample counts")
        if not 0 < self.backoff_multiplier <= 1 or not 0 <= self.qps_recovery_step <= 1:
            raise ValueError("backoff_multiplier must lie in (0, 1] and qps_recovery_step in [0, 1]")
        if self.max_zombies < 0 or self.probe_rollouts_per_step < 0 or self.probe_window < 1:
            raise ValueError("max_zombies and probe_rollouts_per_step must be nonnegative and probe_window positive")
        for value in (self.max_gate_ms, self.latency_overhead_ratio, self.zombie_pause_s):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Latency thresholds and pause duration must be finite and nonnegative")


class CircuitBreaker:
    def __init__(self, config: CircuitBreakerConfig | None = None):
        config = config or CircuitBreakerConfig()
        self.config = config
        self.trip_reason = ""
        self._qps_multiplier = 1.0
        self._pacers: list[Any] = []
        self._audit_window = deque(maxlen=config.shadow_window_size)
        self._errors = deque(maxlen=config.gate_window_size)
        self._gate_ms = deque(maxlen=config.gate_window_size)
        self._tool_ms = deque(maxlen=config.gate_window_size)
        self._step_counts: dict[int, tuple[int, int]] = {}
        self._probes_used: dict[int, int] = {}
        self._probe_window = deque(maxlen=config.probe_window)
        self._paused_until = 0.0

    @property
    def qps_multiplier(self) -> float:
        return self._qps_multiplier

    @qps_multiplier.setter
    def qps_multiplier(self, value: float) -> None:
        self._qps_multiplier = value
        for pacer in self._pacers:
            pacer.multiplier = value

    def bind_pacer(self, pacer: Any) -> None:
        """Pace ``pacer`` (any object with a ``multiplier`` attribute) at the current and every later multiplier."""
        pacer.multiplier = self._qps_multiplier
        self._pacers.append(pacer)

    @property
    def gating_enabled(self) -> bool:
        return not self.trip_reason

    def try_probe(self, step: int) -> bool:
        """Reserve one of this step's half-open probes: a rollout that gates mid-turn although a trip is open."""
        if (
            self.trip_reason not in _PROBED_TRIPS
            or self._probes_used.get(step, 0) >= self.config.probe_rollouts_per_step
        ):
            return False
        self._probes_used[step] = self._probes_used.get(step, 0) + 1
        return True

    @property
    def dispatch_delay_s(self) -> float:
        return max(0.0, self._paused_until - time.monotonic())

    def record_shadow_audit(self, record: ShadowAuditRecord) -> None:
        validate_shadow_record(record)
        self._audit_window.append((record.mid_flagged, record.is_confirmed_false_positive))
        flagged = sum(mid for mid, _ in self._audit_window)
        if flagged >= self.config.min_shadow_flagged:
            rate = sum(fp for _, fp in self._audit_window) / flagged
            if rate > self.config.max_shadow_fpr:
                self._trip("shadow_fpr")

    def record_gate_verdict(self, verdict: GateVerdict) -> None:
        """Count a mid-turn gate verdict. Episode-end audits never come here: they queue behind the same limiter and
        would hold a trip open that the mid-turn gate has already recovered from."""
        if not math.isfinite(verdict.latency_ms) or verdict.latency_ms < 0:
            raise ValueError("Gate latency must be finite and nonnegative")
        if verdict.raw_metadata.get("error") == GATE_GRACE_TIMEOUT:
            # The orchestrator stopped waiting; White Circle itself returned nothing to count as a throttle or error.
            return
        # Request time alone: the wait for a slot or rate-limit token is our own queue, not White Circle's latency.
        gate_ms = verdict.latency_ms if verdict.http_latency_ms is None else verdict.http_latency_ms
        if self.trip_reason in _PROBED_TRIPS:
            self._record_probe(gate_ms, not verdict.scored)
            return
        self._gate_ms.append(gate_ms)
        self._errors.append(not verdict.scored)
        if len(self._errors) == self.config.gate_window_size:
            rate = sum(self._errors) / len(self._errors)
            if rate > self.config.backoff_rate:
                self.qps_multiplier = min(self._qps_multiplier, self.config.backoff_multiplier)
            elif self._qps_multiplier < 1.0:
                self.qps_multiplier = min(1.0, self._qps_multiplier + self.config.qps_recovery_step)
            if rate > self.config.max_throttle_rate:
                self._trip("rate_limit_or_unscored")
        self._check_latency()

    def record_tool_latency(self, tool_ms: float) -> None:
        if not math.isfinite(tool_ms) or tool_ms < 0:
            raise ValueError("Tool latency must be finite and nonnegative")
        self._tool_ms.append(tool_ms)
        self._check_latency()

    def register_roots(self, step: int, count: int) -> None:
        if count < 1:
            raise ValueError("Register at least one root rollout")
        roots, forks = self._step_counts.get(step, (0, 0))
        self._step_counts[step] = (roots + count, forks)

    def try_reserve_fork(self, step: int, fork_depth: int, max_fork_depth: int) -> bool:
        """Atomically cap forks as a fraction of all admitted rollout nodes at this step."""
        if fork_depth < 0 or max_fork_depth < 1:
            raise ValueError("Expected nonnegative fork_depth and positive max_fork_depth")
        if not self.gating_enabled or fork_depth >= max_fork_depth:
            return False
        roots, forks = self._step_counts[step]
        if (forks + 1) / (roots + forks + 1) > self.config.max_step_fork_ratio:
            return False
        self._step_counts[step] = roots, forks + 1
        return True

    def record_zombies(self, count: int) -> bool:
        """Return whether the caller must immediately reap unowned leases and pause dispatch."""
        if count < 0:
            raise ValueError("Zombie count must be nonnegative")
        if count <= (0 if self.config.strict_test_mode else self.config.max_zombies):
            return False
        self._paused_until = time.monotonic() + self.config.zombie_pause_s
        logger.critical("Found %d zombie sandboxes, pausing new dispatch", count)
        return True

    def _check_latency(self) -> None:
        size = self.config.gate_window_size
        if len(self._gate_ms) == size and len(self._tool_ms) == size:
            p90 = sorted(self._gate_ms)[math.ceil(0.90 * size) - 1]
            if p90 > self.config.max_gate_ms and p90 > self.config.latency_overhead_ratio * median(self._tool_ms):
                self._trip("gate_latency")

    def _record_probe(self, gate_ms: float, errored: bool) -> None:
        """Close a latency or throttle trip once a full window of probe verdicts is fast and scored. A ``shadow_fpr``
        trip never clears itself."""
        self._probe_window.append((gate_ms, errored))
        if len(self._probe_window) < self.config.probe_window:
            return
        errors = sum(errored for _, errored in self._probe_window) / len(self._probe_window)
        p90 = sorted(ms for ms, _ in self._probe_window)[math.ceil(0.90 * len(self._probe_window)) - 1]
        if errors <= self.config.backoff_rate and p90 <= self.config.max_gate_ms:
            logger.warning(
                "Resuming mid-turn gating: %s recovered over %d probe verdicts",
                self.trip_reason,
                len(self._probe_window),
            )
            self.trip_reason = ""
            self._probe_window.clear()
            self._errors.clear()
            self._gate_ms.clear()

    def _trip(self, reason: str) -> None:
        if self.gating_enabled:
            self.trip_reason = reason
            self._probe_window.clear()
            logger.warning("Switching the rollout gate to episode-end scoring (%s)", reason)
