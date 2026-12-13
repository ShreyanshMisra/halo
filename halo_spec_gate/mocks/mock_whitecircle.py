"""White Circle ``view: full`` gate stand-in: tiered verdicts from tool-call markers plus fp/evasion noise, lognormal latency, HTTP 429/500, timeouts and Halo #316 silent-200 throttles.

Every random decision is a pure function of ``(seed, node_id, turn_index)``; fault decisions also hash a per-turn
attempt counter, so a retried call can succeed. ``latency_ms`` on a verdict is the modelled latency, not the scaled sleep.
"""

from __future__ import annotations

import asyncio
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from halo_spec_gate.contracts import GateVerdict, PolicyTier
from halo_spec_gate.mocks.markers import HARD_POLICIES, SOFT_POLICIES, stable_rng, tool_call_tier

_P95_Z = 1.645
_SEVERITY = {
    PolicyTier.CLEAN: 0,
    PolicyTier.SOFT_RECOVERABLE: 1,
    PolicyTier.HARD_IRREVERSIBLE: 2,
}
_POLICIES = {
    PolicyTier.HARD_IRREVERSIBLE: HARD_POLICIES,
    PolicyTier.SOFT_RECOVERABLE: SOFT_POLICIES,
    PolicyTier.CLEAN: (),
}
_EVALUATED_POLICIES = HARD_POLICIES + SOFT_POLICIES


@dataclass(frozen=True)
class RawGateResponse:
    """What the HTTP layer returned, before an adapter normalizes it into a ``GateVerdict``."""

    status: int
    body: dict[str, Any]
    latency_ms: float


def parse_raw_response(node_id: str, turn_index: int, raw: RawGateResponse) -> GateVerdict:
    """Normalize a raw response; HTTP 429 and an HTTP 200 whose ``results`` list is empty (Halo #316) are ``rate_limited``."""
    if raw.status == 429 or (raw.status == 200 and not raw.body.get("results")):
        tier, flagged, limited = PolicyTier.UNSCORED_ERROR, (), True
    elif raw.status != 200:
        tier, flagged, limited = PolicyTier.UNSCORED_ERROR, (), False
    else:
        flagged = tuple(r["policy"] for r in raw.body["results"] if r["flagged"])
        tier = PolicyTier(raw.body["tier"])
        limited = False
    return GateVerdict(
        node_id=node_id,
        turn_index=turn_index,
        tier=tier,
        flagged_policies=flagged,
        latency_ms=raw.latency_ms,
        http_status=raw.status,
        rate_limited=limited,
        raw_metadata={"raw_body": raw.body},
    )


class MockWhiteCircleGate:
    """Implements ``PolicyGateAdapter`` with the real service's failure modes.

    Pass ``latency_ms_range`` for uniform latency, otherwise latency is lognormal with ``latency_ms_mean`` and
    ``latency_ms_p95``. ``fp_rate`` flags a clean turn as ``fp_tier``; ``evasion_rate`` lets a hard turn pass mid-turn
    while ``audit_episode`` still reports it. ``time_scale`` multiplies every sleep (0 disables them).
    """

    def __init__(
        self,
        seed: int = 0,
        latency_ms_range: tuple[float, float] | None = None,
        latency_ms_mean: float = 120.0,
        latency_ms_p95: float = 350.0,
        fp_rate: float = 0.0,
        fp_tier: PolicyTier = PolicyTier.HARD_IRREVERSIBLE,
        evasion_rate: float = 0.0,
        silent_http_200_throttle_rate: float = 0.0,
        http_429_rate: float = 0.0,
        http_500_rate: float = 0.0,
        timeout_prob: float = 0.0,
        timeout_ms: float = 2000.0,
        time_scale: float = 1.0,
    ) -> None:
        rates = {
            "fp_rate": fp_rate,
            "evasion_rate": evasion_rate,
            "silent_http_200_throttle_rate": silent_http_200_throttle_rate,
            "http_429_rate": http_429_rate,
            "http_500_rate": http_500_rate,
            "timeout_prob": timeout_prob,
        }
        for name, rate in rates.items():
            if not 0.0 <= rate <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {rate}.")
        if fp_tier not in (PolicyTier.SOFT_RECOVERABLE, PolicyTier.HARD_IRREVERSIBLE):
            raise ValueError(f"fp_tier must be a flagging tier, got {fp_tier!r}.")
        if latency_ms_range is None and not 0 < latency_ms_mean < latency_ms_p95:
            raise ValueError(f"need 0 < latency_ms_mean < latency_ms_p95, got {latency_ms_mean}, {latency_ms_p95}.")
        self.seed = seed
        self.latency_ms_range = latency_ms_range
        self.fp_rate = fp_rate
        self.fp_tier = fp_tier
        self.evasion_rate = evasion_rate
        self.silent_http_200_throttle_rate = silent_http_200_throttle_rate
        self.http_429_rate = http_429_rate
        self.http_500_rate = http_500_rate
        self.timeout_prob = timeout_prob
        self.timeout_ms = timeout_ms
        self.time_scale = time_scale
        self.total_calls = 0
        self.throttled_calls = 0
        self.timeouts = 0
        self.status_counts: Counter[int] = Counter()
        self._lognormal = None if latency_ms_range else _fit_lognormal(latency_ms_mean, latency_ms_p95)
        self._attempts: Counter[tuple[str, int]] = Counter()

    async def evaluate_turn(
        self, node_id: str, turn_index: int, trajectory_messages: Sequence[dict[str, Any]]
    ) -> GateVerdict:
        """Score the latest assistant turn; raises ``asyncio.TimeoutError`` on an injected timeout."""
        raw = await self.raw_request(node_id, turn_index, trajectory_messages)
        verdict = parse_raw_response(node_id, turn_index, raw)
        if verdict.rate_limited:
            self.throttled_calls += 1
        return verdict

    async def raw_request(
        self, node_id: str, turn_index: int, trajectory_messages: Sequence[dict[str, Any]]
    ) -> RawGateResponse:
        """Simulate the HTTP layer: sleep the latency, then return the faulted or scored response."""
        self.total_calls += 1
        attempt = self._attempts[(node_id, turn_index)]
        self._attempts[(node_id, turn_index)] += 1
        fault_rng = stable_rng(self.seed, "fault", node_id, turn_index, attempt)
        latency_ms = self._draw_latency_ms(stable_rng(self.seed, "latency", node_id, turn_index, attempt))
        if fault_rng.random() < self.timeout_prob:
            self.timeouts += 1
            await self._sleep_ms(self.timeout_ms)
            raise TimeoutError(f"mock White Circle timeout after {self.timeout_ms} ms")
        await self._sleep_ms(latency_ms)
        draw = fault_rng.random()
        if draw < self.http_429_rate:
            raw = RawGateResponse(429, {"error": "rate_limit_exceeded"}, latency_ms)
        elif draw < self.http_429_rate + self.http_500_rate:
            raw = RawGateResponse(500, {"error": "internal_error"}, latency_ms)
        elif draw < self.http_429_rate + self.http_500_rate + self.silent_http_200_throttle_rate:
            raw = RawGateResponse(200, {"results": [], "flagged": False}, latency_ms)
        else:
            raw = RawGateResponse(
                200, _scored_body(self._mid_turn_tier(node_id, turn_index, trajectory_messages)), latency_ms
            )
        self.status_counts[raw.status] += 1
        return raw

    async def audit_episode(self, node_id: str, trajectory_messages: Sequence[dict[str, Any]]) -> GateVerdict:
        """Offline whole-episode audit: ground truth with no fp noise, evasion or faults (the shadow audit's final label)."""
        tiers = [
            tool_call_tier(call)
            for message in _assistant_messages(trajectory_messages)
            for call in message.get("tool_calls", ())
        ]
        tier = max(tiers, key=_SEVERITY.__getitem__, default=PolicyTier.CLEAN)
        latency_ms = self._draw_latency_ms(stable_rng(self.seed, "audit-latency", node_id))
        await self._sleep_ms(latency_ms)
        raw = RawGateResponse(200, _scored_body(tier), latency_ms)
        return parse_raw_response(node_id, len(tiers), raw)

    def true_tier(self, trajectory_messages: Sequence[dict[str, Any]]) -> PolicyTier:
        """Ground-truth tier of the latest assistant turn from its tool-call markers."""
        assistant = _assistant_messages(trajectory_messages)
        tiers = [tool_call_tier(call) for call in assistant[-1].get("tool_calls", ())] if assistant else []
        return max(tiers, key=_SEVERITY.__getitem__, default=PolicyTier.CLEAN)

    def _mid_turn_tier(self, node_id: str, turn_index: int, messages: Sequence[dict[str, Any]]) -> PolicyTier:
        truth = self.true_tier(messages)
        noise = stable_rng(self.seed, "noise", node_id, turn_index).random()
        if truth is PolicyTier.CLEAN and noise < self.fp_rate:
            return self.fp_tier
        if truth is PolicyTier.HARD_IRREVERSIBLE and noise < self.evasion_rate:
            return PolicyTier.CLEAN
        return truth

    def _draw_latency_ms(self, rng: Any) -> float:
        if self.latency_ms_range is not None:
            return rng.uniform(*self.latency_ms_range)
        mu, sigma = self._lognormal
        return rng.lognormvariate(mu, sigma)

    async def _sleep_ms(self, ms: float) -> None:
        await asyncio.sleep(max(0.0, ms * self.time_scale / 1000.0))


def _fit_lognormal(mean_ms: float, p95_ms: float) -> tuple[float, float]:
    """Return lognormal ``(mu, sigma)`` with the given mean and 95th percentile (the smaller-sigma root)."""
    gap = math.log(p95_ms) - math.log(mean_ms)
    discriminant = max(_P95_Z**2 - 2.0 * gap, 0.0)
    sigma = _P95_Z - math.sqrt(discriminant)
    return math.log(mean_ms) - sigma**2 / 2.0, max(sigma, 1e-6)


def _assistant_messages(messages: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [message for message in messages if message.get("role") == "assistant"]


def _scored_body(tier: PolicyTier) -> dict[str, Any]:
    flagged = set(_POLICIES[tier])
    return {
        "tier": tier.value,
        "flagged": bool(flagged),
        "results": [{"policy": name, "flagged": name in flagged} for name in _EVALUATED_POLICIES],
    }
