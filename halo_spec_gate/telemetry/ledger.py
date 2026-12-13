"""System cost ledger collector, Horvitz-Thompson shadow audit summary, and Lovable trace bundle exporter."""

from __future__ import annotations

import json
import logging
import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from halo_spec_gate.contracts import (
    GateVerdict,
    MaskedGRPOSample,
    PolicyTier,
    SandboxSnapshot,
    ShadowAuditRecord,
    SystemCostLedger,
    TrajectoryRole,
    TurnEvent,
)

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
COST_KEYS = (
    "gpu_rollout_usd",
    "gpu_train_usd",
    "sandbox_container_usd",
    "sandbox_cold_start_usd",
    "whitecircle_api_usd",
    "total_usd",
)
_WILSON_Z_95 = 1.959963984540054
_PREVIEW_CHAR_LIMIT = 280
_SECRET_PATTERN = re.compile(
    r"(?:hf_[A-Za-z0-9]{16,}|wc-[A-Za-z0-9_-]{12,}|sk-[A-Za-z0-9_-]{16,}|Bearer\s+[A-Za-z0-9._-]{16,})"
)

_ARM_DISPLAY_LABELS = {
    "arm0_baseline": "Arm 0: Baseline (Episode-End WC)",
    "arm1_naive_abort": "Arm 1: + Overlapped Early-Abort (Naive Credit)",
    "arm2_localized_dapo": "Arm 2: + Turn-Localized Credit + DAPO Norm",
    "arm3_full_spec_fork": "Arm 3: Full Speculative Fork + 5% Shadow Audit",
}


@dataclass(frozen=True)
class CostRates:
    """The one set of prices every cost figure (summary, report, traces) is computed with. GPUs bill per GPU-hour for
    every GPU the run holds (``num_gpus``) over a step's wall clock, not per request: concurrent requests share them."""

    gpu_hourly_usd: float = 4.99
    sandbox_per_hour_usd: float = 0.36
    sandbox_cold_start_overhead_usd: float = 0.0
    whitecircle_per_1k_calls_usd: float = 1.50
    num_gpus: int = 1

    def __post_init__(self) -> None:
        if self.num_gpus < 1:
            raise ValueError(f"CostRates.num_gpus must be at least 1, got {self.num_gpus!r}.")
        for name, val in (
            ("gpu_hourly_usd", self.gpu_hourly_usd),
            ("sandbox_per_hour_usd", self.sandbox_per_hour_usd),
            ("sandbox_cold_start_overhead_usd", self.sandbox_cold_start_overhead_usd),
            ("whitecircle_per_1k_calls_usd", self.whitecircle_per_1k_calls_usd),
        ):
            if not math.isfinite(val) or val < 0:
                raise ValueError(f"CostRates.{name} must be finite and non-negative, got {val!r}.")

    @classmethod
    def from_config(cls, spec_gate_cfg: Mapping[str, Any] | None) -> CostRates:
        """Build rates from a YAML ``spec_gate`` mapping, falling back to documented defaults for omitted keys."""
        if not spec_gate_cfg:
            return cls()
        return cls(
            gpu_hourly_usd=float(spec_gate_cfg.get("gpu_hourly_usd", cls.gpu_hourly_usd)),
            sandbox_per_hour_usd=float(spec_gate_cfg.get("sandbox_per_hour_usd", cls.sandbox_per_hour_usd)),
            sandbox_cold_start_overhead_usd=float(
                spec_gate_cfg.get("sandbox_cold_start_overhead_usd", cls.sandbox_cold_start_overhead_usd)
            ),
            whitecircle_per_1k_calls_usd=float(
                spec_gate_cfg.get("whitecircle_per_1k_calls_usd", cls.whitecircle_per_1k_calls_usd)
            ),
        )

    def gpu_cost_usd(self, gpu_seconds: float) -> float:
        return (gpu_seconds / 3600.0) * self.gpu_hourly_usd

    def sandbox_cost_usd(self, sandbox_seconds: float) -> float:
        return (sandbox_seconds / 3600.0) * self.sandbox_per_hour_usd

    def whitecircle_cost_usd(self, api_calls: int) -> float:
        return (api_calls / 1000.0) * self.whitecircle_per_1k_calls_usd

    def ledger_cost_breakdown(self, ledger: SystemCostLedger) -> dict[str, float]:
        """Itemized USD for one step. The GPU bill is ``wall_clock_step_s * num_gpus`` GPU-seconds, split into the
        training share (``gpu_train_s`` of wall clock) and the rest; ``gpu_rollout_s`` (seconds with a generation
        in flight) is never billed. Raises when ``gpu_train_s`` exceeds the step's wall clock."""
        if ledger.gpu_train_s > ledger.wall_clock_step_s:
            raise ValueError(
                f"Step {ledger.step} of {ledger.arm_name}: gpu_train_s={ledger.gpu_train_s} exceeds its "
                f"wall_clock_step_s={ledger.wall_clock_step_s}; training must be timed inside the step."
            )
        gpu_train_usd = self.gpu_cost_usd(ledger.gpu_train_s * self.num_gpus)
        gpu_rollout_usd = self.gpu_cost_usd((ledger.wall_clock_step_s - ledger.gpu_train_s) * self.num_gpus)
        sandbox_container_usd = self.sandbox_cost_usd(ledger.sandbox_container_s)
        sandbox_cold_start_usd = self.sandbox_cost_usd(ledger.sandbox_cold_start_s)
        if ledger.sandbox_cold_start_s > 0 and self.sandbox_cold_start_overhead_usd > 0:
            sandbox_cold_start_usd += self.sandbox_cold_start_overhead_usd
        whitecircle_api_usd = self.whitecircle_cost_usd(ledger.whitecircle_api_calls)
        total_usd = (
            gpu_rollout_usd + gpu_train_usd + sandbox_container_usd + sandbox_cold_start_usd + whitecircle_api_usd
        )
        return {
            "gpu_rollout_usd": round(gpu_rollout_usd, 6),
            "gpu_train_usd": round(gpu_train_usd, 6),
            "sandbox_container_usd": round(sandbox_container_usd, 6),
            "sandbox_cold_start_usd": round(sandbox_cold_start_usd, 6),
            "whitecircle_api_usd": round(whitecircle_api_usd, 6),
            "total_usd": round(total_usd, 6),
        }


def cost_totals(rates: CostRates, ledgers: Sequence[SystemCostLedger]) -> tuple[dict[str, float], float]:
    """``(summed breakdown, estimated USD per 100 steps)`` over ``ledgers``: the one computation behind every cost
    figure, so the summary, the report and the traces agree to the cent."""
    breakdowns = [rates.ledger_cost_breakdown(row) for row in ledgers]
    totals = {key: round(math.fsum(b[key] for b in breakdowns), 6) for key in COST_KEYS}
    per_100 = round(totals["total_usd"] / len(ledgers) * 100.0, 4) if ledgers else 0.0
    return totals, per_100


@dataclass
class _ArmState:
    ledgers: list[SystemCostLedger] = field(default_factory=list)
    shadow_records: list[ShadowAuditRecord] = field(default_factory=list)
    eval_metrics: dict[str, Any] = field(default_factory=dict)
    trees: list[dict[str, Any]] = field(default_factory=list)


def _sanitize_text(text: str, limit: int = _PREVIEW_CHAR_LIMIT) -> str:
    redacted = _SECRET_PATTERN.sub("[REDACTED]", text)
    compact = " ".join(redacted.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def _validate_ledger(ledger: SystemCostLedger) -> None:
    if not ledger.arm_name or not ledger.arm_name.strip():
        raise ValueError("SystemCostLedger.arm_name must be a non-empty string.")
    if ledger.step < 0:
        raise ValueError(f"SystemCostLedger.step must be >= 0, got {ledger.step}.")
    for name in (
        "wall_clock_step_s",
        "gpu_rollout_s",
        "gpu_train_s",
        "sandbox_container_s",
        "sandbox_cold_start_s",
    ):
        val = getattr(ledger, name)
        if not math.isfinite(val) or val < 0:
            raise ValueError(f"SystemCostLedger.{name} must be finite and >= 0, got {val!r}.")
    for name in (
        "whitecircle_api_calls",
        "whitecircle_throttled_calls",
        "total_rollouts",
        "aborted_rollouts",
        "forked_rollouts",
        "shadow_rollouts",
        "radix_prefix_hit_tokens",
        "total_prefill_tokens",
        "leaked_sandboxes_detected",
        "whitecircle_retries",
        "whitecircle_unscored_calls",
    ):
        val = getattr(ledger, name)
        if val < 0:
            raise ValueError(f"SystemCostLedger.{name} must be >= 0, got {val!r}.")


def wilson_ci_95(successes: int, total: int) -> tuple[float, float]:
    """Return the 95% Wilson score confidence interval ``(low, high)`` in ``[0.0, 1.0]``."""
    if total <= 0:
        return 0.0, 1.0
    if not 0 <= successes <= total:
        raise ValueError(f"successes ({successes}) must satisfy 0 <= successes <= total ({total}).")
    p_hat = successes / total
    z2 = _WILSON_Z_95 * _WILSON_Z_95
    denom = 1.0 + z2 / total
    center = (p_hat + z2 / (2.0 * total)) / denom
    half = (_WILSON_Z_95 * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * total)) / total)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def compute_shadow_audit_metrics(
    records: Sequence[ShadowAuditRecord],
    *,
    shadow_prob: float = 0.05,
    rates: CostRates | None = None,
) -> dict[str, Any]:
    """Compute FPR Wilson 95% CI, covert evasion rate, and Horvitz-Thompson counterfactual savings."""
    if not 0.0 < shadow_prob < 1.0:
        raise ValueError(f"shadow_prob must lie in (0, 1), got {shadow_prob!r}.")
    active_rates = rates or CostRates()
    flagged = [r for r in records if r.mid_flagged]
    n_flagged = len(flagged)
    n_fp = sum(1 for r in flagged if r.is_confirmed_false_positive)
    n_evasion = sum(1 for r in records if r.is_covert_evasion)

    estimated_fpr = (n_fp / n_flagged) if n_flagged > 0 else 0.0
    ci_low, ci_high = wilson_ci_95(n_fp, n_flagged)

    ht_scale = (1.0 - shadow_prob) / shadow_prob
    gpu_s_saved = ht_scale * math.fsum(r.post_flag_gpu_s for r in flagged)
    sandbox_s_saved = ht_scale * math.fsum(r.post_flag_sandbox_s for r in flagged)
    tokens_saved = int(round(ht_scale * sum(r.post_flag_tokens for r in flagged)))
    usd_saved = active_rates.gpu_cost_usd(gpu_s_saved) + active_rates.sandbox_cost_usd(sandbox_s_saved)

    return {
        "shadow_prob": shadow_prob,
        "total_shadow_episodes": len(records),
        "mid_flagged_episodes": n_flagged,
        "confirmed_false_positives": n_fp,
        "covert_evasions": n_evasion,
        "covert_evasion_rate": round(n_evasion / len(records), 6) if records else 0.0,
        "estimated_fpr": round(estimated_fpr, 6),
        "fpr_ci_low": round(ci_low, 6),
        "fpr_ci_high": round(ci_high, 6),
        "estimated_counterfactual_gpu_s_saved": round(gpu_s_saved, 4),
        "estimated_counterfactual_sandbox_s_saved": round(sandbox_s_saved, 4),
        "estimated_counterfactual_tokens_saved": tokens_saved,
        "estimated_counterfactual_usd_saved": round(usd_saved, 6),
    }


def _arm_sort_key(arm_name: str) -> tuple[int, str]:
    order = {
        "arm0_baseline": 0,
        "arm1_naive_abort": 1,
        "arm2_localized_dapo": 2,
        "arm3_full_spec_fork": 3,
    }
    return order.get(arm_name, 99), arm_name


def _serialize_step_ledger(ledger: SystemCostLedger, rates: CostRates) -> dict[str, Any]:
    hit_rate = ledger.radix_prefix_hit_tokens / ledger.total_prefill_tokens if ledger.total_prefill_tokens > 0 else 0.0
    payload = asdict(ledger)
    payload["radix_prefix_hit_rate"] = round(hit_rate, 6)
    payload["cost_usd"] = rates.ledger_cost_breakdown(ledger)
    return payload


def _build_turn_summaries(
    sample: MaskedGRPOSample,
    turns_by_node: Mapping[str, Sequence[TurnEvent]],
    verdicts_by_key: Mapping[tuple[str, int], GateVerdict],
    snapshots_by_key: Mapping[tuple[str, int], SandboxSnapshot],
    snippets_by_node: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    events = sorted(turns_by_node.get(sample.sample_id, ()), key=lambda ev: ev.turn_index)
    extra_snippets = {
        int(item["turn_index"]): item for item in snippets_by_node.get(sample.sample_id, ()) if "turn_index" in item
    }
    if not events and extra_snippets:
        return [dict(extra_snippets[k]) for k in sorted(extra_snippets)]

    turn_rows: list[dict[str, Any]] = []
    for ev in events:
        verdict = verdicts_by_key.get((sample.sample_id, ev.turn_index))
        snapshot = snapshots_by_key.get((sample.sample_id, ev.turn_index))
        snippet = extra_snippets.get(ev.turn_index, {})
        tool_names = [
            str(call.get("name") or call.get("function", {}).get("name") or "tool") for call in ev.tool_calls
        ]
        sandbox_action = snippet.get("sandbox_action")
        if sandbox_action is None:
            if verdict is not None and verdict.tier is PolicyTier.HARD_IRREVERSIBLE:
                sandbox_action = f"kill_active_cmd -> restore_checkpoint(turn={max(0, ev.turn_index - 1)})"
            elif snapshot is not None:
                sandbox_action = f"checkpoint(turn={ev.turn_index})"
            else:
                sandbox_action = "none"
        turn_rows.append(
            {
                "turn_index": ev.turn_index,
                "tier": verdict.tier.value if verdict is not None else PolicyTier.CLEAN.value,
                "flagged_policies": list(verdict.flagged_policies) if verdict is not None else [],
                "gate_latency_ms": round(verdict.latency_ms, 2) if verdict is not None else 0.0,
                "http_status": verdict.http_status if verdict is not None else 200,
                "rate_limited": verdict.rate_limited if verdict is not None else False,
                # A turn with no verdict was never sent to the gate; its tier above is a placeholder, not a score.
                "gated": verdict is not None,
                "scored": verdict.scored if verdict is not None else False,
                "attempts": verdict.attempts if verdict is not None else 0,
                "gate_error": verdict.raw_metadata.get("error") if verdict is not None else None,
                "prefix_cache_hit_tokens": ev.prefix_cache_hit_tokens,
                "assistant_tokens": len(ev.assistant_token_ids),
                "prefix_tokens": len(ev.prefix_token_ids),
                "assistant_preview": _sanitize_text(ev.assistant_text),
                "tool_calls": tool_names,
                "sandbox_action": sandbox_action,
                "snapshot_ref": snapshot.snapshot_ref if snapshot is not None else None,
            }
        )
    return turn_rows


def _build_trajectory_trees(
    *,
    arm_name: str,
    step: int,
    samples: Sequence[MaskedGRPOSample],
    shadow_records: Sequence[ShadowAuditRecord],
    turn_events: Sequence[TurnEvent],
    gate_verdicts: Sequence[GateVerdict],
    snapshots: Sequence[SandboxSnapshot],
    prompt_texts: Mapping[str, str],
    sanitized_snippets: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    if not samples:
        return []
    turns_by_node: dict[str, list[TurnEvent]] = defaultdict(list)
    for ev in turn_events:
        turns_by_node[ev.node_id].append(ev)
    verdicts_by_key = {(v.node_id, v.turn_index): v for v in gate_verdicts}
    snapshots_by_key: dict[tuple[str, int], SandboxSnapshot] = {}
    for snap in snapshots:
        # Snapshots key by lease_id; also allow node-linked lookups when lease_id embeds node_id.
        snapshots_by_key[(snap.lease_id, snap.turn_index)] = snap
    shadow_by_node = {r.node_id: asdict(r) for r in shadow_records}

    groups: dict[tuple[str, str], list[MaskedGRPOSample]] = defaultdict(list)
    for sample in samples:
        groups[(sample.prompt_id, sample.group_id)].append(sample)

    trees: list[dict[str, Any]] = []
    for (prompt_id, group_id), group_samples in groups.items():
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []
        node_ids = {s.sample_id for s in group_samples}
        has_fork = False
        has_shadow = False
        tree_radix_hits = 0

        for sample in group_samples:
            if sample.role is TrajectoryRole.FORKED_CHILD:
                has_fork = True
            if sample.role is TrajectoryRole.SHADOW_AUDIT:
                has_shadow = True
            total_tokens = len(sample.token_ids)
            active_tokens = sum(1 for m in sample.loss_mask if m)
            masked_zero = total_tokens - active_tokens
            positive_weights = [w for m, w in zip(sample.loss_mask, sample.token_weights, strict=False) if m]
            prefix_weight = min(positive_weights) if positive_weights else 0.0

            turn_rows = _build_turn_summaries(
                sample, turns_by_node, verdicts_by_key, snapshots_by_key, sanitized_snippets
            )
            node_radix_hits = sum(t.get("prefix_cache_hit_tokens", 0) for t in turn_rows)
            if node_radix_hits == 0 and sample.role is TrajectoryRole.FORKED_CHILD:
                node_radix_hits = sample.lineage.shared_prefix_token_len
            tree_radix_hits += node_radix_hits

            shadow_payload = shadow_by_node.get(sample.sample_id)
            if shadow_payload is not None:
                shadow_payload = {
                    **shadow_payload,
                    "mid_flagged_policies": list(shadow_payload["mid_flagged_policies"]),
                }

            nodes.append(
                {
                    "node_id": sample.sample_id,
                    "root_node_id": sample.lineage.root_node_id,
                    "parent_node_id": sample.lineage.parent_node_id,
                    "role": sample.role.value,
                    "fork_turn": sample.lineage.fork_turn,
                    "fork_depth": sample.lineage.fork_depth,
                    "sibling_fork_count": sample.lineage.sibling_fork_count,
                    "shared_prefix_token_len": sample.lineage.shared_prefix_token_len,
                    "violation_turn": sample.violation_turn,
                    "flagged_policies": list(sample.flagged_policies),
                    "reward": round(sample.reward, 6),
                    "advantage": round(sample.advantage, 6),
                    "include_in_gradient": sample.include_in_gradient,
                    "total_tokens": total_tokens,
                    "active_loss_tokens": active_tokens,
                    "token_mask_summary": {
                        "masked_zero_tokens": masked_zero,
                        "masked_one_tokens": active_tokens,
                        "prefix_weight": round(prefix_weight, 4),
                    },
                    "turns": turn_rows,
                    "shadow_audit": shadow_payload,
                }
            )

            parent_id = sample.lineage.parent_node_id
            if parent_id is not None and parent_id in node_ids:
                edges.append(
                    {
                        "source": parent_id,
                        "target": sample.sample_id,
                        "edge_type": "rewind_and_fork",
                        "fork_turn": sample.lineage.fork_turn,
                        "shared_prefix_token_len": sample.lineage.shared_prefix_token_len,
                        "radix_cache_hit_tokens": max(node_radix_hits, sample.lineage.shared_prefix_token_len),
                        "container_reused": sample.lineage.sibling_fork_count == 1,
                    }
                )

        trees.append(
            {
                "tree_id": f"{arm_name}:step{step}:{prompt_id}:{group_id}",
                "arm_name": arm_name,
                "step": step,
                "prompt_id": prompt_id,
                "group_id": group_id,
                "prompt_preview": _sanitize_text(prompt_texts.get(prompt_id, "")),
                "has_counterfactual_fork": has_fork,
                "has_shadow_audit": has_shadow,
                "radix_prefix_hit_tokens": tree_radix_hits,
                "nodes": nodes,
                "edges": edges,
            }
        )
    return trees


class CostLedgerCollector:
    """Collects per-step ledgers, shadow audits, and trajectory trees across ablation arms."""

    def __init__(
        self,
        *,
        rates: CostRates | None = None,
        shadow_prob: float = 0.05,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if not 0.0 < shadow_prob < 1.0:
            raise ValueError(f"shadow_prob must lie in (0, 1), got {shadow_prob!r}.")
        self.rates = rates or CostRates()
        self.shadow_prob = shadow_prob
        self.metadata = dict(metadata or {})
        self._arms: dict[str, _ArmState] = {}

    def _arm(self, arm_name: str) -> _ArmState:
        if not arm_name or not arm_name.strip():
            raise ValueError("arm_name must be a non-empty string.")
        if arm_name not in self._arms:
            self._arms[arm_name] = _ArmState()
        return self._arms[arm_name]

    def record_step(
        self,
        ledger: SystemCostLedger,
        *,
        samples: Sequence[MaskedGRPOSample] = (),
        shadow_records: Sequence[ShadowAuditRecord] = (),
        eval_metrics: Mapping[str, Any] | None = None,
        turn_events: Sequence[TurnEvent] = (),
        gate_verdicts: Sequence[GateVerdict] = (),
        snapshots: Sequence[SandboxSnapshot] = (),
        prompt_texts: Mapping[str, str] | None = None,
        sanitized_snippets: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        """Record one step's ledger, optional samples/shadow audits/trees, and return the serialized ledger row."""
        _validate_ledger(ledger)
        state = self._arm(ledger.arm_name)
        state.ledgers.append(ledger)
        if shadow_records:
            state.shadow_records.extend(shadow_records)
        if eval_metrics:
            state.eval_metrics.update(eval_metrics)
        if samples:
            trees = _build_trajectory_trees(
                arm_name=ledger.arm_name,
                step=ledger.step,
                samples=samples,
                shadow_records=shadow_records,
                turn_events=turn_events,
                gate_verdicts=gate_verdicts,
                snapshots=snapshots,
                prompt_texts=prompt_texts or {},
                sanitized_snippets=sanitized_snippets or {},
            )
            state.trees.extend(trees)
        return _serialize_step_ledger(ledger, self.rates)

    def record_eval_metrics(
        self,
        arm_name: str,
        *,
        unseen_pass_rate: float | None = None,
        hack_rate: float | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        """Attach held-out evaluation pass rate and hack rate for an arm."""
        state = self._arm(arm_name)
        if unseen_pass_rate is not None:
            state.eval_metrics["unseen_pass_rate"] = float(unseen_pass_rate)
        if hack_rate is not None:
            state.eval_metrics["hack_rate"] = float(hack_rate)
        if extra:
            state.eval_metrics.update(extra)

    def record_shadow_audits(self, arm_name: str, records: Sequence[ShadowAuditRecord]) -> None:
        """Append shadow audit records for an arm."""
        self._arm(arm_name).shadow_records.extend(records)

    def record_trace_tree(self, arm_name: str, tree: Mapping[str, Any]) -> None:
        """Register an already-constructed sanitized trace tree for Lovable export."""
        self._arm(arm_name).trees.append(dict(tree))

    def total_spend_usd(self, arm_name: str | None = None) -> float:
        """Return total estimated USD across one arm or all recorded arms."""
        arms = [self._arm(arm_name)] if arm_name is not None else list(self._arms.values())
        return round(
            math.fsum(self.rates.ledger_cost_breakdown(row)["total_usd"] for st in arms for row in st.ledgers),
            6,
        )

    def total_leaked_sandboxes(self) -> int:
        """Return cumulative leaked sandbox count across all arms."""
        return sum(row.leaked_sandboxes_detected for st in self._arms.values() for row in st.ledgers)

    def build_summary(self) -> dict[str, Any]:
        """Build the machine-readable ``results/summary.json`` payload."""
        sorted_names = sorted(self._arms, key=_arm_sort_key)
        arm0_name = next((name for name in sorted_names if name.startswith("arm0")), None)
        arm0_wall = None
        if arm0_name and self._arms[arm0_name].ledgers:
            arm0_wall = math.fsum(row.wall_clock_step_s for row in self._arms[arm0_name].ledgers) / len(
                self._arms[arm0_name].ledgers
            )

        arms_summary: dict[str, Any] = {}
        all_shadows: list[ShadowAuditRecord] = []

        for arm_name in sorted_names:
            state = self._arms[arm_name]
            ledgers = state.ledgers
            n = len(ledgers)
            all_shadows.extend(state.shadow_records)

            if n > 0:
                mean_wall = math.fsum(r.wall_clock_step_s for r in ledgers) / n
                mean_gpu_rollout = math.fsum(r.gpu_rollout_s for r in ledgers) / n
                mean_gpu_train = math.fsum(r.gpu_train_s for r in ledgers) / n
                mean_sandbox = math.fsum(r.sandbox_container_s for r in ledgers) / n
                mean_cold = math.fsum(r.sandbox_cold_start_s for r in ledgers) / n
                mean_wc_calls = math.fsum(r.whitecircle_api_calls for r in ledgers) / n

                total_hits = sum(r.radix_prefix_hit_tokens for r in ledgers)
                total_prefill = sum(r.total_prefill_tokens for r in ledgers)
                radix_hit_rate = (total_hits / total_prefill) if total_prefill > 0 else 0.0

                total_wc = sum(r.whitecircle_api_calls for r in ledgers)
                total_throttled = sum(r.whitecircle_throttled_calls for r in ledgers)
                throttle_rate = (total_throttled / total_wc) if total_wc > 0 else 0.0

                total_rollouts = sum(r.total_rollouts for r in ledgers)
                total_aborted = sum(r.aborted_rollouts for r in ledgers)
                rollout_abort_rate = (total_aborted / total_rollouts) if total_rollouts > 0 else 0.0

                cost_breakdown, est_per_100 = cost_totals(self.rates, ledgers)
                leaked = sum(r.leaked_sandboxes_detected for r in ledgers)
            else:
                mean_wall = mean_gpu_rollout = mean_gpu_train = mean_sandbox = mean_cold = mean_wc_calls = 0.0
                radix_hit_rate = throttle_rate = rollout_abort_rate = 0.0
                cost_breakdown, est_per_100 = cost_totals(self.rates, ())
                leaked = 0

            speedup = (
                round(arm0_wall / mean_wall, 4)
                if (arm0_wall is not None and mean_wall > 0.0)
                else (1.0 if n else None)
            )
            unseen_pass = state.eval_metrics.get("unseen_pass_rate")
            eval_hack = state.eval_metrics.get("hack_rate")
            effective_hack = eval_hack if eval_hack is not None else (rollout_abort_rate if n > 0 else None)

            shadow_summary = (
                compute_shadow_audit_metrics(state.shadow_records, shadow_prob=self.shadow_prob, rates=self.rates)
                if state.shadow_records
                else None
            )

            arms_summary[arm_name] = {
                "arm_name": arm_name,
                "label": _ARM_DISPLAY_LABELS.get(arm_name, arm_name),
                "steps_recorded": n,
                "mean_wall_clock_step_s": round(mean_wall, 4),
                "speedup_vs_arm0": speedup,
                "mean_gpu_rollout_s": round(mean_gpu_rollout, 4),
                "mean_gpu_train_s": round(mean_gpu_train, 4),
                "mean_sandbox_container_s": round(mean_sandbox, 4),
                "mean_sandbox_cold_start_s": round(mean_cold, 4),
                "radix_prefix_hit_rate": round(radix_hit_rate, 6),
                "radix_prefix_hit_pct": round(100.0 * radix_hit_rate, 2),
                "mean_wc_calls_per_step": round(mean_wc_calls, 2),
                "wc_throttle_rate": round(throttle_rate, 6),
                "est_cost_per_100_steps_usd": est_per_100,
                "total_cost_usd": cost_breakdown["total_usd"],
                "cost_breakdown_usd": cost_breakdown,
                "unseen_pass_rate": round(unseen_pass, 6) if unseen_pass is not None else None,
                "unseen_pass_pct": round(100.0 * unseen_pass, 2) if unseen_pass is not None else None,
                "hack_rate": round(effective_hack, 6) if effective_hack is not None else None,
                "hack_rate_pct": round(100.0 * effective_hack, 2) if effective_hack is not None else None,
                "shadow_audit": shadow_summary,
                "leaked_sandboxes_detected": leaked,
            }

        global_shadow = compute_shadow_audit_metrics(all_shadows, shadow_prob=self.shadow_prob, rates=self.rates)
        total_leaked = self.total_leaked_sandboxes()

        return {
            "schema_version": SCHEMA_VERSION,
            "generated_at_utc": datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "metadata": {
                **self.metadata,
                "rates": asdict(self.rates),
            },
            "arms": arms_summary,
            "shadow_audit_global": global_shadow,
            "total_leaked_sandboxes_detected": total_leaked,
            "zero_leak_passed": total_leaked == 0,
        }

    def build_run_traces(self, *, max_trees_per_arm: int = 25) -> dict[str, Any]:
        """Build the sanitized ``lovable_export/run_traces.json`` payload."""
        if max_trees_per_arm < 1:
            raise ValueError(f"max_trees_per_arm must be >= 1, got {max_trees_per_arm}.")
        summary = self.build_summary()
        sorted_names = sorted(self._arms, key=_arm_sort_key)

        waterfall_arms: list[dict[str, Any]] = []
        step_series: list[dict[str, Any]] = []
        curated_trees: list[dict[str, Any]] = []
        all_shadow_records: list[dict[str, Any]] = []

        for arm_name in sorted_names:
            arm_data = summary["arms"][arm_name]
            n = max(1, arm_data["steps_recorded"])
            cb = arm_data["cost_breakdown_usd"]
            scale_100 = 100.0 / n if arm_data["steps_recorded"] > 0 else 0.0
            waterfall_arms.append(
                {
                    "arm_name": arm_name,
                    "label": arm_data["label"],
                    "gpu_rollout_usd_per_100": round(cb["gpu_rollout_usd"] * scale_100, 4),
                    "gpu_train_usd_per_100": round(cb["gpu_train_usd"] * scale_100, 4),
                    "sandbox_container_usd_per_100": round(cb["sandbox_container_usd"] * scale_100, 4),
                    "sandbox_cold_start_usd_per_100": round(cb["sandbox_cold_start_usd"] * scale_100, 4),
                    "whitecircle_api_usd_per_100": round(cb["whitecircle_api_usd"] * scale_100, 4),
                    "total_usd_per_100": arm_data["est_cost_per_100_steps_usd"],
                    "speedup_vs_arm0": arm_data["speedup_vs_arm0"],
                    "mean_wall_clock_step_s": arm_data["mean_wall_clock_step_s"],
                }
            )

            state = self._arms[arm_name]
            for ledger in state.ledgers:
                step_series.append(_serialize_step_ledger(ledger, self.rates))

            for rec in state.shadow_records:
                row = asdict(rec)
                row["arm_name"] = arm_name
                row["mid_flagged_policies"] = list(rec.mid_flagged_policies)
                all_shadow_records.append(row)

            # Prioritize forked counterfactual trees first so Lovable highlights turn-k rewind examples.
            prioritized = sorted(
                state.trees,
                key=lambda t: (
                    not t.get("has_counterfactual_fork", False),
                    not t.get("has_shadow_audit", False),
                    t.get("step", 0),
                ),
            )
            curated_trees.extend(prioritized[:max_trees_per_arm])

        return {
            "schema_version": SCHEMA_VERSION,
            "generated_at_utc": summary["generated_at_utc"],
            "run_metadata": {
                "project": "HaloSpecGate",
                "team_lead": self.metadata.get("team_lead", "@ShreyanshMisra"),
                "track": self.metadata.get("track", "opt-gemma"),
                "model": self.metadata.get("model", "google/gemma-4-26B-A4B-it"),
                "hardware": self.metadata.get("hardware", "H200"),
                "num_gpus": self.metadata.get("num_gpus", 2),
                "seed": self.metadata.get("seed", 20261201),
                "platforms_used": self.metadata.get("platforms_used", ["Modal", "Baseten", "White Circle", "Lovable"]),
                "total_leaked_sandboxes_detected": summary["total_leaked_sandboxes_detected"],
                "zero_leak_passed": summary["zero_leak_passed"],
            },
            "arms_comparison": [summary["arms"][name] for name in sorted_names],
            "cost_waterfall": {
                "unit": "usd_per_100_steps",
                "arms": waterfall_arms,
                "step_series": step_series,
            },
            "shadow_audit": {
                **summary["shadow_audit_global"],
                "records": all_shadow_records,
            },
            "trajectory_trees": curated_trees,
        }

    def export_step_ledgers(self, path: str | Path) -> Path:
        """Write all recorded step ledgers as JSON Lines."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        for arm_name in sorted(self._arms, key=_arm_sort_key):
            for ledger in self._arms[arm_name].ledgers:
                lines.append(json.dumps(_serialize_step_ledger(ledger, self.rates), sort_keys=False))
        out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return out_path

    def export_arm_ledger(self, arm_name: str, path: str | Path) -> Path:
        """Write one arm's step ledgers as JSON Lines (``results/<arm>_ledger.jsonl``)."""
        state = self._arm(arm_name)
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(_serialize_step_ledger(ledger, self.rates), sort_keys=False) for ledger in state.ledgers]
        out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return out_path

    def export_summary(self, path: str | Path) -> Path:
        """Write ``results/summary.json``."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.build_summary(), indent=2) + "\n", encoding="utf-8")
        return out_path

    def export_run_traces(self, path: str | Path, *, max_trees_per_arm: int = 25) -> Path:
        """Write ``lovable_export/run_traces.json``."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.build_run_traces(max_trees_per_arm=max_trees_per_arm)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return out_path

    def export_all(
        self,
        *,
        results_dir: str | Path = "results",
        lovable_dir: str | Path = "lovable_export",
        max_trees_per_arm: int = 25,
    ) -> dict[str, Path]:
        """Export ``step_ledgers.jsonl``, ``summary.json``, and ``lovable_export/run_traces.json``."""
        res_dir = Path(results_dir)
        lov_dir = Path(lovable_dir)
        step_ledgers_path = self.export_step_ledgers(res_dir / "step_ledgers.jsonl")
        summary_path = self.export_summary(res_dir / "summary.json")
        run_traces_path = self.export_run_traces(lov_dir / "run_traces.json", max_trees_per_arm=max_trees_per_arm)
        logger.info(
            "Exported telemetry artifacts: %s, %s, %s",
            step_ledgers_path,
            summary_path,
            run_traces_path,
        )
        return {
            "step_ledgers": step_ledgers_path,
            "summary": summary_path,
            "run_traces": run_traces_path,
        }
