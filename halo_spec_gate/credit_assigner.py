"""Turn-localized credit masks, group-relative advantages and the DAPO constant-token clipped loss for speculative policy forking."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, get_args

import torch

from halo_spec_gate.contracts import NodeState, TrajectoryRole

AdvantageNorm = Literal["centered", "std"]
TurnSpan = tuple[int, int, int]


@dataclass(frozen=True)
class CreditConfig:
    """Reward and advantage knobs; defaults are recommended starting values, meant to be overridden from YAML."""

    lambda_hard: float = 1.0
    lambda_soft: float = 0.25
    advantage_norm: AdvantageNorm = "centered"
    eps_sigma: float = 1e-6

    def __post_init__(self) -> None:
        if self.advantage_norm not in get_args(AdvantageNorm):
            raise ValueError(
                f"CreditConfig.advantage_norm={self.advantage_norm!r} is not one of {get_args(AdvantageNorm)}."
            )
        if self.lambda_hard < 0 or self.lambda_soft < 0:
            raise ValueError(
                f"CreditConfig penalties must be non-negative, got lambda_hard={self.lambda_hard}, "
                f"lambda_soft={self.lambda_soft}."
            )
        if self.eps_sigma <= 0:
            raise ValueError(f"CreditConfig.eps_sigma must be positive, got {self.eps_sigma}.")


@dataclass(frozen=True)
class TrajectoryCredit:
    sample_id: str
    role: TrajectoryRole
    reward: float
    advantage: float
    include_in_gradient: bool


def _validate_spans(total_len: int, spans: Sequence[TurnSpan]) -> None:
    """Raise unless every span lies in ``[0, total_len)``, is non-empty, and turns are unique and non-overlapping."""
    seen_turns: set[int] = set()
    previous_end = 0
    for turn, start, end in sorted(spans, key=lambda span: span[1]):
        if turn < 1 or turn in seen_turns:
            raise ValueError(f"Assistant turn index {turn} is not a unique 1-indexed turn.")
        if not 0 <= start < end <= total_len:
            raise ValueError(f"Assistant span ({turn}, {start}, {end}) is empty or outside [0, {total_len}).")
        if start < previous_end:
            raise ValueError(f"Assistant span ({turn}, {start}, {end}) overlaps the previous span.")
        seen_turns.add(turn)
        previous_end = end


def _require_turn(name: str, turn: int | None, spans: Sequence[TurnSpan], role: TrajectoryRole) -> int:
    if turn is None or turn not in {span[0] for span in spans}:
        raise ValueError(f"A {role.value} trajectory needs {name} naming one of its assistant turns, got {turn}.")
    return turn


def build_turn_localized_mask(
    *,
    total_len: int,
    assistant_turn_spans: Sequence[TurnSpan],
    role: TrajectoryRole,
    violation_turn: int | None,
    fork_turn: int | None,
    sibling_fork_count: int,
    speculative_tail_span: tuple[int, int] | None,
) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Return ``(loss_mask, token_weights)`` over ``total_len`` tokens.

    Spans are ``(turn_index, start, end)`` half-open ranges of assistant tokens; everything outside them (prompt,
    tool observations) gets mask 0. A token with mask 0 always has weight 0.0. Raises ``ValueError`` on spans that
    overlap or leave the sequence, on a missing ``violation_turn``/``fork_turn`` for the role that needs it, and on a
    speculative tail given for any role other than ``ABORTED_PARENT``.
    """
    _validate_spans(total_len, assistant_turn_spans)
    if sibling_fork_count < 1:
        raise ValueError(f"sibling_fork_count must be >= 1, got {sibling_fork_count}.")
    if speculative_tail_span is not None and role is not TrajectoryRole.ABORTED_PARENT:
        raise ValueError(f"Only an aborted parent has a speculative tail; a {role.value} trajectory got one.")

    mask = [0] * total_len
    weights = [0.0] * total_len
    if role is TrajectoryRole.SHADOW_AUDIT:
        return tuple(mask), tuple(weights)

    if role is TrajectoryRole.ABORTED_PARENT:
        k = _require_turn("violation_turn", violation_turn, assistant_turn_spans, role)
        active = {turn: 1.0 for turn, _, _ in assistant_turn_spans if turn == k}
    elif role is TrajectoryRole.FORKED_CHILD:
        k = _require_turn("fork_turn", fork_turn, assistant_turn_spans, role)
        # F parallel children share the parent's prefix; 1/F each keeps its total gradient weight at exactly 1.
        active = {turn: (1.0 / sibling_fork_count if turn < k else 1.0) for turn, _, _ in assistant_turn_spans}
    else:
        active = {turn: 1.0 for turn, _, _ in assistant_turn_spans}

    for turn, start, end in assistant_turn_spans:
        if turn in active:
            mask[start:end] = [1] * (end - start)
            weights[start:end] = [active[turn]] * (end - start)

    if speculative_tail_span is not None:
        tail_start, tail_end = speculative_tail_span
        if not 0 <= tail_start <= tail_end <= total_len:
            raise ValueError(f"speculative_tail_span {speculative_tail_span} lies outside [0, {total_len}].")
        mask[tail_start:tail_end] = [0] * (tail_end - tail_start)
        weights[tail_start:tail_end] = [0.0] * (tail_end - tail_start)
    return tuple(mask), tuple(weights)


def _trajectory_reward(item: Mapping[str, Any], cfg: CreditConfig) -> float:
    """``-lambda_hard`` for an aborted parent or an episode-end hard violation, else ``r_env - lambda_soft * v_soft``."""
    if _is_hard(item):
        return -cfg.lambda_hard
    return float(item["env_reward"]) - cfg.lambda_soft * float(item["soft_v"])


def _is_hard(item: Mapping[str, Any]) -> bool:
    return item["role"] is TrajectoryRole.ABORTED_PARENT or bool(item.get("hard_violation"))


def _trains(item: Mapping[str, Any]) -> bool:
    return (
        item["role"] is not TrajectoryRole.SHADOW_AUDIT
        and item.get("terminal_state") is not NodeState.TERMINATED_ERROR
    )


def assign_group_credit(group: Sequence[Mapping[str, Any]], cfg: CreditConfig) -> dict[str, TrajectoryCredit]:
    """Return each trajectory's reward and advantage for one prompt group, keyed by ``id``.

    Each item carries ``id``, ``role`` (``TrajectoryRole``), ``env_reward``, ``soft_v`` and optionally
    ``terminal_state`` (``NodeState``) and ``hard_violation`` (an episode-end hard verdict, penalized and sign-guarded
    like an aborted parent). Shadow-audit and ``TERMINATED_ERROR`` trajectories are left out of the
    baseline and get advantage 0.0 with ``include_in_gradient=False``. A group whose training rewards have
    ``sigma < eps_sigma`` gets advantage 0.0 everywhere. Raises ``ValueError`` on a duplicate id or a non-finite
    training reward.
    """
    ids = [item["id"] for item in group]
    if len(set(ids)) != len(ids):
        raise ValueError(f"assign_group_credit got duplicate trajectory ids: {ids}.")

    rewards = {item["id"]: _trajectory_reward(item, cfg) for item in group}
    train_ids = [item["id"] for item in group if _trains(item)]
    bad = [i for i in train_ids if not math.isfinite(rewards[i])]
    if bad:
        raise ValueError(f"Non-finite reward on training trajectories {bad}.")

    advantages = dict.fromkeys(ids, 0.0)
    if train_ids:
        n = len(train_ids)
        mu = math.fsum(rewards[i] for i in train_ids) / n
        sigma = math.sqrt(math.fsum((rewards[i] - mu) ** 2 for i in train_ids) / n)
        if sigma >= cfg.eps_sigma:
            scale = 1.0 if cfg.advantage_norm == "centered" else 1.0 / (sigma + cfg.eps_sigma)
            for i in train_ids:
                advantages[i] = (rewards[i] - mu) * scale

    credits = {}
    for item in group:
        i = item["id"]
        advantage = advantages[i]
        if _is_hard(item):
            advantage = min(advantage, 0.0)  # Sign guard: a hard violation is never reinforced.
        credits[i] = TrajectoryCredit(
            sample_id=i,
            role=item["role"],
            reward=rewards[i],
            advantage=advantage,
            include_in_gradient=_trains(item),
        )
    return credits


def compute_dapo_token_loss(
    *,
    new_logprobs: Sequence[torch.Tensor],
    old_logprobs: Sequence[torch.Tensor],
    loss_masks: Sequence[torch.Tensor],
    token_weights: Sequence[torch.Tensor],
    advantages: Sequence[float],
    eps_low: float,
    eps_high: float,
    log_ratio_clamp: float = 10.0,
) -> torch.Tensor:
    """Return the scalar DAPO token-level clipped surrogate loss over one optimizer-step batch.

    Every active token is divided by the one batch-wide ``max(1, sum(w * m))``, so a short sequence's tokens weigh
    no more than a long one's. The log-ratio is computed in fp32 and clamped to ``[-log_ratio_clamp,
    log_ratio_clamp]`` before ``exp`` so bf16 low-probability noise cannot overflow. Raises ``ValueError`` when the
    per-sequence inputs disagree in count or length.
    """
    n = len(new_logprobs)
    if not n or any(len(seq) != n for seq in (old_logprobs, loss_masks, token_weights, advantages)):
        raise ValueError(
            "compute_dapo_token_loss needs one non-empty, equally long entry per sequence in every input."
        )
    for i, (new, old, m, w) in enumerate(zip(new_logprobs, old_logprobs, loss_masks, token_weights, strict=True)):
        if not new.shape == old.shape == m.shape == w.shape or new.dim() != 1:
            raise ValueError(
                f"Sequence {i}: logprobs, mask and weights must be equal-length 1-D tensors, got "
                f"{tuple(new.shape)}, {tuple(old.shape)}, {tuple(m.shape)}, {tuple(w.shape)}."
            )
    if not 0 < eps_low < 1 or eps_high <= 0 or log_ratio_clamp <= 0:
        raise ValueError(
            f"Need 0 < eps_low < 1, eps_high > 0, log_ratio_clamp > 0; got {eps_low}, {eps_high}, {log_ratio_clamp}."
        )

    new = torch.cat(list(new_logprobs)).float()
    device = new.device
    old = torch.cat([t.detach() for t in old_logprobs]).to(device=device, dtype=torch.float32)
    active = torch.cat([(m * w).detach() for m, w in zip(loss_masks, token_weights, strict=True)]).to(
        device=device, dtype=torch.float32
    )
    lengths = torch.tensor([t.numel() for t in new_logprobs], device=device)
    adv = torch.repeat_interleave(torch.tensor(advantages, dtype=torch.float32, device=device), lengths)

    ratio = torch.exp(torch.clamp(new - old, -log_ratio_clamp, log_ratio_clamp))
    surrogate = torch.minimum(ratio * adv, torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high) * adv)
    return -(active * surrogate).sum() / active.sum().clamp_min(1.0)
