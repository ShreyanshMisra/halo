"""Multi-turn DAPO with a frozen SFT adapter, dynamic groups and a per-turn KL penalty."""

import statistics

import torch
from transformers import get_cosine_schedule_with_warmup

from halo_spec_gate.contracts import ForkLineage, MaskedGRPOSample, TrajectoryRole
from halo_spec_gate.credit_assigner import compute_dapo_token_loss
from halo_spec_gate.lora_trainer import LoraPolicyTrainer, PolicyUpdateConfig


def group_samples(group):
    rewards = [log["reward"] for _, log in group]
    if any(reward is None for reward in rewards):
        return []
    mean = statistics.mean(rewards)
    deviation = statistics.pstdev(rewards)
    if deviation == 0:
        return []
    samples = []
    for (turns, log), reward in zip(group, rewards, strict=True):
        total = sum(len(turn.assistant_token_ids) for turn in turns)
        if not total:
            continue
        for index, turn in enumerate(turns):
            n = len(turn.prefix_token_ids)
            k = len(turn.assistant_token_ids)
            if not k:
                continue
            samples.append(
                MaskedGRPOSample(
                    sample_id=f"{log['id']}/{index}",
                    prompt_id=log["task"],
                    group_id=log["task"],
                    role=TrajectoryRole.STANDARD,
                    lineage=ForkLineage(log["id"], None, None, 0),
                    token_ids=turn.prefix_token_ids + turn.assistant_token_ids,
                    old_logprobs=(0.0,) * n + turn.assistant_logprobs,
                    loss_mask=(0,) * n + (1,) * k,
                    token_weights=(0.0,) * n + (1.0 / total,) * k,
                    reward=reward,
                    advantage=(reward - mean) / (deviation + 1e-6),
                    violation_turn=None,
                    flagged_policies=(),
                    include_in_gradient=True,
                )
            )
    return samples


class DynamicGroups:
    """Accumulate only on-policy groups with nonzero reward variance."""

    def __init__(self, target, unanimous_limit):
        self.target = target
        self.unanimous_limit = unanimous_limit
        self.groups = []
        self.logs = []
        self.unanimous = 0

    @property
    def needed(self):
        return self.target - len(self.groups)

    def offer(self, group):
        rewards = [log["reward"] for _, log in group]
        if any(reward is None for reward in rewards):
            self.unanimous = 0
            return "unscored"
        if len(set(rewards)) == 1:
            self.unanimous += 1
            return "unanimous"
        self.unanimous = 0
        samples = group_samples(group)
        if not samples:
            raise RuntimeError("Mixed rewards but no sampled tokens were eligible for GRPO")
        self.groups.append(samples)
        self.logs.extend(log for _, log in group)
        return "active"

    def take(self):
        if self.needed:
            raise ValueError("An update requires all active groups")
        samples = [s for group in self.groups for s in group]
        self.groups.clear()
        logs, self.logs = self.logs, []
        return samples, logs

    def stop_reason(self):
        if self.unanimous >= self.unanimous_limit:
            return f"{self.unanimous_limit} consecutive unanimous prompt groups"
        return None


class SpecGateGRPOTrainer(LoraPolicyTrainer):
    """Update the default adapter and push its merged weights to the rollout engine.

    The base train_step skips zero advantages before computing either term.
    DAPO uses episode token weights. KL is a separate mean for each retained turn.
    """

    def __init__(self, *args, kl_coef, **kwargs):
        super().__init__(*args, **kwargs)
        self.kl_coef = kl_coef
        self.kl_observations = []

    @classmethod
    def for_policy(cls, model, config, sync, writer):
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=config["learning_rate"])
        scheduler = get_cosine_schedule_with_warmup(optimizer, 2, config["max_updates"])
        return cls(
            model,
            optimizer,
            scheduler,
            PolicyUpdateConfig("dapo", config["epsilon_low"], config["epsilon_high"], 1),
            max_steps=config["max_updates"],
            weight_sync=sync,
            writer=writer,
            kl_coef=config["kl_coef"],
        )

    def train_step(self, samples, *, step, temperature, rollout_metrics):
        self.kl_observations.clear()
        return super().train_step(samples, step=step, temperature=temperature, rollout_metrics=rollout_metrics)

    def _sequence_loss(self, sample, temperature):
        ids = torch.tensor(sample.token_ids, device=self._device)
        active = torch.tensor(sample.loss_mask, device=self._device)[1:].nonzero().flatten()
        target = ids[active + 1].unsqueeze(-1)
        weights = torch.tensor(sample.token_weights, device=self._device)[active + 1]
        old = torch.tensor(sample.old_logprobs, device=self._device)[active + 1]

        def logprobs():
            logits = self.model(input_ids=ids[None, :], logits_to_keep=active, use_cache=False).logits[0]
            return torch.log_softmax(logits.float() / temperature, -1).gather(-1, target).squeeze(-1)

        self.model.set_adapter("anchor")
        try:
            with torch.no_grad():
                reference = logprobs()
        finally:
            self.model.set_adapter("default")
        new = logprobs()
        loss = compute_dapo_token_loss(
            new_logprobs=[new],
            old_logprobs=[old],
            loss_masks=[torch.ones_like(weights)],
            token_weights=[weights],
            advantages=[sample.advantage],
            eps_low=self.config.epsilon,
            eps_high=self.config.epsilon_high,
        )
        gap = reference - new
        kl = ((gap.expm1() - gap) * weights).sum() / weights.sum()
        self.kl_observations.append((kl.detach().item(), weights.sum().item()))
        return loss + self.kl_coef * kl, ((new.detach() - old) * weights).sum().item(), weights.sum().item()
