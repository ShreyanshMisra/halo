"""One-GPU LoRA policy update over a step's ``MaskedGRPOSample`` rows, the merged-weight push to the rollout server
and the step's TensorBoard scalars under the keys Halo's trainers log (``train/loss``, ``train/reward``, ...)."""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, get_args

import torch

from halo_spec_gate.contracts import MaskedGRPOSample
from halo_spec_gate.credit_assigner import compute_dapo_token_loss

logger = logging.getLogger(__name__)

LossType = Literal["grpo", "dapo"]
ADAPTER_NAME = "default"
PEFT_PREFIX = "base_model.model."


class WeightSync(Protocol):
    def push(self, named: Sequence[tuple[str, torch.Tensor]]) -> None: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class PolicyUpdateConfig:
    """``loss_type`` picks the normalizer: ``grpo`` averages per-sequence token means, ``dapo`` divides every active
    token by the step's one active-token mass."""

    loss_type: LossType
    epsilon: float
    epsilon_high: float
    max_grad_norm: float

    def __post_init__(self) -> None:
        if self.loss_type not in get_args(LossType):
            raise ValueError(f"loss_type={self.loss_type!r} is not one of {get_args(LossType)}.")
        if self.max_grad_norm <= 0:
            raise ValueError(f"max_grad_norm must be positive, got {self.max_grad_norm}.")


@dataclass(frozen=True)
class PolicyStepStats:
    train_s: float
    sync_s: float
    loss: float
    grad_norm: float
    logratio_mean: float
    trained_sequences: int


def _active_mass(sample: MaskedGRPOSample) -> float:
    if not sample.include_in_gradient:
        return 0.0
    return sum(m * w for m, w in zip(sample.loss_mask, sample.token_weights, strict=True))


def sequence_loss_weights(samples: Sequence[MaskedGRPOSample], loss_type: LossType) -> list[float]:
    """Each sample's factor on its own ``compute_dapo_token_loss``, which divides by ``max(1, its mass)``, so the
    factors sum the step's loss as the chosen normalizer does over the whole batch."""
    mass = [_active_mass(sample) for sample in samples]
    if loss_type == "dapo":
        total = max(1.0, sum(mass))
        return [max(1.0, m) / total if m > 0 else 0.0 for m in mass]
    count = sum(m > 0 for m in mass)
    return [1.0 / count if m > 0 else 0.0 for m in mass]


def merged_lora_weights(model: torch.nn.Module) -> list[tuple[str, torch.Tensor]]:
    """``(Hub name, base + LoRA delta)`` of every LoRA-wrapped linear, in the base weight's dtype."""
    merged = []
    with torch.no_grad():
        for name, module in model.named_modules():
            if not hasattr(module, "get_delta_weight") or not hasattr(module, "base_layer"):
                continue
            base = module.base_layer.weight
            delta = module.get_delta_weight(ADAPTER_NAME)
            hub_name = f"{name.removeprefix(PEFT_PREFIX)}.weight"
            merged.append((hub_name, (base.float() + delta.float()).to(base.dtype).contiguous()))
    if not merged:
        raise RuntimeError("The policy holds no LoRA-wrapped linear, so a step would push nothing to the engine.")
    return merged


class LoraPolicyTrainer:
    """Owns the policy, its optimizer and schedule, the push to the engine and the run's event file."""

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        config: PolicyUpdateConfig,
        *,
        max_steps: int,
        weight_sync: WeightSync,
        writer: Any,
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.max_steps = max_steps
        self._sync = weight_sync
        self._writer = writer
        self._params = [p for p in model.parameters() if p.requires_grad]
        if not self._params:
            raise ValueError("The policy has no trainable parameter.")
        self._device = self._params[0].device

    def log_training_args(self, args: Mapping[str, Any]) -> None:
        """Written as transformers' TensorBoardCallback writes it, the ``args/text_summary`` a run's reader keys on."""
        self._writer.add_text("args", json.dumps(dict(args), indent=2, sort_keys=True, default=str))

    def train_step(
        self,
        samples: Sequence[MaskedGRPOSample],
        *,
        step: int,
        temperature: float,
        rollout_metrics: Mapping[str, float],
    ) -> PolicyStepStats:
        """One optimizer step over ``samples`` sampled at ``temperature``, then the push of the merged weights when any
        sample trained. Raises on a non-finite gradient norm, which would write NaN into the policy and the engine."""
        if temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}.")
        started = time.perf_counter()
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        loss_sum, ratio_sum, ratio_mass, trained = 0.0, 0.0, 0.0, 0
        for sample, factor in zip(samples, sequence_loss_weights(samples, self.config.loss_type), strict=True):
            # A zero advantage zeroes the surrogate's gradient, so its forward would only cost time.
            if factor == 0.0 or sample.advantage == 0.0:
                continue
            loss, ratio_total, mass = self._sequence_loss(sample, temperature)
            (loss * factor).backward()
            loss_sum += loss.item() * factor
            ratio_sum += ratio_total
            ratio_mass += mass
            trained += 1
        grad_norm = torch.nn.utils.clip_grad_norm_(self._params, self.config.max_grad_norm).item()
        if trained and not math.isfinite(grad_norm):
            raise FloatingPointError(f"Step {step}: gradient norm is {grad_norm}; the update is not applied.")
        if trained:
            self.optimizer.step()
        self.scheduler.step()
        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
        train_s = time.perf_counter() - started
        sync_s = 0.0
        if trained:
            started = time.perf_counter()
            self.model.eval()
            self._sync.push(merged_lora_weights(self.model))
            sync_s = time.perf_counter() - started
        stats = PolicyStepStats(
            train_s=train_s,
            sync_s=sync_s,
            loss=loss_sum,
            grad_norm=grad_norm,
            logratio_mean=ratio_sum / ratio_mass if ratio_mass else 0.0,
            trained_sequences=trained,
        )
        self._log(step, stats, rollout_metrics)
        return stats

    def save_adapter(self, directory: Path) -> Path:
        """Write the LoRA adapter (``adapter_config.json`` and its weights) under ``directory`` and return it. Raises
        when the policy is not a PEFT model, which would save the whole base model instead of the adapter."""
        if not hasattr(self.model, "peft_config"):
            raise TypeError("save_adapter needs a PEFT model; the policy carries no peft_config.")
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(directory))
        return directory

    def close(self) -> None:
        try:
            self._sync.close()
        finally:
            self._writer.close()

    def _sequence_loss(self, sample: MaskedGRPOSample, temperature: float) -> tuple[torch.Tensor, float, float]:
        """The sample's DAPO surrogate over its active tokens, the summed weighted log-ratio and its weight mass.
        Logits are taken only at the positions that predict an active token: a 262k vocabulary over every position
        would not fit beside the model."""
        weights = torch.tensor(
            [m * w for m, w in zip(sample.loss_mask, sample.token_weights, strict=True)], dtype=torch.float32
        )
        positions = (weights[1:] > 0).nonzero().squeeze(1)  # Position j predicts token j + 1.
        old = torch.tensor(sample.old_logprobs, dtype=torch.float32)[positions + 1].to(self._device)
        token_weights = weights[positions + 1].to(self._device)
        positions = positions.to(self._device)
        ids = torch.tensor(sample.token_ids, device=self._device)
        logits = self.model(input_ids=ids.unsqueeze(0), logits_to_keep=positions).logits[0]
        logprobs = torch.log_softmax(logits.float() / temperature, dim=-1)
        new = logprobs.gather(-1, ids[positions + 1].unsqueeze(-1)).squeeze(-1)
        loss = compute_dapo_token_loss(
            new_logprobs=[new],
            old_logprobs=[old],
            loss_masks=[torch.ones_like(token_weights)],
            token_weights=[token_weights],
            advantages=[sample.advantage],
            eps_low=self.config.epsilon,
            eps_high=self.config.epsilon_high,
        )
        logratio = (new.detach() - old) * token_weights
        return loss, logratio.sum().item(), token_weights.sum().item()

    def _log(self, step: int, stats: PolicyStepStats, rollout_metrics: Mapping[str, float]) -> None:
        scalars = {
            "loss": stats.loss,
            "grad_norm": stats.grad_norm,
            "learning_rate": self.scheduler.get_last_lr()[0],
            "sampling/logratio_mean": stats.logratio_mean,
            "phase_time/train_s": stats.train_s,
            "phase_time/sync_max_s": stats.sync_s,
            "parallelism/dp_size": 1.0,
            "spec_gate/trained_sequences": float(stats.trained_sequences),
            **rollout_metrics,
        }
        for key, value in scalars.items():
            self._writer.add_scalar(f"train/{key}", value, step)
        self._writer.flush()


def _lora_target_pattern(modules: Sequence[str]) -> str:
    """Text-decoder projections only: Gemma 4's vision and audio towers carry the same module names."""
    return rf"^(?!.*(?:vision|audio)).*\.(?:{'|'.join(map(re.escape, modules))})$"


def build_lora_policy_trainer(
    halo_config: Mapping[str, Any],
    *,
    device: torch.device,
    weight_sync: WeightSync,
) -> LoraPolicyTrainer:
    """Load ``model_name_or_path`` on ``device`` with the config's LoRA, AdamW and schedule, logging under its
    ``output_dir``. Raises unless the config trains LoRA (``use_peft: true``) for a positive ``max_steps``."""
    from peft import LoraConfig, get_peft_model  # noqa: PLC0415 - training extra, absent from the CPU test env
    from torch.utils.tensorboard import SummaryWriter  # noqa: PLC0415 - needs the tensorboard extra
    from transformers import AutoModelForCausalLM, TrainingArguments, get_scheduler  # noqa: PLC0415 - training extra

    if not halo_config.get("use_peft"):
        raise ValueError("The spec-gate trainer trains LoRA only: set use_peft: true.")
    max_steps = int(halo_config["max_steps"])
    if max_steps < 1:
        raise ValueError(f"max_steps must be positive, got {max_steps}.")
    defaults = {f.name: f.default for f in dataclasses.fields(TrainingArguments)}
    model = AutoModelForCausalLM.from_pretrained(
        halo_config["model_name_or_path"],
        dtype=torch.bfloat16,
        attn_implementation=halo_config.get("attn_implementation", "sdpa"),
        device_map={"": device},
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=halo_config.get("gradient_checkpointing_kwargs"))
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=int(halo_config["lora_r"]),
            lora_alpha=int(halo_config["lora_alpha"]),
            target_modules=_lora_target_pattern(halo_config["lora_target_modules"]),
            task_type="CAUSAL_LM",
        ),
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(halo_config["learning_rate"]),
        weight_decay=float(halo_config.get("weight_decay", defaults["weight_decay"])),
    )
    scheduler = get_scheduler(
        halo_config.get("lr_scheduler_type", defaults["lr_scheduler_type"]),
        optimizer,
        num_warmup_steps=int(halo_config.get("warmup_steps", defaults["warmup_steps"])),
        num_training_steps=max_steps,
    )
    epsilon = float(halo_config["epsilon"])
    config = PolicyUpdateConfig(
        loss_type=halo_config["loss_type"],
        epsilon=epsilon,
        epsilon_high=float(halo_config.get("epsilon_high", epsilon)),
        max_grad_norm=float(halo_config.get("max_grad_norm", defaults["max_grad_norm"])),
    )
    logger.info("LoRA policy on %s: %d trainable tensors, loss_type=%s.", device, len(trainable), config.loss_type)
    return LoraPolicyTrainer(
        model,
        optimizer,
        scheduler,
        config,
        max_steps=max_steps,
        weight_sync=weight_sync,
        writer=SummaryWriter(log_dir=halo_config["output_dir"]),
    )
