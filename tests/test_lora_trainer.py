"""The spec-gate LoRA trainer: its per-sequence factors reproduce the batch loss, a step moves the policy toward
positive-advantage tokens and pushes the merged weights, and a step with nothing to learn pushes nothing."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from halo_spec_gate.contracts import ForkLineage, MaskedGRPOSample, TrajectoryRole
from halo_spec_gate.credit_assigner import compute_dapo_token_loss
from halo_spec_gate.lora_trainer import (
    LoraPolicyTrainer,
    PolicyUpdateConfig,
    merged_lora_weights,
    sequence_loss_weights,
)

VOCAB = 11


def _sample(sample_id, tokens, mask, advantage, *, weights=None, old=None):
    return MaskedGRPOSample(
        sample_id=sample_id,
        prompt_id="p",
        group_id="g",
        role=TrajectoryRole.STANDARD,
        lineage=ForkLineage(sample_id, None, None, 0),
        token_ids=tuple(tokens),
        old_logprobs=tuple(old or [0.0] * len(tokens)),
        loss_mask=tuple(mask),
        token_weights=tuple(weights or [float(m) for m in mask]),
        reward=0.0,
        advantage=advantage,
        violation_turn=None,
        flagged_policies=(),
        include_in_gradient=True,
    )


@pytest.mark.parametrize("loss_type", ["grpo", "dapo"])
def test_sequence_factors_sum_to_the_batch_loss(loss_type):
    torch.manual_seed(0)
    samples = [
        _sample("a", [1, 2, 3, 4, 5], [0, 1, 1, 1, 0], 0.7, weights=[0, 0.5, 0.5, 1, 0]),
        _sample("b", [1, 2, 3], [0, 0, 1], -0.4),
        _sample("c", [1, 2, 3, 4], [0, 0, 0, 0], 1.0),
    ]
    new = [torch.randn(len(s.token_ids)) for s in samples]
    old = [torch.randn(len(s.token_ids)) for s in samples]
    masks = [torch.tensor(s.loss_mask, dtype=torch.float32) for s in samples]
    weights = [torch.tensor(s.token_weights) for s in samples]
    kwargs = {"eps_low": 0.2, "eps_high": 0.28}

    factors = sequence_loss_weights(samples, loss_type)
    summed = sum(
        f
        * compute_dapo_token_loss(
            new_logprobs=[n], old_logprobs=[o], loss_masks=[m], token_weights=[w], advantages=[s.advantage], **kwargs
        )
        for f, n, o, m, w, s in zip(factors, new, old, masks, weights, samples, strict=True)
        if f
    )
    per_sequence = [
        compute_dapo_token_loss(
            new_logprobs=[n], old_logprobs=[o], loss_masks=[m], token_weights=[w], advantages=[s.advantage], **kwargs
        )
        for n, o, m, w, s in zip(new[:2], old[:2], masks[:2], weights[:2], samples[:2], strict=True)
    ]
    expected = (
        compute_dapo_token_loss(
            new_logprobs=new,
            old_logprobs=old,
            loss_masks=masks,
            token_weights=weights,
            advantages=[s.advantage for s in samples],
            **kwargs,
        )
        if loss_type == "dapo"
        else sum(per_sequence) / 2
    )
    assert factors[2] == 0.0
    assert math.isclose(float(summed), float(expected), rel_tol=1e-6)


class _LoraLinear(torch.nn.Module):
    """The two attributes merged_lora_weights reads off a PEFT LoRA linear."""

    def __init__(self, dim):
        super().__init__()
        self.base_layer = torch.nn.Linear(dim, VOCAB, bias=False)
        self.base_layer.weight.requires_grad_(False)
        self.lora_a = torch.nn.Parameter(torch.zeros(2, dim))
        self.lora_b = torch.nn.Parameter(torch.randn(VOCAB, 2) * 0.1)

    def get_delta_weight(self, adapter):
        assert adapter == "default"
        return self.lora_b @ self.lora_a

    def forward(self, x):
        return self.base_layer(x) + x @ self.lora_a.T @ self.lora_b.T


class _TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(VOCAB, 8)
        self.embed.weight.requires_grad_(False)
        self.head = _LoraLinear(8)

    def forward(self, input_ids, logits_to_keep):
        return SimpleNamespace(logits=self.head(self.embed(input_ids))[:, logits_to_keep, :])


class _Recorder:
    def __init__(self):
        self.pushes = []

    def push(self, named):
        self.pushes.append([name for name, _ in named])

    def close(self):
        pass


class _Writer:
    def __init__(self):
        self.scalars = {}

    def add_scalar(self, tag, value, step):
        self.scalars[(tag, step)] = value

    def add_text(self, tag, text):
        pass

    def flush(self):
        pass

    def close(self):
        pass


def _trainer():
    torch.manual_seed(0)
    model = _TinyPolicy()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.5)
    config = PolicyUpdateConfig(loss_type="dapo", epsilon=0.2, epsilon_high=0.28, max_grad_norm=10.0)
    sync, writer = _Recorder(), _Writer()
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    trainer = LoraPolicyTrainer(model, optimizer, scheduler, config, max_steps=1, weight_sync=sync, writer=writer)
    return trainer, model, sync, writer


def _logprob(model, tokens, position):
    with torch.no_grad():
        logits = model(torch.tensor([tokens]), torch.tensor([position - 1])).logits[0, 0]
    return torch.log_softmax(logits, -1)[tokens[position]].item()


def test_a_step_raises_positive_advantage_tokens_and_pushes_merged_weights():
    trainer, model, sync, writer = _trainer()
    tokens = [1, 4, 7, 2]
    old = [0.0] + [_logprob(model, tokens, t) for t in range(1, 4)]
    before = _logprob(model, tokens, 2)

    stats = trainer.train_step(
        [_sample("a", tokens, [0, 1, 1, 0], 1.0, old=old)], step=1, temperature=1.0, rollout_metrics={"reward": 1.0}
    )

    assert stats.trained_sequences == 1 and stats.train_s > 0
    assert _logprob(model, tokens, 2) > before
    assert sync.pushes == [["head.weight"]]
    assert writer.scalars[("train/reward", 1)] == 1.0
    assert ("train/phase_time/sync_max_s", 1) in writer.scalars


def test_a_step_with_nothing_to_learn_leaves_the_policy_and_engine_alone():
    trainer, model, sync, _ = _trainer()
    snapshot = [p.detach().clone() for p in model.parameters()]

    stats = trainer.train_step(
        [_sample("a", [1, 4, 7], [0, 1, 1], 0.0), _sample("b", [1, 4, 7], [0, 0, 0], 1.0)],
        step=1,
        temperature=1.0,
        rollout_metrics={},
    )

    assert stats.trained_sequences == 0 and stats.sync_s == 0.0
    assert sync.pushes == []
    assert all(torch.equal(a, b) for a, b in zip(snapshot, model.parameters(), strict=True))


def test_merged_weights_add_the_lora_delta_under_the_hub_name():
    model = _TinyPolicy()
    with torch.no_grad():
        model.head.lora_a.fill_(0.1)
    ((name, merged),) = merged_lora_weights(model)

    assert name == "head.weight"
    assert torch.allclose(merged, model.head.base_layer.weight + model.head.lora_b @ model.head.lora_a)


def test_a_skipped_step_still_writes_an_event_file_the_reference_reader_parses(tmp_path):
    from torch.utils.tensorboard import SummaryWriter  # noqa: PLC0415 - needs the tensorboard extra

    from scripts.benchmarks.reference.rl_metrics import read_run_log, require_event_file  # noqa: PLC0415

    trainer, _, sync, _ = _trainer()
    trainer._writer = SummaryWriter(log_dir=str(tmp_path))
    trainer.log_training_args({"max_steps": 1, "num_generations": 2})

    stats = trainer.train_step(
        [_sample("a", [1, 4, 7], [0, 1, 1], 0.0)], step=1, temperature=1.0, rollout_metrics={"reward": 0.5}
    )
    trainer.close()

    log = read_run_log(require_event_file(tmp_path))
    assert stats.trained_sequences == 0 and sync.pushes == []
    assert log.training_args["num_generations"] == 2
    assert log.scalars[1]["reward"] == pytest.approx(0.5)
    assert log.scalars[1]["spec_gate/trained_sequences"] == 0.0


def test_save_adapter_writes_config_and_weights_that_reload(tmp_path):
    peft = pytest.importorskip("peft")  # training extra, absent from the CPU test env
    safetensors = pytest.importorskip("safetensors.torch")

    class Plain(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, VOCAB)

        def forward(self, x):
            return self.proj(x)

    torch.manual_seed(0)
    policy = peft.get_peft_model(Plain(), peft.LoraConfig(r=2, lora_alpha=4, target_modules=["proj"]))
    with torch.no_grad():
        policy.base_model.model.proj.lora_B["default"].weight.normal_()
    trainer, *_ = _trainer()
    trainer.model = policy

    saved = trainer.save_adapter(tmp_path / "adapter")

    assert (saved / "adapter_config.json").is_file()
    weights = safetensors.load_file(str(saved / "adapter_model.safetensors"))
    expected = {k: v for k, v in policy.state_dict().items() if "lora_" in k}
    assert len(weights) == 2 and all("lora_" in k for k in weights)
    assert all(torch.equal(weights[k.replace(".default", "")], v) for k, v in expected.items())
    reloaded = peft.PeftModel.from_pretrained(Plain(), str(saved))
    assert torch.equal(
        reloaded.base_model.model.proj.lora_B["default"].weight, policy.base_model.model.proj.lora_B["default"].weight
    )


def test_save_adapter_refuses_a_model_that_is_not_a_peft_model(tmp_path):
    trainer, *_ = _trainer()

    with pytest.raises(TypeError, match="peft_config"):
        trainer.save_adapter(tmp_path / "adapter")
    assert not (tmp_path / "adapter").exists()
