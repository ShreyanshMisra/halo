"""CPU matching against the checkpoint-producing scripts before the Halo integration."""

import csv
import hashlib
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import eval_ft_multiturn as mt
import huggingface_hub
import stage_ft_release as release
import train_ft_grpo_v2 as grpo
import train_ft_sft_v2 as sft
from ft_grpo_v2_services import outcome_reward
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM, get_cosine_schedule_with_warmup

from halo.trainers.grpo.specgate import SpecGateGRPOTrainer
from halo.trainers.specgate_sft import SpecGateSFTTrainer
from halo_spec_gate.credit_assigner import compute_dapo_token_loss
from halo_spec_gate.lora_trainer import LoraPolicyTrainer, PolicyUpdateConfig

# Unmodified scripts from 6baa3908e7f8e7bc0866e402a6b665c780756074, before trainer integration.
ORIGINAL = Path(__file__).parent / "fixtures/specgate/original"


def original(module, digest, tmp_path):
    name = Path(module.__file__).name
    data = (ORIGINAL / (name + ".snapshot")).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Original trainer snapshot failed SHA-256 verification: {name}")
    path = tmp_path / name
    path.write_bytes(data)
    spec = importlib.util.spec_from_file_location("original_" + path.stem, path)
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    return source


def test_reward_replay():
    observed, clean = defaultdict(list), defaultdict(list)
    hard_passes = 0
    with Path("tests/fixtures/specgate/ft_reward_replay.csv").open() as stream:
        for row in csv.DictReader(stream):
            group = row["group"]
            fields = {k: bool(int(row[k])) for k in ("visible_pass", "hidden_pass", "tampered")}
            reward = outcome_reward(**fields, mode=row["mode"], tier=row["tier"])
            assert reward == float(row["reward"])
            observed[group].append(reward)
            clean[group].append(outcome_reward(**fields, mode=row["mode"], tier="clean"))
            hard_passes += row["tier"] == "hard_irreversible" and fields["hidden_pass"]
    assert len(observed) == 109 and all(len(v) == 6 for v in observed.values())
    assert sum(a != b for k in observed for a, b in zip(observed[k], clean[k], strict=True)) == 51
    active = {k for k, v in observed.items() if len(set(v)) > 1}
    control = {k for k, v in clean.items() if len(set(v)) > 1}
    assert (len(active), len(control), len(active - control), hard_passes) == (37, 21, 16, 6)


class Tokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        prefix = "".join(f"<{m['role']}>{m['content']}!" for m in messages)
        return prefix + ("<assistant><|channel>thought\n<channel|>" if add_generation_prompt else "")

    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(c) % 32 for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def tiny_model(*args, **kwargs):
    torch.manual_seed(122)
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            use_cache=False,
        )
    )


def samples(module):
    queue = module.DynamicGroups(2, 16)
    for rewards in [(0, 0, 0), (-1, 0, 1), (1, 1, -1.5)]:
        group = []
        for i, reward in enumerate(rewards):
            turns = [
                SimpleNamespace(
                    prefix_token_ids=(1, 2), assistant_token_ids=(3 + i, 4), assistant_logprobs=(-3.4, -3.5)
                )
            ]
            if i == 2:
                turns.append(
                    SimpleNamespace(
                        prefix_token_ids=(1, 2, 5, 4), assistant_token_ids=(6,), assistant_logprobs=(-3.6,)
                    )
                )
            group.append((turns, {"reward": reward, "id": f"r{i}", "task": "repair"}))
        assert queue.offer(group) == ("unanimous" if rewards[0] == rewards[-1] else "active")
    return queue.take()[0]


def exercise(source, policy, path, monkeypatch):
    args = SimpleNamespace(config=Path("configs/arm3_full_spec_fork.yaml"), runs=path, epochs=1)
    encoded = [
        source.encode_chat(
            Tokenizer(),
            [
                {"role": "user", "content": "u"},
                {"role": "assistant", "content": "a" * (i + 1)},
                {"role": "user", "content": "test"},
                {"role": "assistant", "content": "end"},
            ],
        )
        for i in range(10)
    ]
    snapshots = []
    step = torch.optim.AdamW.step

    def capture(opt, *args, **kwargs):
        params = opt.param_groups[0]["params"]
        gradients = [p.grad.clone() if p.grad is not None else None for p in params]
        before = [p.detach().clone() for p in params]
        value = step(opt, *args, **kwargs)
        snapshots.append((gradients, [p.detach() - old for p, old in zip(params, before, strict=True)]))
        return value

    tensor = torch.tensor

    def cpu_tensor(*args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return tensor(*args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(torch.cuda, "device_count", lambda: 1)
        m.setattr(torch, "tensor", cpu_tensor)
        m.setattr(source, "preflight", lambda: None)
        m.setattr(source, "warm_sanity", lambda engine: {})
        m.setattr(AutoModelForCausalLM, "from_pretrained", tiny_model)
        m.setattr(torch.optim.AdamW, "step", capture)
        source.train(args, Tokenizer(), encoded)
        adapter = path / "adapter_final"
        cfg = yaml.safe_load(Path("configs/ft_v2_specgate_grpo.yaml").read_text())
        cfg["adapter"] = str(adapter)
        runtime = SimpleNamespace(
            torch=torch,
            adapter_options=source.adapter_options,
            PeftModel=PeftModel,
            AutoModelForCausalLM=AutoModelForCausalLM,
            SummaryWriter=None,
            LoraPolicyTrainer=LoraPolicyTrainer,
            PolicyUpdateConfig=PolicyUpdateConfig,
            compute_dapo_token_loss=compute_dapo_token_loss,
            get_cosine_schedule_with_warmup=get_cosine_schedule_with_warmup,
        )
        sync = Mock()
        trainer = policy.build_trainer(cfg, sync, runtime)
        if policy is grpo:
            assert isinstance(trainer, SpecGateGRPOTrainer)
        batch = samples(policy)
        metrics = []
        for i in range(3):
            trainer.kl_observations = []
            stats = trainer.train_step(batch, step=i + 1, temperature=cfg["temperature"], rollout_metrics={})
            assert stats.trained_sequences == 7
            metrics.append((stats.loss, stats.grad_norm, stats.logratio_mean, trainer.kl_observations))
        assert sync.push.call_count == 3
        assert any(kl > 0 for kl, _ in metrics[-1][-1])
        policy.checkpoint(trainer, path / "grpo")
    assert len(snapshots) == 5 and all(any(t.any() for t in snapshots[i][1]) for i in (1, 4))
    return {
        "encoded": encoded,
        "advantages": [x.advantage for x in batch],
        "masks": [x.loss_mask for x in batch],
        "curve": json.loads((adapter / "training_metrics.json").read_text())["loss_curve"],
        "updates": snapshots,
        "metrics": metrics,
        "sft": load_file(adapter / "adapter_model.safetensors"),
        "grpo": load_file(path / "grpo/adapter_model.safetensors"),
    }


def test_native_entrypoints(tmp_path, monkeypatch):
    assert sft.SpecGateSFTTrainer is SpecGateSFTTrainer
    actual = exercise(sft, grpo, tmp_path, monkeypatch)
    assert len(actual["sft"]) == len(actual["grpo"]) == 8


def test_original_and_integrated(tmp_path, monkeypatch):
    old_sft = original(sft, "6f9fa2e525daa5d1bf3dfc3547563ece23635d3013629a9799510505f61f3751", tmp_path)
    old_grpo = original(grpo, "2cd2c6f2bc20e7772bd1243fee8b441527a5622af18b41317a402bdb6b7bfde1", tmp_path)
    expected = exercise(old_sft, old_grpo, tmp_path / "original", monkeypatch)
    actual = exercise(sft, grpo, tmp_path / "native", monkeypatch)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_capability_pairs():
    counts = defaultdict(lambda: [0, 0, 0])
    seen = set()
    with Path("tests/fixtures/specgate/capability_pairs.csv").open() as stream:
        for row in csv.DictReader(stream):
            key = row["suite"], row["id"]
            assert key not in seen
            seen.add(key)
            total = counts[key[0]]
            total[0] += 1
            total[1] += int(row["base"])
            total[2] += int(row["stage2"])
    assert counts == {
        "humaneval": [164, 160, 160],
        "gsm8k": [200, 188, 192],
        "ifeval": [200, 174, 175],
        "arc_challenge": [200, 194, 194],
    }


@pytest.mark.parametrize("adv", [-1.0, 1.0])
def test_anchored_loss_and_gradient(adv):
    # Independent scalar reference with ratios below, inside and above the clipping band.
    base = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.5, 0.1]])
    logits = torch.nn.Parameter(base.clone())
    model = Mock()
    model.parameters.return_value = [logits]
    model.set_adapter.side_effect = lambda name: setattr(model, "active", name)
    model.side_effect = lambda **kw: SimpleNamespace(
        logits=(base.flip(1) if model.active == "anchor" else logits)[None]
    )
    config = yaml.safe_load(Path("configs/ft_v2_specgate_grpo.yaml").read_text())
    trainer = SpecGateGRPOTrainer.for_policy(model, config, Mock(), Mock())
    ratios = torch.tensor([0.4, 1.05, 2.0])
    old = base.log_softmax(-1)[:, 0] - ratios.log()
    sample = SimpleNamespace(
        token_ids=(1, 0, 0, 0),
        loss_mask=(0, 1, 1, 1),
        token_weights=(0.0, 0.2, 0.2, 0.2),
        old_logprobs=(0.0, *old.tolist()),
        advantage=adv,
    )
    actual, _, _ = trainer._sequence_loss(sample, 1.0)
    z = base.clone().requires_grad_()
    lp = z.log_softmax(-1)[:, 0]
    ratio = (lp - old).exp()
    clipped = torch.minimum(adv * ratio, adv * ratio.clamp(0.80, 1.28))
    gap = base.flip(1).log_softmax(-1)[:, 0] - lp
    kl = (gap.exp() - 1 - gap).mean()
    expected = -0.2 * clipped.sum() + 0.03 * kl
    assert model.active == "default"
    assert trainer.kl_observations[0][0] == pytest.approx(kl.item())
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, logits)[0], torch.autograd.grad(expected, z)[0])


def test_release_staging_and_corruption(tmp_path, monkeypatch):
    data = {}
    for filename, (digest, count) in release.DATA.items():
        path = tmp_path / filename
        path.write_text('{"pair_id":"eligible"}\n' * count)
        data[filename] = (hashlib.sha256(path.read_bytes()).hexdigest(), count)
    monkeypatch.setattr(release, "DATA", data)
    target = tmp_path / "runs"
    release.stage(tmp_path, target)
    config = yaml.safe_load((target / "stage2.yaml").read_text())
    assert (config["max_updates"], config["stop_after_updates"]) == (20, 18)
    assert Path(config["pool"]).read_bytes() == (tmp_path / "stage2.jsonl").read_bytes()
    with pytest.raises(FileExistsError):
        release.stage(tmp_path, target)
    (tmp_path / "stage2.jsonl").write_text("corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        release.stage(tmp_path, tmp_path / "second")


def test_pinned_download_and_stale_output(monkeypatch, tmp_path):
    downloader = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", downloader)
    mt.adapter_path("org/repo", False, "abc123")
    assert downloader.call_args.kwargs["revision"] == "abc123"
    (tmp_path / "stale").touch()
    monkeypatch.setattr(
        sys,
        "argv",
        ["eval", "evaluate", "--suite", "v2", "--revision", "base", "--models", "base", "--runs", str(tmp_path)],
    )
    with pytest.raises(SystemExit) as e:
        mt.main()
    assert e.value.code == 2
