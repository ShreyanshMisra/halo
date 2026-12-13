"""What a benchmark run leaves behind: the adapters it saves along the way and the rewinds it verified."""

import asyncio
import dataclasses
import importlib.util
import sys
from pathlib import Path

from halo_spec_gate.lora_trainer import PolicyStepStats
from halo_spec_gate.mocks.scenarios import DEFAULT_PROFILE, build_mock_stack


def _run_benchmark():
    spec = importlib.util.spec_from_file_location("run_benchmark_artifacts", Path("scripts/run_benchmark.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class FakeTrainer:
    def __init__(self, max_steps):
        self.max_steps = max_steps
        self.saved = []

    def log_training_args(self, args):
        pass

    def train_step(self, samples, *, step, temperature, rollout_metrics):
        return PolicyStepStats(
            train_s=0.01, sync_s=0.0, loss=0.0, grad_norm=1.0, logratio_mean=0.0, trained_sequences=1
        )

    def save_adapter(self, directory):
        directory.mkdir(parents=True)
        (directory / "adapter_config.json").write_text("{}")
        self.saved.append(directory.name)
        return directory

    def close(self):
        pass


def _run(monkeypatch, tmp_path, *flags, steps=4):
    bench = _run_benchmark()
    trainer = FakeTrainer(steps)

    def stack(args):
        mocks = build_mock_stack(dataclasses.replace(DEFAULT_PROFILE, seed=args.seed, time_scale=args.time_scale))
        return (*mocks, None, None, trainer)

    configure = bench.build_orchestrator_config

    def config_with_temperature(arm, args):
        config = configure(arm, args)
        return dataclasses.replace(config, sampling_params={**config.sampling_params, "temperature": 1.0})

    monkeypatch.setattr(bench, "build_stack", stack)
    monkeypatch.setattr(bench, "build_orchestrator_config", config_with_temperature)
    args = bench.parse_args(
        [
            "--mode", "mock", "--max-steps", str(steps), "--prompts-per-step", "4", "--eval-prompts", "2",
            "--time-scale", "0.01", "--out-dir", str(tmp_path), *flags,
        ]
    )  # fmt: skip
    summary = asyncio.run(bench.run_arm(bench.ARMS["arm3"], args, bench.prompt_order(args)))
    return summary, trainer


def test_adapter_save_every_keeps_an_intermediate_adapter_per_interval_and_the_final_one(monkeypatch, tmp_path):
    summary, trainer = _run(monkeypatch, tmp_path, "--adapter-save-every", "2")

    assert trainer.saved == ["adapter_step_2", "adapter"]
    assert summary["adapter_checkpoints"] == {2: str(tmp_path / "adapter_step_2")}
    assert summary["adapter_path"] == str(tmp_path / "adapter")
    assert (tmp_path / "adapter_step_2" / "adapter_config.json").is_file()
    assert not (tmp_path / "adapter_step_4").exists()  # the last step is the final adapter, saved once


def test_without_the_flag_only_the_final_adapter_is_saved(monkeypatch, tmp_path):
    summary, trainer = _run(monkeypatch, tmp_path)

    assert trainer.saved == ["adapter"] and summary["adapter_checkpoints"] == {}


def test_every_abort_rewinds_and_each_restore_is_counted_as_verified(monkeypatch, tmp_path):
    summary, _ = _run(monkeypatch, tmp_path, steps=3)

    totals = summary["totals"]
    assert totals["aborted_rollouts"] > 0, "the mock run must abort some rollouts for this check to bite"
    assert totals["rewind_attempted_count"] == totals["aborted_rollouts"]
    assert totals["rewind_verified_count"] == totals["rewind_attempted_count"]
