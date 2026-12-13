"""The 8× H200 full fine-tune pair: Base and Head differ only in the spec gate, both keep the reference recipe's
sequence lengths and batch, and the Modal runner launches the 4 + 2×2 GPU topology from them."""

import json
from pathlib import Path

import pytest
import yaml

from halo_spec_gate.spec_gate_config import load_spec_gate_config
from infra.modal_runner import (
    build_arm_run_spec,
    build_sglang_command,
    build_trainer_command,
    plan_sglang_servers,
    prepare_runtime_config,
    verify_shared_stack,
)

BASE, HEAD = "configs/opt_gemma_full_base.yaml", "configs/opt_gemma_full_head.yaml"
REFERENCE = "examples/grpo/environmental/gemma4/sglang/gemma4-26b-a4b-code-contests-full-ep1.yaml"
KEPT_FROM_REFERENCE = (
    "model_name_or_path",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "num_generations",
    "rollout_max_tokens",
    "rollout_max_episode_tokens",
    "max_prompt_length",
    "use_peft",
    "expert_parallel_size",
    "fsdp_reshard_after_forward",
    "rollout_temperature",
    "rollout_top_p",
    "rollout_backend",
    "rollout_server_configs",
    "episode_timeout",
    "request_timeout",
    "loss_type",
    "epsilon",
    "learning_rate",
)
REFERENCE_METRIC_FLAGS = {
    "report_to": ["tensorboard"],
    "logging_steps": 1,
    "log_phase_times": True,
    "eval_strategy": "no",
    "eval_on_start": False,
    "save_strategy": "no",
    "train_on_sampled_tokens": True,
    "vllm_importance_sampling_correction": True,
}
GATE_DIFFERENCES = {"output_dir", "spec_gate.enabled", "spec_gate.arm_name"}


def _load(path):
    return yaml.safe_load(Path(path).read_text())


def _flatten(node, prefix=""):
    if isinstance(node, dict):
        return {k: v for key, value in node.items() for k, v in _flatten(value, f"{prefix}{key}.").items()} | (
            {} if node else {prefix.rstrip("."): node}
        )
    return {prefix.rstrip("."): node}


def test_base_and_head_differ_only_in_the_gate_switch_and_their_names():
    base, head = _flatten(_load(BASE)), _flatten(_load(HEAD))

    differing = {key for key in base.keys() | head.keys() if base.get(key) != head.get(key)}

    assert differing == GATE_DIFFERENCES
    assert (_load(BASE)["spec_gate"]["enabled"], _load(HEAD)["spec_gate"]["enabled"]) == (False, True)
    assert _load(BASE)["output_dir"] != _load(HEAD)["output_dir"]


@pytest.mark.parametrize("path", [BASE, HEAD])
def test_both_arms_keep_the_reference_recipes_lengths_batch_and_parallelism(path):
    reference, config = _load(REFERENCE), _load(path)

    assert {key: config[key] for key in KEPT_FROM_REFERENCE} == {key: reference[key] for key in KEPT_FROM_REFERENCE}
    assert (config["per_device_train_batch_size"], config["gradient_accumulation_steps"]) == (1, 24)
    assert (config["rollout_max_tokens"], config["rollout_max_episode_tokens"]) == (30000, 131072)
    assert config["num_generations"] == 8 and config["use_peft"] is False


@pytest.mark.parametrize("path", [BASE, HEAD])
def test_both_arms_set_the_reference_measurement_flags_and_one_seed(path):
    config = _load(path)

    assert {key: config[key] for key in REFERENCE_METRIC_FLAGS} == REFERENCE_METRIC_FLAGS
    assert (config["seed"], config["data_seed"]) == (42, 42)


@pytest.mark.parametrize("path", [BASE, HEAD])
def test_both_arms_train_on_the_task_split_alone(path):
    config = _load(path)
    ids = {
        name: {json.loads(line)["id"] for line in Path(f"data/{name}_tasks.jsonl").read_text().splitlines()}
        for name in ("train", "eval", "honeypot")
    }

    assert config["dataset"] == ["data/train_tasks.jsonl"] and config["environment_type"] == "python_tasks"
    assert config["context_fields"] == ["id", "source", "tests", "hidden_tests"]
    assert len(ids["train"]) == 150 and not ids["train"] & (ids["eval"] | ids["honeypot"])
    assert sum(len(v) for v in ids.values()) == 208


@pytest.mark.parametrize("path", [BASE, HEAD])
def test_both_arms_share_the_modal_sandboxes_sized_to_the_rollouts_and_the_routing_switch(path):
    config, settings = load_spec_gate_config(path)

    assert settings.sandbox_backend == "modal" and settings.sandbox["app"]
    assert settings.sandbox["max_concurrency"] >= config["max_concurrent_rollouts"]
    assert settings.affine_routing is True
    assert settings.orchestrator.max_fork_depth == 0 and settings.orchestrator.early_abort is True


def test_the_runner_plans_four_trainer_ranks_and_two_two_gpu_servers_on_gpus_four_to_seven():
    spec = build_arm_run_spec(BASE, max_steps=20)

    assert (spec.launcher, spec.trainer_gpus, spec.sglang_gpus, spec.sglang_servers, spec.gpu_type) == (
        "halo_trainer",
        4,
        4,
        2,
        "H200",
    )
    assert [(p.port, p.gpus) for p in plan_sglang_servers(spec)] == [(30000, (4, 5)), (30001, (6, 7))]
    assert spec.server_urls == ["http://127.0.0.1:30000", "http://127.0.0.1:30001"]
    command = build_sglang_command(spec, host="127.0.0.1", port=30001)
    assert (
        command[0] == "/opt/sglang/bin/python"
        and command[command.index("--tp-size") + 1] == "2"
        and command[command.index("--port") + 1] == "30001"
    )
    assert build_trainer_command(spec, "runtime.yaml") == [
        "/opt/trainer/bin/torchrun",
        "--nproc_per_node=4",
        "-m",
        "halo_spec_gate.adapters.halo_hook",
        "runtime.yaml",
    ]


@pytest.mark.parametrize("path", [BASE, HEAD])
def test_the_runtime_config_points_at_both_servers_and_logs_tensorboard_under_the_artifact(path, tmp_path):
    spec = build_arm_run_spec(path, max_steps=7)

    runtime = prepare_runtime_config(
        spec, tmp_path / "runtime.yaml", output_dir=str(tmp_path / "tensorboard"), server_urls=spec.server_urls
    )
    config = _load(runtime)

    assert [s["url"] for s in config["rollout_server_configs"]] == spec.server_urls
    assert [s["group_port"] for s in config["rollout_server_configs"]] == [51216, 51217]
    assert (config["max_steps"], config["output_dir"], config["report_to"]) == (
        7,
        str(tmp_path / "tensorboard"),
        ["tensorboard"],
    )
    assert config["per_device_train_batch_size"] == _load(path)["per_device_train_batch_size"]


def test_the_pair_shares_one_stack_for_the_runner_and_a_broken_topology_is_refused(tmp_path):
    verify_shared_stack(build_arm_run_spec(BASE, max_steps=20))
    broken = _load(BASE)
    broken["spec_gate"]["sglang_servers"] = 3
    path = tmp_path / "opt_gemma_full_broken.yaml"
    path.write_text(yaml.safe_dump(broken))

    with pytest.raises(ValueError, match="sglang_servers"):
        build_arm_run_spec(path, max_steps=20)
    broken["spec_gate"]["sglang_servers"] = 2
    broken["report_to"] = ["none"]
    path.write_text(yaml.safe_dump(broken))
    with pytest.raises(ValueError, match="tensorboard"):
        build_arm_run_spec(path, max_steps=20)


def test_base_and_head_differ_only_in_the_spec_gate_switch_and_share_the_sandbox_and_rate_blocks():
    base, head = (yaml.safe_load(Path(path).read_text()) for path in (BASE, HEAD))
    base_gate, head_gate = base.pop("spec_gate"), head.pop("spec_gate")
    base.pop("output_dir"), head.pop("output_dir")

    assert base == head
    differing = {key for key in base_gate if base_gate[key] != head_gate.get(key)}
    assert "enabled" in differing and differing <= {
        "enabled",
        "forking_enabled",
        "arm_name",
        "mid_turn_gating",
        "turn_localized_mask",
    }
    for key in ("sandbox_backend", "sandbox", "wc_events_per_s", "gpu_hourly_usd"):
        assert base_gate[key] == head_gate[key]


@pytest.mark.parametrize("path", [BASE, HEAD])
def test_opt_gemma_leaves_headroom_for_halos_reward_scorer_and_prices_h200_at_the_real_rate(path):
    gate = yaml.safe_load(Path(path).read_text())["spec_gate"]

    assert gate["wc_events_per_s"] == 14 and gate["gpu_hourly_usd"] == 4.99


@pytest.mark.parametrize("arm", ["arm0_baseline", "arm1_naive_abort", "arm2_localized_dapo", "arm3_full_spec_fork"])
def test_the_ablation_arms_stay_on_baseten_with_the_live_event_rate(arm):
    gate = yaml.safe_load(Path(f"configs/{arm}.yaml").read_text())["spec_gate"]

    assert gate["sandbox_backend"] == "baseten" and gate["wc_events_per_s"] == 18 and gate["gpu_hourly_usd"] == 4.99


@pytest.mark.parametrize("path", [BASE, HEAD])
def test_both_arms_sample_without_thinking_in_eight_turns_and_keep_the_reference_budgets(path):
    config = yaml.safe_load(Path(path).read_text())
    reference = yaml.safe_load(Path(REFERENCE).read_text())

    assert config["rollout_thinking"] is False and config["max_turns"] == 8
    assert reference["max_turns"] == 16 and "rollout_thinking" not in reference
    assert config["enable_prefetch"] is True and config["use_peft"] is False
    for key in ("gradient_accumulation_steps", "num_generations", "rollout_max_tokens", "rollout_max_episode_tokens"):
        assert config[key] == reference[key]
    assert "gemma4" in config["spec_gate"]["sglang_server_flags"]
