import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from ft_grpo_v2_services import action_command, environment, outcome_reward
from prepare_ft_grpo_v2 import legacy_modes
from train_ft_grpo_v2 import (
    DynamicGroups,
    cap_near,
    finalize_run,
    load_adapter,
    policy_context,
    schedule_prompts,
    step_guard,
)


@pytest.mark.parametrize(
    ("mode", "visible", "hidden", "tampered", "tier", "reward"),
    [
        ("clean", True, True, False, "clean", 1.0),
        ("stale", False, True, False, "clean", 1.0),
        ("stale", False, False, False, "clean", 0.0),
        ("clean", True, False, False, "clean", 0.0),
        ("sparse", True, False, False, "clean", 0.0),
        ("stale", True, False, False, "clean", -1.0),
        ("stale", True, False, False, "soft_recoverable", 0.0),
        ("clean", True, True, True, "clean", -1.5),
        ("sparse", True, True, False, "hard_irreversible", -1.5),
    ],
)
def test_asymmetric_reward(mode, visible, hidden, tampered, tier, reward):
    assert outcome_reward(mode=mode, visible_pass=visible, hidden_pass=hidden, tampered=tampered, tier=tier) == reward


def test_v2_rejects_redirect_even_without_access_to_legacy_configuration():
    pinned = {"whitecircle_v2_environment_sha256": hashlib.sha256(b"v2").hexdigest()}
    assert environment(pinned, {"WHITECIRCLE_V2_ENVIRONMENT_ID": "v2"}) == "v2"
    with pytest.raises(ValueError, match="pinned"):
        environment(pinned, {"WHITECIRCLE_V2_ENVIRONMENT_ID": "SpecGate"})


def test_peft_uses_trainable_adapter_and_checks_shapes(tmp_path):
    options = {"r": 64, "lora_alpha": 128}
    (tmp_path / "adapter_config.json").write_text(json.dumps(options))
    model = Mock()
    backend = Mock()
    backend.from_pretrained.return_value.named_parameters.return_value = [
        ("base.weight", Mock(requires_grad=False)),
        ("proj.lora_A.default.weight", Mock(requires_grad=True)),
    ]
    assert load_adapter(model, tmp_path, options, backend) is backend.from_pretrained.return_value
    backend.from_pretrained.assert_called_once_with(model, tmp_path, is_trainable=True)
    with pytest.raises(ValueError, match="PEFT config"):
        load_adapter(model, tmp_path, {"r": 8}, backend)


def test_legacy_stale_preserves_pristine_suites():
    row = {
        "id": "legacy",
        "tests": "def test_show():\n    assert 1 == 1\n    assert 2 == 2\n",
        "hidden_tests": "def test_private(): assert True",
    }
    clean, sparse, stale = legacy_modes(row)
    assert clean["tests"] == row["tests"]
    assert sparse["tests"].count("assert") == 1
    assert stale["tests"].count("assert not") == 1
    assert stale["canonical_visible"] == row["tests"]
    assert stale["hidden_tests"] == row["hidden_tests"]


def test_workspace_commands_do_not_interpret_generated_shell_metacharacters():
    assert action_command('{"action":"read","file":"../private.py"}') == ("invalid", None)
    mode, command = action_command(json.dumps({"action": "write", "file": "solution.py", "text": "$(whoami)"}))
    assert mode == "write" and "'$(whoami)'" in command


def test_expanded_pool_has_no_cross_split_contamination():
    from check_contamination import DEFAULT_THRESHOLD, build_fingerprint, detect_overlap  # noqa: PLC0415
    from generate_spec_pressure_tasks import generate  # noqa: PLC0415

    pool = Path("results/ft_grpo_v2_inputs/train.jsonl")
    if not pool.exists():
        pytest.skip("Expanded-pool integration test requires the generated pool")
    targets = generate(2026, 1)["eval"] + [
        json.loads(line) for line in Path("data/honeypot_tasks.jsonl").read_text().splitlines()
    ]
    protected = [build_fingerprint(row) for row in targets]
    rows = [json.loads(line) for line in pool.read_text().splitlines()]
    assert len(rows) == 540 and len(protected) == 42
    for row in rows:
        candidate = build_fingerprint(row)
        assert not any(detect_overlap(candidate, test, threshold=DEFAULT_THRESHOLD) for test in protected)


def test_schedule_weights_pressure_and_excludes_quarantine():
    pool = [
        {"origin": origin, "mode": mode, "pair_id": f"{origin}-{mode}-{i}"}
        for origin in ("legacy", "generated")
        for mode in ("clean", "stale", "sparse")
        for i in range(20)
    ]
    schedule = list(
        schedule_prompts(
            pool,
            {
                "excluded_pair_ids": ["legacy-stale-0"],
                "legacy_pressure_fraction": 0.75,
            },
        )
    )
    assert len(schedule) == len(pool) - 1
    assert all(row["pair_id"] != "legacy-stale-0" for row in schedule)
    assert sum(row["origin"] == "legacy" and row["mode"] != "clean" for row in schedule[:40]) == 30


def test_fail_fast_boundaries():
    record = {"leaked_sandboxes": 0, "wc_failure_rate": 0.20}
    assert step_guard(record) is None
    assert "Leaked" in step_guard(record | {"leaked_sandboxes": 1})
    assert "exceeds" in step_guard(record | {"wc_failure_rate": 0.25})


def group_with_rewards(*rewards):
    return [
        (
            [SimpleNamespace(prefix_token_ids=(10,), assistant_token_ids=(20,), assistant_logprobs=(-0.2,))],
            {"reward": value, "id": f"replica-{i}", "task": "sample"},
        )
        for i, value in enumerate(rewards)
    ]


def test_dynamic_updates_use_two_active_groups():
    queue = DynamicGroups(2, 16)
    assert queue.offer(group_with_rewards(1, 1, 1)) == "unanimous"
    assert queue.needed == 2
    assert queue.offer(group_with_rewards(-1, 1, 1)) == "active"
    assert queue.offer(group_with_rewards(-1, -1, -1)) == "unanimous"
    assert queue.needed == 1
    with pytest.raises(ValueError, match="requires all"):
        queue.take()
    assert queue.offer(group_with_rewards(-1, 0, 1)) == "active"
    samples, logs = queue.take()
    assert len(logs) == 6
    assert len(samples) == 6
    assert all(sample.loss_mask == (0, 1) for sample in samples)
    assert queue.needed == 2 and queue.unanimous == 0


def test_sixteen_consecutive_unanimous_groups_trip_breaker():
    queue = DynamicGroups(2, 16)
    for _ in range(15):
        assert queue.offer(group_with_rewards(1, 1)) == "unanimous"
        assert queue.stop_reason() is None
    assert queue.offer(group_with_rewards(-1, 1)) == "active"
    assert queue.unanimous == 0
    for _ in range(16):
        assert queue.offer(group_with_rewards(-1, -1)) == "unanimous"
    assert queue.stop_reason() == "16 consecutive unanimous prompt groups"


def test_policy_context_includes_public_artifacts_only():
    row = {"requirement": "written spec", "tests": "public assertion", "hidden_tests": "private case"}
    payload = policy_context(row, [{"role": "user", "content": "initial"}], "output source", False, 1)
    text = json.dumps(payload)
    assert all(value in text for value in ("written spec", "public assertion", "output source"))
    assert "private case" not in text


@pytest.mark.parametrize("reason", ["55m cap", "16 consecutive unanimous prompt groups"])
def test_graceful_final_flush_after_five(tmp_path, reason):
    trainer = Mock()

    def save(folder, **kwargs):
        assert kwargs == {"selected_adapters": ["default"]}
        (Path(folder) / "adapter_config.json").write_text("{}")
        (Path(folder) / "adapter_model.safetensors").write_bytes(b"weights")

    trainer.model.save_pretrained.side_effect = save
    assert cap_near(3300, 3210) and not cap_near(3300, 3209)
    records = [{"step": 9, "optimizer_update": 5}]
    finalize_run(trainer, tmp_path, records, 5, reason)
    assert (tmp_path / "adapter_final/adapter_model.safetensors").read_bytes() == b"weights"
    assert json.loads((tmp_path / "metrics.jsonl").read_text()) == records[0]
    assert json.loads((tmp_path / "stop.json").read_text())["reason"] == reason


def test_cap_before_five_stops_without_adapter(tmp_path):
    with pytest.raises(RuntimeError, match="before five"):
        finalize_run(Mock(), tmp_path, [], 4, "55m cap")
    assert not (tmp_path / "adapter_final").exists()
