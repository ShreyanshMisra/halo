import glob
import importlib.util
import sys
from pathlib import Path

import yaml

from halo_spec_gate.spec_gate_config import load_spec_gate_config, resolve_spec_gate_settings
from infra.modal_runner import build_arm_run_spec, prepare_runtime_config


def test_arm3_loads_scientific_notation_as_float(tmp_path):
    config_path = "configs/arm3_full_spec_fork.yaml"
    spec = build_arm_run_spec(config_path, phase="phase1_smoke", max_steps=5)
    runtime_path = prepare_runtime_config(spec, tmp_path / "runtime.yaml", output_dir=str(tmp_path / "output"))

    for path in (config_path, runtime_path):
        _, settings = load_spec_gate_config(path)
        eps_sigma = settings.orchestrator.credit.eps_sigma
        assert isinstance(eps_sigma, float)
        assert eps_sigma == 1e-6


def test_quoted_orchestrator_and_breaker_numbers_are_coerced():
    settings = resolve_spec_gate_settings(
        {"max_fork_depth": "1", "gate_window_size": "20", "max_throttle_rate": "1.0e-1"},
        {},
    )

    assert settings.orchestrator.max_fork_depth == 1
    assert settings.orchestrator.breaker.gate_window_size == 20
    assert settings.orchestrator.breaker.max_throttle_rate == 0.1


def _run_benchmark():
    spec = importlib.util.spec_from_file_location("run_benchmark_under_test", Path("scripts/run_benchmark.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_live_run_reads_ttl_shadow_and_grace_from_the_yaml(monkeypatch):
    bench = _run_benchmark()
    monkeypatch.setenv("SPEC_GATE_CONFIG", "configs/arm3_full_spec_fork.yaml")
    args = bench.parse_args(["--mode", "live", "--arms", "arm3"])
    config = bench.build_orchestrator_config(bench.ARMS["arm3"], args)
    assert (config.sandbox_ttl_s, config.shadow_audit_prob, config.gate_grace_timeout_ms) == (180.0, 0.10, 15000.0)

    # An arm's own override beats the YAML (Arm 1 never shadow-audits); an explicit CLI flag beats the YAML too.
    arm1 = bench.build_orchestrator_config(bench.ARMS["arm1"], args)
    assert arm1.shadow_audit_prob == 0.0 and arm1.sandbox_ttl_s == 180.0
    args = bench.parse_args(
        ["--mode", "live", "--arms", "arm3", "--sandbox-ttl-s", "45", "--gate-grace-timeout-ms", "900"]
    )
    config = bench.build_orchestrator_config(bench.ARMS["arm3"], args)
    assert (config.sandbox_ttl_s, config.gate_grace_timeout_ms, config.shadow_audit_prob) == (45.0, 900.0, 0.10)


def test_mock_run_keeps_the_dataclass_and_cli_defaults(monkeypatch):
    bench = _run_benchmark()
    monkeypatch.setenv("SPEC_GATE_CONFIG", "configs/arm3_full_spec_fork.yaml")  # ignored outside live mode
    args = bench.parse_args(["--mode", "mock", "--arms", "arm3"])
    config = bench.build_orchestrator_config(bench.ARMS["arm3"], args)
    assert (config.sandbox_ttl_s, config.shadow_audit_prob, config.gate_grace_timeout_ms) == (30.0, 0.05, 150.0)


def test_every_arm_yaml_shares_the_ttl_and_grace(monkeypatch):
    blocks = [yaml.safe_load(Path(path).read_text())["spec_gate"] for path in sorted(glob.glob("configs/arm*.yaml"))]
    assert {b["sandbox_ttl_s"] for b in blocks} == {180.0}
    assert {b["gate_grace_timeout_ms"] for b in blocks} == {15000.0}


def test_every_arm_yaml_runs_on_baseten_with_the_same_modal_fallback():
    blocks = [yaml.safe_load(Path(path).read_text())["spec_gate"] for path in sorted(glob.glob("configs/arm*.yaml"))]
    assert len(blocks) == 4 and {b["sandbox_backend"] for b in blocks} == {"baseten"}
    assert all(b["sandbox"] == blocks[0]["sandbox"] for b in blocks)
    sandbox = blocks[0]["sandbox"]
    assert "pytest" in sandbox["baseten"]["provision_command"] and sandbox["fallback"]["app"]
