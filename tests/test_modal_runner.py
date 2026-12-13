import os
import subprocess
import sys
import time

import pytest

from infra.modal_runner import (
    _ENGINE_NEW_PACKAGES,
    ENGINE_INSTALL_COMMANDS,
    NCCL_PARITY_COMMAND,
    RAY_HEAD_ADDRESS,
    SGLANG_PYTHON,
    TRAINER_ENV,
    WEIGHT_SYNC_FAILED_RETURNCODE,
    FunctionTimeoutError,
    ServerLogWatch,
    _container_env,
    available_cpus,
    build_arm_run_spec,
    build_launch_command,
    build_ray_head_command,
    build_ray_status_command,
    build_ray_stop_command,
    dump_yaml_mapping,
    load_yaml_mapping,
    mirror_adapter,
    prepare_runtime_config,
    run_trainer,
    start_ray_head,
    verify_shared_stack,
    wait_for_run,
    wait_for_sglang,
)
from scripts.run_benchmark import parse_args


def test_phase1_launch_command_matches_benchmark_cli():
    spec = build_arm_run_spec("configs/arm3_full_spec_fork.yaml", phase="phase1_smoke", max_steps=5)
    command = build_launch_command(spec)

    assert command[:3] == ["python3", "-m", "scripts.run_benchmark"]
    help_result = subprocess.run([sys.executable, *command[1:3], "--help"], capture_output=True, text=True)
    assert help_result.returncode == 0, help_result.stderr

    args = parse_args(command[3:])
    assert args.arm_keys == ["arm3"]
    assert args.mode == "live"
    assert args.max_steps == 5
    assert args.live_stack == "halo_spec_gate.adapters.live_stack:build_live_stack"
    assert (args.prompts_per_step, args.group_size, args.eval_prompts) == (2, 2, 2)


def test_adapter_save_every_reaches_the_benchmark_only_when_positive():
    spec = build_arm_run_spec("configs/arm3_full_spec_fork.yaml", phase="phase1_smoke", max_steps=2)

    assert "--adapter-save-every" not in build_launch_command(spec)
    assert parse_args(build_launch_command(spec)[3:]).adapter_save_every == 0
    assert parse_args(build_launch_command(spec, adapter_save_every=1)[3:]).adapter_save_every == 1


def test_full_arm_gets_distinct_evaluation_tasks():
    spec = build_arm_run_spec("configs/arm3_full_spec_fork.yaml", phase="arm3_full_spec_fork", max_steps=1)
    args = parse_args(build_launch_command(spec)[3:])

    assert args.eval_prompts == 8


def test_runtime_config_uses_remote_sglang_endpoint(tmp_path):
    spec = build_arm_run_spec("configs/arm3_full_spec_fork.yaml", phase="phase1_smoke", max_steps=1)
    endpoint = "http://[fd00::1]:30000"
    path = prepare_runtime_config(spec, tmp_path / "runtime.yaml", output_dir=str(tmp_path), sglang_url=endpoint)

    assert load_yaml_mapping(path)["rollout_server_configs"][0]["url"] == endpoint
    assert spec.raw_config["rollout_server_configs"][0]["url"] == "http://localhost:30000"


def test_sglang_health_check_reports_an_exited_server():
    with subprocess.Popen([sys.executable, "-c", "raise SystemExit(3)"]) as server:
        server.wait(timeout=5)
        with pytest.raises(RuntimeError, match="SGLang exited with status 3"):
            wait_for_sglang("http://localhost:30000", time.monotonic() + 5, server)


def test_every_arm_launches_the_same_benchmark_with_its_gpu_topology():
    for config in ("arm0_baseline", "arm1_naive_abort", "arm2_localized_dapo", "arm3_full_spec_fork"):
        spec = build_arm_run_spec(f"configs/{config}.yaml", max_steps=1)
        args = parse_args(build_launch_command(spec)[3:])
        assert (args.mode, args.arm_keys) == ("live", [config.split("_")[0]])
        assert args.gpus == spec.sglang_gpus + spec.trainer_gpus


def test_runtime_config_keeps_the_spec_gate_block_for_the_live_stack(tmp_path):
    spec = build_arm_run_spec("configs/arm0_baseline.yaml", max_steps=1)
    path = prepare_runtime_config(spec, tmp_path / "runtime.yaml", output_dir=str(tmp_path))

    assert load_yaml_mapping(path)["spec_gate"]["arm_name"] == "arm0_baseline"


def test_shared_stack_check_names_a_diverging_sandbox_backend(tmp_path):
    base = load_yaml_mapping("configs/arm3_full_spec_fork.yaml")
    dump_yaml_mapping(base, tmp_path / "arm3_full_spec_fork.yaml")
    dump_yaml_mapping(
        {**base, "spec_gate": {**base["spec_gate"], "arm_name": "arm2_localized_dapo"}}, tmp_path / "arm2.yaml"
    )
    spec = build_arm_run_spec(tmp_path / "arm3_full_spec_fork.yaml", max_steps=1)
    verify_shared_stack(spec)

    other = {**base, "spec_gate": {**base["spec_gate"], "sandbox_backend": "modal"}}
    dump_yaml_mapping(other, tmp_path / "arm0.yaml")
    with pytest.raises(ValueError, match="spec_gate.sandbox_backend: 'baseten' here, 'modal' in arm0.yaml"):
        verify_shared_stack(spec)


def test_mirror_adapter_copies_the_saved_adapter_and_its_checkpoints_to_the_volume(tmp_path, monkeypatch):
    monkeypatch.setattr("infra.modal_runner.VOLUME_MOUNT_PATH", str(tmp_path / "vol"))
    artifact = tmp_path / "artifact"
    for name in ("adapter", "adapter_step_10"):
        (artifact / name).mkdir(parents=True)
        (artifact / name / "adapter_config.json").write_text(name)

    assert mirror_adapter(tmp_path / "empty", "arm3", "run1") is None
    mirrored = mirror_adapter(artifact, "arm3", "run1")

    assert mirrored == tmp_path / "vol" / "adapters" / "arm3" / "run1"
    assert (mirrored / "adapter_config.json").read_text() == "adapter"
    assert (mirrored / "adapter_step_10" / "adapter_config.json").read_text() == "adapter_step_10"


@pytest.mark.parametrize("path", ["configs/opt_gemma_full_base.yaml", "configs/opt_gemma_full_head.yaml"])
def test_the_runtime_config_keeps_no_a_string_for_a_yaml_1_1_reader(path, tmp_path):
    import yaml  # noqa: PLC0415 - the reader the trainer's hook uses, which takes unquoted `no` for False

    spec = build_arm_run_spec(path, max_steps=2)

    runtime = prepare_runtime_config(
        spec, tmp_path / "runtime.yaml", output_dir=str(tmp_path / "tensorboard"), server_urls=spec.server_urls
    )
    config = yaml.safe_load(runtime.read_text())

    assert config["eval_strategy"] == "no" and isinstance(config["eval_strategy"], str)
    assert config["save_strategy"] == "no" and isinstance(config["save_strategy"], str)
    assert config["eval_on_start"] is False


def test_only_strings_a_yaml_1_1_reader_takes_for_booleans_are_quoted(tmp_path):
    import yaml  # noqa: PLC0415 - see above

    data = {"a": "no", "b": ["Yes", "ON", "off"], "c": {"d": "nope", "e": False, "f": 1}}

    dump_yaml_mapping(data, tmp_path / "out.yaml")

    assert yaml.safe_load((tmp_path / "out.yaml").read_text()) == data


def test_the_shared_ray_head_command_and_environment_match_the_trainers_address():
    command = build_ray_head_command(16)

    assert command[:3] == ["/opt/trainer/bin/ray", "start", "--head"]
    assert {"--port=6379", "--disable-usage-stats", "--include-dashboard=false", "--num-cpus=16"} <= set(command)
    assert "--object-store-memory=4294967296" in command and "--temp-dir=/tmp/ray" in command
    assert build_ray_status_command() == ["/opt/trainer/bin/ray", "status", f"--address={RAY_HEAD_ADDRESS}"]
    assert build_ray_stop_command() == ["/opt/trainer/bin/ray", "stop", "--force"]
    env = _container_env("H200")
    assert (env["RAY_raylet_start_wait_time_s"], env["RAY_USAGE_STATS_ENABLED"]) == ("120", "0")


@pytest.mark.parametrize("path", ["configs/opt_gemma_full_base.yaml", "configs/opt_gemma_full_head.yaml"])
def test_every_rank_joins_the_one_ray_head_from_the_config_and_the_runtime_config(path, tmp_path):
    spec = build_arm_run_spec(path, max_steps=2)
    stripped = dict(spec.raw_config)
    stripped.pop("ray_address")
    unset = type(spec)(**{**spec.__dict__, "raw_config": stripped})

    runtime = load_yaml_mapping(
        prepare_runtime_config(spec, tmp_path / "a.yaml", output_dir=str(tmp_path), server_urls=spec.server_urls)
    )
    forced = load_yaml_mapping(
        prepare_runtime_config(unset, tmp_path / "b.yaml", output_dir=str(tmp_path), server_urls=spec.server_urls)
    )

    assert spec.raw_config["ray_address"] == RAY_HEAD_ADDRESS == "127.0.0.1:6379"
    assert runtime["ray_address"] == forced["ray_address"] == RAY_HEAD_ADDRESS


def test_the_ray_head_starts_with_the_trainer_environment_and_the_wait_ends_when_status_answers(monkeypatch, tmp_path):
    calls, statuses = [], iter([1, 1, 0])

    def run(command, **kwargs):
        calls.append((command, kwargs.get("env")))
        code = next(statuses) if command[1] == "status" else 0
        return type("Done", (), {"returncode": code})()

    monkeypatch.setattr("infra.modal_runner.subprocess.run", run)
    monkeypatch.setattr("infra.modal_runner.time.sleep", lambda seconds: None)

    start_ray_head({"RAY_USAGE_STATS_ENABLED": "0"}, tmp_path / "ray_head.log")

    assert [command[1] for command, _ in calls] == ["start", "status", "status", "status"]
    assert all(env == {"RAY_USAGE_STATS_ENABLED": "0"} for _, env in calls)


def test_a_ray_head_that_never_answers_fails_the_run_before_any_gpu_work(monkeypatch, tmp_path):
    monkeypatch.setattr("infra.modal_runner.RAY_HEAD_WAIT_S", -1.0)
    monkeypatch.setattr(
        "infra.modal_runner.subprocess.run", lambda command, **kw: type("Done", (), {"returncode": 1})()
    )

    with pytest.raises(TimeoutError, match="127.0.0.1:6379"):
        start_ray_head({}, tmp_path / "ray_head.log")


def test_the_engine_install_resolves_against_its_own_pins_and_installs_without_a_resolve():
    pins, dry_run, _, install = ENGINE_INSTALL_COMMANDS

    assert "nvidia" not in pins and "torch" in pins and "transformers" in pins
    assert "--dry-run" in dry_run and "-c /tmp/engine-pins.txt" in dry_run and "'peft==0.22.0'" in dry_run
    assert "--no-deps" in install


def test_only_packages_new_to_the_engine_are_installed_never_its_nccl_or_torch():
    import contextlib  # noqa: PLC0415 - local to the capture
    import io  # noqa: PLC0415
    import json  # noqa: PLC0415

    names = ["peft", "nvidia-nccl-cu13", "torch", "triton", "tensorboard"]
    report = {"install": [{"metadata": {"name": name, "version": "1.0"}} for name in names]}
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(_ENGINE_NEW_PACKAGES, {"open": lambda path: io.StringIO(json.dumps(report))})

    assert printed.getvalue().split() == ["peft==1.0", "tensorboard==1.0"]


@pytest.mark.parametrize(("engine", "trainer", "ok"), [("2.31.2", "2.31.2", True), ("2.30.7", "2.31.2", False)])
def test_the_nccl_parity_check_fails_the_build_when_the_wheels_differ(tmp_path, engine, trainer, ok):
    command = NCCL_PARITY_COMMAND
    for name, path, version in (("engine", SGLANG_PYTHON, engine), ("trainer", f"{TRAINER_ENV}/bin/python", trainer)):
        fake = tmp_path / name
        fake.write_text(f"#!/bin/sh\necho {version} runtime-unchecked-on-cpu\n")
        fake.chmod(0o755)
        command = command.replace(path, str(fake))

    done = subprocess.run(["bash", "-c", command], capture_output=True, text=True)

    assert (done.returncode == 0) is ok
    assert f"sglang [{engine} runtime-unchecked-on-cpu]" in done.stdout


def test_the_watch_copies_server_output_and_keeps_the_first_weight_sync_failure():
    import io  # noqa: PLC0415 - local to the capture

    sink = io.StringIO()
    watch = ServerLogWatch(sink=sink)
    lines = "Decode batch\n[TP1] Failed to receive weights: NCCL error\nncclInternalError: Internal check failed.\n"

    watch.follow(io.StringIO(lines)).join()

    assert sink.getvalue() == lines
    assert watch.failure == "[TP1] Failed to receive weights: NCCL error"


def test_a_failed_weight_sync_stops_the_trainer_instead_of_waiting_out_the_watchdog(tmp_path):
    watch = ServerLogWatch(sink=open(os.devnull, "w"))  # noqa: SIM115 - closed with the process
    watch.failure = "Failed to receive weights"
    start = time.monotonic()

    code, reason = run_trainer(
        ["sleep", "30"], env=os.environ, log_path=tmp_path / "launch.log", deadline=start + 60, watch=watch, poll_s=0.1
    )

    assert (code, time.monotonic() - start < 5) == (WEIGHT_SYNC_FAILED_RETURNCODE, True)
    assert "Failed to receive weights" in reason


def test_the_trainer_runs_to_its_own_exit_or_is_stopped_at_the_deadline(tmp_path):
    watch = ServerLogWatch()

    finished = run_trainer(
        ["true"], env=os.environ, log_path=tmp_path / "a.log", deadline=time.monotonic() + 30, watch=watch, poll_s=0.1
    )
    stopped = run_trainer(
        ["sleep", "30"],
        env=os.environ,
        log_path=tmp_path / "b.log",
        deadline=time.monotonic(),
        watch=watch,
        poll_s=0.1,
    )

    assert finished == (0, None)
    assert stopped[0] == 124


def test_ray_gets_the_cpus_this_process_may_use():
    assert available_cpus() >= 1
    assert "--num-cpus=7" in build_ray_head_command(7)


def test_the_local_wait_has_no_deadline_and_a_container_timeout_returns_no_result():
    seen = []

    class Call:
        def __init__(self, outcome):
            self.outcome = outcome

        def get(self, timeout):
            seen.append(timeout)
            if isinstance(self.outcome, Exception):
                raise self.outcome
            return self.outcome

    assert wait_for_run(Call({"returncode": 0})) == {"returncode": 0}
    assert wait_for_run(Call(FunctionTimeoutError("limit"))) == {}
    assert seen == [None, None]
    with pytest.raises(RuntimeError, match="boom"):
        wait_for_run(Call(RuntimeError("boom")))
