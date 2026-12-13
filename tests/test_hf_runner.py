"""The Hugging Face Jobs runner: the image, the job command, the staged code, the plan and the artifact persistence."""

import argparse
import json
import os
import subprocess
import tarfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from infra import hf_runner as hf
from infra import modal_runner as mr

BASE, HEAD = "configs/opt_gemma_full_base.yaml", "configs/opt_gemma_full_head.yaml"


def _spec(path=HEAD, max_steps=3):
    return mr.build_arm_run_spec(path, max_steps=max_steps, timeout_s=1800, approve_emergency_reserve=True)


def test_the_bootstrap_unpacks_the_archive_then_runs_modals_build_commands_in_order_from_its_lock():
    script = hf.build_bootstrap_script().splitlines()

    assert (
        script[0] == "set -euo pipefail"
        and script[1] == "mkdir -p /tmp/work && tar -xzf /code/code.tar.gz -C /tmp/work"
    )
    assert (
        script[2]
        == f"mkdir -p {mr.TRAINER_SOURCE} && cp /tmp/work/pyproject.toml /tmp/work/uv.lock {mr.TRAINER_SOURCE}/"
    )
    build = [*mr.ENGINE_INSTALL_COMMANDS, *mr.TRAINER_BUILD_COMMANDS, mr.NCCL_PARITY_COMMAND]
    positions = [script.index(command) for command in build]
    assert positions == sorted(positions) and script[-2].startswith('echo "[bootstrap] done')


def test_the_job_command_mounts_the_code_and_the_bucket_forwards_secrets_and_bootstraps_before_the_run():
    run = hf.run_command_args(HEAD, "opt_gemma_full_head", 3, 3300, "r1")
    command = hf.build_job_command(run, code_dir="/tmp/stage")

    assert command[:3] == ["hf", "jobs", "run"] and command[command.index("--flavor") + 1] == "h200x8"
    assert command[command.index("--timeout") + 1] == "3600s"
    volumes = [command[i + 1] for i, part in enumerate(command) if part == "-v"]
    assert volumes == ["/tmp/stage:/code", f"hf://buckets/{hf.RUNS_BUCKET}:/mnt/runs"]
    forwarded = [command[i + 1] for i, part in enumerate(command) if part == "-s"]
    assert forwarded == list(hf.JOB_SECRETS) and {"MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "HF_TOKEN"} <= set(forwarded)
    assert command[command.index(hf.IMAGE) :][:4] == [hf.IMAGE, "--", "bash", "-c"]
    script = command[-1]
    last = script.splitlines()[-1]
    assert script.index("uv sync") < script.index("\nexec ") and last.startswith("exec /opt/trainer/bin/python ")
    assert "/tmp/work/infra/hf_runner.py run" in last and "--max-steps 3" in last and "--timeout-s 3300" in last


def test_the_cold_start_budget_covers_a_twenty_seven_minute_boot_and_the_job_outlasts_the_run():
    assert hf.DEFAULT_RUN_TIMEOUT_S == 3300 and hf.DEFAULT_JOB_TIMEOUT_S == 3600
    assert hf.DEFAULT_JOB_TIMEOUT_S - hf.DEFAULT_RUN_TIMEOUT_S >= 300


def test_staging_packs_tracked_code_into_one_archive_without_results_secrets_or_the_environment(tmp_path):
    packed = hf.stage_code(tmp_path)
    with tarfile.open(tmp_path / hf.CODE_ARCHIVE) as archive:
        names = set(archive.getnames())

    assert [p.name for p in tmp_path.iterdir()] == [hf.CODE_ARCHIVE] and packed == len(names) > 100
    assert {"infra/hf_runner.py", "infra/ray_rank_probe.py", HEAD, "pyproject.toml", "uv.lock"} <= names
    assert not any(name.startswith(("results/", ".venv/", ".git/")) or name == ".env" for name in names)


def test_ray_starts_from_the_trainer_environment_that_runs_torchrun_with_the_requested_cpus(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(
        mr.subprocess, "run", lambda command, **kwargs: seen.append(command) or subprocess.CompletedProcess(command, 0)
    )

    mr.start_ray_head({}, tmp_path / "ray.log", num_cpus=184)

    head = seen[0]
    assert head[0] == f"{mr.TRAINER_ENV}/bin/ray" and "--num-cpus=184" in head and "--temp-dir=/tmp/ray" in head
    assert hf.build_job_command([], code_dir="/s")[-1].rstrip().endswith(f"exec {mr.TRAINER_ENV}/bin/python")


def test_diagnostics_cover_shm_limits_cgroups_and_the_ray_and_grpc_versions_of_both_interpreters():
    text = hf.collect_diagnostics()

    for command in hf.DIAGNOSTIC_COMMANDS:
        assert f"$ {command}" in text
    assert sum("grpc" in command for command in hf.DIAGNOSTIC_COMMANDS) == 2


def test_the_ray_check_launches_on_a_cpu_flavor_with_the_job_cpu_count(tmp_path, capsys):
    argv = ["launch", "--check-ray", "--flavor", "cpu-xl", "--num-cpus", "184", "--idle-s", "240", "--stage-dir"]

    assert hf.launch_job(hf.parse_args([*argv, str(tmp_path / "stage")])) == 0

    printed = capsys.readouterr().out
    assert "--flavor cpu-xl" in printed and "check-ray --num-cpus 184 --idle-s 240" in printed


def test_the_actor_check_spawns_the_runs_environment_actors_on_a_cpu_flavor(tmp_path, capsys):
    argv = ["launch", "--check-actor", "--flavor", "cpu-xl", "--num-cpus", "32", "--stage-dir"]

    assert hf.launch_job(hf.parse_args([*argv, str(tmp_path / "stage")])) == 0

    printed = capsys.readouterr().out
    assert "--flavor cpu-xl" in printed and "--actor-config configs/opt_gemma_full_head.yaml" in printed
    assert (Path(hf.__file__).parent / "actor_spawn_check.py").is_file()


@pytest.mark.parametrize(("max_steps", "windows"), [(1, []), (2, [2]), (3, [2, 3]), (20, [2, 20])])
def test_rl_metrics_windows_follow_the_two_step_minimum(max_steps, windows, tmp_path):
    commands = hf.metrics_commands(_spec(max_steps=max_steps), tmp_path)

    assert [int(command[command.index("--from-step") + 1]) for _, command in commands] == windows
    for output, command in commands:
        assert command[command.index("--out") + 1] == str(output) and command[2] == "grpo-environmental"
        assert command[command.index("--gpus") + 1] == "8"


@pytest.mark.parametrize("path", [BASE, HEAD])
def test_the_plan_matches_the_modal_topology_and_prices_the_job(path, tmp_path):
    spec = _spec(path)
    plan = hf.plan_run(spec, hf.run_paths(spec, "r1", work_dir=str(tmp_path)), environ={"HF_TOKEN": "x"})

    assert [(s["port"], s["gpus"]) for s in plan["sglang_servers"]] == [(30000, [4, 5]), (30001, [6, 7])]
    assert plan["image"] == hf.IMAGE
    assert plan["trainer"][:2] == ["/opt/trainer/bin/torchrun", "--nproc_per_node=4"]
    assert plan["trainer_cuda_visible_devices"] == "0,1,2,3" and plan["sandbox_backend"] == "modal"
    assert plan["missing_secrets"] == ["WHITECIRCLE_API_KEY", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"]
    assert plan["cost_usd"]["upper_bound"] == round((1800 + hf.JOB_MARGIN_S) / 3600 * 40, 2)
    assert plan["cost_usd"]["expected"] < plan["cost_usd"]["upper_bound"]
    assert plan["bucket_dir"].endswith(f"{spec.arm_name}/r1")


def _args(**overrides):
    values = {
        "config": HEAD,
        "phase": "opt_gemma_full_head",
        "max_steps": 3,
        "timeout_s": 1800,
        "run_id": "dry",
        "code_dir": ".",
        "work_dir": ".",
        "runs_dir": "/nonexistent-bucket",
        "dry_run": True,
    }
    return argparse.Namespace(**(values | overrides))


def test_dry_run_prints_the_plan_and_starts_nothing(monkeypatch, capsys):
    def refuse(*args, **kwargs):
        raise AssertionError("a dry run must not start a process")

    monkeypatch.setattr(subprocess, "Popen", refuse)
    monkeypatch.setattr(subprocess, "run", refuse)
    monkeypatch.setattr(os, "chdir", lambda path: None)

    assert hf.run_job(_args()) == 0

    plan = json.loads(capsys.readouterr().out)
    assert plan["dry_run"] is True and plan["arm_name"] == "opt_gemma_full_head" and plan["flavor"] == "h200x8"
    assert not Path("/nonexistent-bucket").exists()


def test_a_run_that_fails_before_training_still_syncs_what_it_wrote(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(os, "chdir", lambda path: None)
    monkeypatch.setattr(hf, "CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setattr(hf, "LOCAL_RUN_ROOT", str(tmp_path / "local"))
    monkeypatch.setattr(mr, "run_preflight_checks", lambda spec, **kwargs: {})
    monkeypatch.setattr(hf, "collect_diagnostics", lambda: "ulimit -n 1048576\n")
    monkeypatch.setattr(hf, "RAY_SESSION_LOGS", tmp_path / "ray" / "logs")
    (tmp_path / "ray" / "logs").mkdir(parents=True)
    (tmp_path / "ray" / "logs" / "raylet.err").write_text("raylet died\n")
    monkeypatch.setattr(mr, "DEFAULT_COUNTS_PATH", tmp_path / "counts.json")
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess(args, 0))

    def boom(env, log_path, num_cpus=None):
        log_path.write_text("ray head failed\n")
        raise TimeoutError("no ray")

    monkeypatch.setattr(mr, "start_ray_head", boom)
    monkeypatch.setattr(hf, "start_sglang_servers", lambda spec, watch: [object(), object()])
    monkeypatch.setattr(mr, "wait_for_sglang", lambda url, deadline, process: None)
    monkeypatch.setattr(mr, "_terminate_sglang", lambda process: None)
    monkeypatch.setattr(hf, "pin_to_cpus", lambda count: count)

    with pytest.raises(TimeoutError):
        hf.run_job(_args(dry_run=False, runs_dir=str(tmp_path / "bucket"), work_dir=".", code_dir="."))

    target = tmp_path / "bucket" / "opt_gemma_full_head" / "dry"
    assert (target / "ray_head.log").read_text() == "ray head failed\n"
    outcome = json.loads((target / "outcome.json").read_text())
    assert outcome["returncode"] == 1 and (target / "runtime.yaml").is_file()
    diagnostics = (target / "diagnostics.txt").read_text()
    assert diagnostics.startswith("ulimit -n 1048576\n")
    assert diagnostics.count("$ top single-process mapping counts") == 2  # at startup and again at teardown
    assert (target / "ray_logs" / "raylet.err").read_text() == "raylet died\n"
    assert "[artifacts] synced to" in capsys.readouterr().out


def test_artifact_sync_copies_changed_files_once_and_a_final_pass_catches_late_writes(tmp_path):
    source, target = tmp_path / "run", tmp_path / "bucket"
    (source / "tensorboard").mkdir(parents=True)
    (source / "launch.log").write_text("a\n")
    sync = hf.ArtifactSync(source, target, interval_s=3600).start()
    try:
        assert sync.sync_once() == 1 and sync.sync_once() == 0
        time.sleep(0.01)
        (source / "launch.log").write_text("a\nb\n")
        (source / "tensorboard" / "events.out").write_text("e")
    finally:
        copied = sync.stop()

    assert copied == 2
    assert (target / "launch.log").read_text() == "a\nb\n" and (target / "tensorboard" / "events.out").is_file()


def test_the_phase_timings_and_metrics_print_to_stdout_as_a_backup(tmp_path, capsys):
    (tmp_path / "launch.log").write_text(
        "noise\n12/08 07:11 - INFO - __main__ - [phase_timings] stage=step step=1 rollout_wait_s=1.0\n"
    )
    metrics = tmp_path / "rl_metrics_from2.json"
    metrics.write_text(json.dumps({"samples_per_second_per_gpu": 0.13}))

    hf.print_summaries(tmp_path, [metrics, tmp_path / "missing.json"])

    out = capsys.readouterr().out
    assert "[phase_timings] stage=step step=1 rollout_wait_s=1.0" in out
    assert 'rl_metrics_from2.json {"samples_per_second_per_gpu": 0.13}' in out and "noise" not in out


def test_a_config_for_another_launcher_is_refused(monkeypatch):
    monkeypatch.setattr(os, "chdir", lambda path: None)

    with pytest.raises(ValueError, match="trainer launcher"):
        hf.run_job(_args(config="configs/arm3_full_spec_fork.yaml", phase="", max_steps=2))


def test_the_gpu_ray_probe_starts_the_head_with_the_runs_flags_and_devices_then_runs_four_nccl_ranks_and_always_syncs_logs():
    script = hf.build_gpu_ray_probe_script("p1", idle_s=20).splitlines()
    head = next(line for line in script if "ray start --head" in line)

    assert "ray==2.58.0 grpcio==1.81.0" in script[3] and "export CUDA_VISIBLE_DEVICES=0,1,2,3" in script
    for flag in ("--port=6379", "--disable-usage-stats", "--include-dashboard=false", "--temp-dir=/tmp/ray"):
        assert flag in head
    assert "--num-cpus=32" in head and head.startswith("taskset -c 0-31 /tmp/rayenv/bin/ray start --head")
    assert "--object-store-memory=4294967296" in head and "export OMP_NUM_THREADS=1" in script
    assert any(line.startswith("taskset -c 0-31 /opt/sglang/bin/python -m torch.distributed.run") for line in script)
    assert any("ulimit -a" in line for line in script)
    order = [
        next(i for i, line in enumerate(script) if marker in line)
        for marker in (
            head,
            "sleep 20",
            "ray status",
            "torch.distributed.run --nproc_per_node=4",
            "RC=$?",
            "cp -rL /tmp/ray/session_latest/logs",
        )
    ]
    assert order == sorted(order) and script[0] == "set -uo pipefail" and script[-1] == "exit $RC"


def _fake_run(monkeypatch, tmp_path, events):
    monkeypatch.setattr(os, "chdir", lambda path: None)
    monkeypatch.setattr(hf, "CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setattr(hf, "LOCAL_RUN_ROOT", str(tmp_path / "local"))
    monkeypatch.setattr(hf, "RAY_SESSION_LOGS", tmp_path / "ray")
    monkeypatch.setattr(hf, "collect_diagnostics", lambda: "")
    monkeypatch.setattr(mr, "run_preflight_checks", lambda spec, **kwargs: {})
    monkeypatch.setattr(mr, "DEFAULT_COUNTS_PATH", tmp_path / "counts.json")
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess(args, 0))
    monkeypatch.setattr(
        hf, "start_sglang_servers", lambda spec, watch: events.append("servers") or [object(), object()]
    )
    monkeypatch.setattr(mr, "wait_for_sglang", lambda url, deadline, process: events.append("ready"))
    monkeypatch.setattr(mr, "_terminate_sglang", lambda process: None)
    monkeypatch.setattr(hf, "pin_to_cpus", lambda count: events.append(f"pin{count}") or count)

    def ray_head(env, log_path, num_cpus=None):
        events.append(("ray", num_cpus, {key: env.get(key) for key in hf.THREAD_POOL_ENV}))

    monkeypatch.setattr(mr, "start_ray_head", ray_head)

    def trainer(command, **kwargs):
        events.append(("trainer", kwargs["env"].get("OMP_NUM_THREADS")))
        return 0, None

    monkeypatch.setattr(mr, "run_trainer", trainer)


def test_ray_starts_after_both_servers_are_ready_pinned_to_32_cores_with_single_threaded_pools(monkeypatch, tmp_path):
    events = []
    _fake_run(monkeypatch, tmp_path, events)

    assert hf.run_job(_args(dry_run=False, runs_dir=str(tmp_path / "bucket"))) == 0

    assert events[:6] == ["servers", "ready", "ready", "pin32", ("ray", 32, hf.THREAD_POOL_ENV), ("trainer", "4")]
    assert {k: hf.THREAD_POOL_ENV[k] for k in ("OMP_NUM_THREADS", "RAY_num_grpc_threads", "MALLOC_ARENA_MAX")} == {
        "OMP_NUM_THREADS": "1",
        "RAY_num_grpc_threads": "2",
        "MALLOC_ARENA_MAX": "2",
    }
    assert hf.RAY_CPUS == 32


def test_pinning_keeps_the_first_cores_and_everything_started_after_inherits_them(monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(192)), raising=False)
    pinned = {}
    monkeypatch.setattr(os, "sched_setaffinity", lambda pid, cores: pinned.update(cores=sorted(cores)), raising=False)

    assert hf.pin_to_cpus(32) == 32 and pinned["cores"] == list(range(32))


def test_diagnostics_record_the_full_ulimit_listing():
    assert "bash -c 'ulimit -a'" in hf.DIAGNOSTIC_COMMANDS


def test_the_job_image_is_the_hf_registry_mirror_of_the_engine_image_unless_overridden(monkeypatch):
    assert hf.IMAGE.startswith("cr.hf.co/shreyansh6/halo:") and hf.IMAGE.endswith(mr.SGLANG_IMAGE.rpartition(":")[2])


def test_the_pids_trace_logs_the_cgroups_live_count_with_a_timestamp(tmp_path):
    source, trace = tmp_path / "pids.current", tmp_path / "pids_trace.log"
    source.write_text("4377\n")

    hf.PidsTrace(trace, interval_s=0.01, source=source).start().stop()

    assert trace.read_text().splitlines()[0].endswith("pids.current=4377")
    hf.PidsTrace(trace, source=tmp_path / "missing").sample()
    assert trace.read_text().splitlines()[-1].endswith("pids.current=unreadable")


def test_the_servers_get_four_openmp_threads_and_the_trainer_and_ray_get_the_grpc_caps(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(hf.subprocess, "Popen", lambda command, **kwargs: seen.append(kwargs["env"]) or _Silent())
    monkeypatch.setattr(hf.mr, "plan_sglang_servers", lambda spec: [SimpleNamespace(port=30000, gpus=(4, 5))])
    monkeypatch.setattr(hf.mr, "build_sglang_command", lambda *args, **kwargs: ["sglang"])
    watch = SimpleNamespace(follow=lambda stream: None)

    hf.start_sglang_servers(SimpleNamespace(), watch)

    assert seen[0]["OMP_NUM_THREADS"] == "4" and seen[0]["MALLOC_ARENA_MAX"] == "2"
    assert set(hf.RAY_THREAD_CAPS) <= set(hf.THREAD_POOL_ENV) and len(hf.RAY_THREAD_CAPS) == 5


class _Silent:
    stdout = None


def test_cgroup_state_records_files_and_the_three_processes_with_the_most_mappings(tmp_path):
    cgroup = tmp_path / "pids.events"
    cgroup.write_text("max 3\n")
    proc = tmp_path / "proc"
    for pid, comm, lines in ((11, "small", 2), (12, "huge", 9), (13, "mid", 5), (14, "big", 7)):
        (proc / str(pid)).mkdir(parents=True)
        (proc / str(pid) / "maps").write_text("m\n" * lines)
        (proc / str(pid) / "comm").write_text(comm + "\n")
    (proc / "self").mkdir()
    target = tmp_path / "diagnostics.txt"
    target.write_text("earlier\n")
    hf.record_cgroup_state(target, (cgroup, tmp_path / "memory.peak"), proc)
    assert target.read_text() == (
        f"earlier\n$ cat {cgroup}\nmax 3\n$ cat {tmp_path / 'memory.peak'}\nunreadable\n"
        "$ top single-process mapping counts (maps lines, pid, comm)\n9 12 huge\n7 14 big\n5 13 mid\n"
    )


@pytest.mark.parametrize("arm", ["base", "head"])
def test_node_setup_is_advisory(arm, monkeypatch, capsys):
    monkeypatch.setattr(hf, "run_job", lambda *_: pytest.fail("unexpected live run"))
    monkeypatch.setattr(hf.os, "access", lambda *_: False)
    monkeypatch.setenv("HF_TOKEN", "private-test-value")
    monkeypatch.delenv("WHITECIRCLE_ENVIRONMENT_ID", raising=False)
    argv = ["node", "--arm", arm]
    assert hf.main(argv) == 0
    output = capsys.readouterr().out
    plan = json.loads(output)
    assert not plan["live"] and plan["image"] == hf.IMAGE
    assert mr.SGLANG_PYTHON in plan["missing_executables"]
    setup = "\n".join(plan["provisioning"])
    assert setup.endswith(f"node --arm {arm}") and "--live" not in setup
    assert "stage-code" in setup and "build_bootstrap_script" in setup
    for script in (setup, hf.build_bootstrap_script("/tmp/halo-code", "/tmp/work")):
        subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    with pytest.raises(RuntimeError, match="WHITECIRCLE_ENVIRONMENT_ID") as exc:
        hf.main([*argv, "--live"])
    assert setup in str(exc.value)
    assert "private-test-value" not in output + str(exc.value)
