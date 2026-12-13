"""Hugging Face Jobs launcher for the 8× H200 opt-gemma Base/Head pair, mirroring ``modal_runner``'s trainer launcher.

One Job container holds the whole stack: a Ray head, two SGLang servers on the GPUs past the trainer's, and Halo's
trainer ranks on the first GPUs. The Job starts on the public SGLang image and builds the engine installs and the
``/opt/trainer`` environment from the lock first, the code arriving as a staged checkout (no secrets or results)
mounted at ``/code`` and copied to ``/tmp/work``. Everything the run writes is copied to a storage bucket every minute
and once more on exit, whatever the exit, and the phase timings and metrics JSON also print to stdout.

Subcommands: ``stage-code`` (the clean checkout archive), ``launch`` (the ``hf jobs run`` command), ``run`` (what runs
inside the container; ``--dry-run`` plans it without a GPU) and ``check-ray`` (a four-rank Ray registration check).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from infra import modal_runner as mr  # noqa: E402

logger = logging.getLogger(__name__)

NAMESPACE = "shreyansh6"
# The engine image mirrored to HF's registry, since public ECR rate-limits anonymous pulls from Jobs hosts.
IMAGE = os.environ.get("HF_JOB_IMAGE", "cr.hf.co/shreyansh6/halo:sglang-0.5.22-1.3.0")
RUNS_BUCKET = f"{NAMESPACE}/halo-spec-gate-runs"
CODE_MOUNT = "/code"
RUNS_MOUNT = "/mnt/runs"
WORK_DIR = "/tmp/work"
LOCAL_RUN_ROOT = "/tmp/halo-runs"
CACHE_ROOT = "/tmp/halo-cache"
FLAVOR = "h200x8"
FLAVOR_USD_PER_HOUR = 40.0
# The Job's own limit sits this far past the run's budget: image pull, the model download and the final sync.
JOB_MARGIN_S = 600
# Seconds the bootstrap took, so the run deadline counts from the start of the Job.
BOOTSTRAP_ENV = "HF_BOOTSTRAP_S"
SYNC_INTERVAL_S = 60.0
# Keys the container needs; each is forwarded from the launching shell as a Job secret.
JOB_SECRETS = (
    "HF_TOKEN",
    "WHITECIRCLE_API_KEY",
    "WHITECIRCLE_ENVIRONMENT_ID",
    "WHITECIRCLE_HARD_POLICY_ID",
    "WHITECIRCLE_SOFT_POLICY_ID",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
)
REQUIRED_SECRETS = ("HF_TOKEN", "WHITECIRCLE_API_KEY", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET")
STAGE_EXCLUDED_PREFIXES = ("results/", ".claude/")
METRICS_SCRIPT = "scripts/benchmarks/reference/rl_metrics.py"
PHASE_TAG = "[phase_timings]"
CODE_ARCHIVE = "code.tar.gz"
RAY_SESSION_LOGS = Path(mr.RAY_TEMP_DIR) / "session_latest" / "logs"
RAY_PROBE_SCRIPT = "infra/ray_rank_probe.py"
ACTOR_CHECK_SCRIPT = "infra/actor_spawn_check.py"
# One Job limit past the run's: a cold start (queue, bootstrap, model download) took 27 minutes before training began.
# Ray's thread pools scale with the cores a process may use: on the Job's 192 cores its 192 pre-started workers
# exhausted the container's threads and crashed the raylet. Halo's actors hold no CPU while they run, so 32 cover them.
RAY_CPUS = 32
# Ray's own gRPC server and call threads default to a count scaled by the host's cores, in every worker.
RAY_THREAD_CAPS = {
    "RAY_worker_num_grpc_internal_threads": "2",
    "RAY_num_grpc_threads": "2",
    "RAY_core_worker_num_server_call_thread": "1",
    "RAY_num_server_call_thread": "1",
    "MALLOC_ARENA_MAX": "2",
}
THREAD_POOL_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "TOKENIZERS_PARALLELISM": "false",
    **RAY_THREAD_CAPS,
}
# The SGLang servers and the trainer ranks stay unpinned, so their math and tokenizer pools would size to the 192 host
# cores; four threads each leave the container's thread budget to Ray's 128 actors.
PROCESS_THREAD_ENV = {
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "4",
    "TOKENIZERS_PARALLELISM": "false",
    "MALLOC_ARENA_MAX": "2",
}
SERVER_THREAD_ENV = PROCESS_THREAD_ENV
PIDS_CURRENT = Path("/sys/fs/cgroup/pids.current")
PIDS_TRACE_INTERVAL_S = 2
CGROUP_STATE_FILES = tuple(
    Path("/sys/fs/cgroup") / name for name in ("pids.events", "pids.peak", "memory.current", "memory.peak")
)
PROC_ROOT = Path("/proc")
TOP_MAPS_PROCESSES = 3
DEFAULT_RUN_TIMEOUT_S = 3300
DEFAULT_JOB_TIMEOUT_S = 3600
DIAGNOSTIC_COMMANDS = (
    "df -h /dev/shm /tmp",
    "sh -c 'cat /sys/fs/cgroup/cpu.max 2>&1'",
    "sh -c 'nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv 2>&1 | head -12'",
    "bash -c 'ulimit -a'",
    "id",
    "nproc",
    "free -h",
    "sh -c 'cat /sys/fs/cgroup/pids.max /sys/fs/cgroup/memory.max 2>&1'",
    f"{mr.TRAINER_ENV}/bin/ray --version",
    f'{mr.TRAINER_ENV}/bin/python -c \'import grpc, ray; print("ray", ray.__version__, "grpcio", grpc.__version__)\'',
    f"{mr.SGLANG_PYTHON} -c 'import grpc; print(\"sglang env grpcio\", grpc.__version__)'",
)


DIAGNOSTIC_COMMANDS_FOR_SHELL = tuple(
    command for command in DIAGNOSTIC_COMMANDS if "/opt/trainer" not in command and mr.SGLANG_PYTHON not in command
)


def build_bootstrap_script(code_mount: str = CODE_MOUNT, work_dir: str = WORK_DIR) -> str:
    """The shell the Job starts with: the staged archive unpacked in one read, then the engine installs and the
    ``/opt/trainer`` build from ``modal_runner``'s own command tuples with the lock it carried, then the NCCL check."""
    return "\n".join(
        [
            "set -euo pipefail",
            f"mkdir -p {work_dir} && tar -xzf {code_mount}/{CODE_ARCHIVE} -C {work_dir}",
            f"mkdir -p {mr.TRAINER_SOURCE} && cp {work_dir}/pyproject.toml {work_dir}/uv.lock {mr.TRAINER_SOURCE}/",
            'echo "[bootstrap] start"',
            *mr.ENGINE_INSTALL_COMMANDS,
            'echo "[bootstrap] engine installs done at ${SECONDS}s"',
            *mr.TRAINER_BUILD_COMMANDS,
            mr.NCCL_PARITY_COMMAND,
            'echo "[bootstrap] done in ${SECONDS}s"',
            f"export {BOOTSTRAP_ENV}=$SECONDS",
        ]
    )


def listed_files(root: Path) -> list[str]:
    output = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=root,
        capture_output=True,
        check=True,
    ).stdout
    return [name for name in output.decode().split("\0") if name]


def stage_code(dest: Path, root: Path = Path(".")) -> int:
    """Pack the files git lists (tracked, or untracked and not ignored), minus results, into ``dest/code.tar.gz``: no
    ``.env``, ``.venv``, ``.git`` or run artifacts leave the machine, and the mount serves one file where thousands of
    lazily fetched ones took minutes. Returns the number of files packed."""
    dest.mkdir(parents=True, exist_ok=True)
    count = 0
    with tarfile.open(dest / CODE_ARCHIVE, "w:gz") as archive:
        for name in listed_files(root):
            if name.startswith(STAGE_EXCLUDED_PREFIXES) or not (root / name).is_file():
                continue
            archive.add(root / name, arcname=name)
            count += 1
    return count


def job_timeout_s(run_timeout_s: int) -> int:
    return run_timeout_s + JOB_MARGIN_S


def estimate_cost_usd(seconds: float) -> float:
    return seconds / 3600.0 * FLAVOR_USD_PER_HOUR


def run_command_args(config: str, phase: str, max_steps: int, timeout_s: int, run_id: str) -> list[str]:
    return [
        f"{WORK_DIR}/infra/hf_runner.py",
        "run",
        "--config",
        config,
        "--phase",
        phase,
        "--max-steps",
        str(max_steps),
        "--timeout-s",
        str(timeout_s),
        "--run-id",
        run_id,
    ]


def build_job_command(
    command_args: Sequence[str],
    *,
    code_dir: str | Path,
    job_timeout_s: int = DEFAULT_JOB_TIMEOUT_S,
    namespace: str = NAMESPACE,
    flavor: str = FLAVOR,
) -> list[str]:
    """The ``hf jobs run`` argv: the staged code, the runs bucket and every secret, then the bootstrap and the runner
    script named by ``command_args`` on the trainer's own interpreter."""
    secrets = [part for name in JOB_SECRETS for part in ("-s", name)]
    return [
        "hf",
        "jobs",
        "run",
        "--flavor",
        flavor,
        "--timeout",
        f"{job_timeout_s}s",
        "--namespace",
        namespace,
        "--detach",
        "-v",
        f"{code_dir}:{CODE_MOUNT}",
        "-v",
        f"hf://buckets/{RUNS_BUCKET}:{RUNS_MOUNT}",
        *secrets,
        IMAGE,
        "--",
        "bash",
        "-c",
        build_bootstrap_script() + "\nexec " + shlex.join([f"{mr.TRAINER_ENV}/bin/python", *command_args]),
    ]


def container_env(work_dir: str = WORK_DIR) -> dict[str, str]:
    """``modal_runner``'s container environment, with the caches on the Job's local disk."""
    return {
        "PYTHONPATH": work_dir,
        "HALO_IN_CONTAINER": "1",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": f"{CACHE_ROOT}/hf",
        "HF_DATASETS_CACHE": f"{CACHE_ROOT}/hf/datasets",
        "TRITON_CACHE_DIR": f"{CACHE_ROOT}/triton_cache",
        "TORCHINDUCTOR_CACHE_DIR": f"{CACHE_ROOT}/torchinductor_cache",
        "TMPDIR": f"{CACHE_ROOT}/tmp",
        "HALO_DATA_ROOT": CACHE_ROOT,
        "HALO_GPU_TYPE": "H200",
        "NCCL_CUMEM_ENABLE": "1",
        **mr.RAY_ENV,
    }


def metrics_commands(
    spec: mr.ArmRunSpec, artifact_dir: Path, *, python: str | None = None
) -> list[tuple[Path, list[str]]]:
    """``(output, argv)`` of each ``rl_metrics.py`` window: it needs ``2 <= from_step <= max_steps``, so a run of fewer
    than two steps has none, and a longer one measures from step 2 and from the last step."""
    python = python or f"{mr.TRAINER_ENV}/bin/python"
    windows = sorted({k for k in (2, spec.max_steps) if 2 <= k <= spec.max_steps})
    return [
        (
            artifact_dir / f"rl_metrics_from{k}.json",
            [
                python,
                METRICS_SCRIPT,
                "grpo-environmental",
                str(artifact_dir / "tensorboard"),
                "--config",
                str(spec.config_path),
                "--gpus",
                str(spec.trainer_gpus + spec.sglang_gpus),
                "--out",
                str(artifact_dir / f"rl_metrics_from{k}.json"),
                "--log",
                str(artifact_dir / "launch.log"),
                "--from-step",
                str(k),
            ],
        )
        for k in windows
    ]


class ArtifactSync:
    """Copies a run directory to the bucket mount every ``interval_s`` and on ``stop``, so a failed or timed-out Job
    leaves its logs behind. A file is copied again when its size or modification time changed."""

    def __init__(self, source: Path, target: Path, interval_s: float = SYNC_INTERVAL_S):
        self.source, self.target, self.interval_s = source, target, interval_s
        self._seen: dict[Path, tuple[int, float]] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="artifact-sync")

    def sync_once(self) -> int:
        copied = 0
        for path in self.source.rglob("*"):
            try:
                if not path.is_file():
                    continue
                stat = path.stat()
                if self._seen.get(path) == (stat.st_size, stat.st_mtime):
                    continue
                destination = self.target / path.relative_to(self.source)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
                self._seen[path] = (stat.st_size, stat.st_mtime)
                copied += 1
            except OSError:
                logger.exception("Could not sync %s.", path)
        return copied

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.sync_once()

    def start(self) -> ArtifactSync:
        self.target.mkdir(parents=True, exist_ok=True)
        self._thread.start()
        return self

    def stop(self) -> int:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=self.interval_s)
        return self.sync_once()


class PidsTrace:
    """Appends the cgroup's live pid and thread count to ``path`` every few seconds until stopped, so a run that dies at
    its thread limit leaves the curve that led there."""

    def __init__(self, path: Path, interval_s: float = PIDS_TRACE_INTERVAL_S, source: Path = PIDS_CURRENT):
        self.path, self.interval_s, self.source = path, interval_s, source
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="pids-trace")

    def sample(self) -> None:
        try:
            current = self.source.read_text().strip()
        except OSError:
            current = "unreadable"
        with self.path.open("a") as trace:
            trace.write(f"{time.strftime('%H:%M:%S')} pids.current={current}\n")

    def _loop(self) -> None:
        while True:
            self.sample()
            if self._stop.wait(self.interval_s):
                return

    def start(self) -> PidsTrace:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=self.interval_s)


def top_maps_counts(proc_root: Path = PROC_ROOT, count: int = TOP_MAPS_PROCESSES) -> list[tuple[int, int, str]]:
    """The ``count`` processes with the most memory mappings, as (mappings, pid, command): ``vm.max_map_count`` limits
    one process's mappings, so only the largest single process matters."""
    found = []
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return found
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            mappings = (entry / "maps").read_text().count("\n")
            command = (entry / "comm").read_text().strip()
        except OSError:
            continue
        found.append((mappings, int(entry.name), command))
    return sorted(found, reverse=True)[:count]


def record_cgroup_state(path: Path, files: tuple[Path, ...] = CGROUP_STATE_FILES, proc_root: Path = PROC_ROOT) -> None:
    """Appends the cgroup's pid-limit events and peaks, its memory use, and the processes with the most mappings to
    ``path``: a ``max`` count above zero in ``pids.events`` means a pid limit refused a thread."""
    with path.open("a") as diagnostics:
        for source in files:
            try:
                text = source.read_text().strip()
            except OSError:
                text = "unreadable"
            diagnostics.write(f"$ cat {source}\n{text}\n")
        diagnostics.write("$ top single-process mapping counts (maps lines, pid, comm)\n")
        for mappings, pid, command in top_maps_counts(proc_root):
            diagnostics.write(f"{mappings} {pid} {command}\n")


@dataclass(frozen=True)
class RunPaths:
    work_dir: Path
    artifact_dir: Path
    bucket_dir: Path


def run_paths(spec: mr.ArmRunSpec, run_id: str, *, work_dir: str = WORK_DIR, runs_root: str = RUNS_MOUNT) -> RunPaths:
    return RunPaths(
        work_dir=Path(work_dir),
        artifact_dir=Path(LOCAL_RUN_ROOT) / spec.arm_name / run_id,
        bucket_dir=Path(runs_root) / spec.arm_name / run_id,
    )


def plan_run(spec: mr.ArmRunSpec, paths: RunPaths, *, environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """What ``run`` would start, as data: the commands, the paths, the missing keys and the cost bounds."""
    env = os.environ if environ is None else environ
    runtime_config = paths.artifact_dir / "runtime.yaml"
    return {
        "arm_name": spec.arm_name,
        "image": IMAGE,
        "flavor": FLAVOR,
        "sandbox_backend": spec.sandbox_backend,
        "max_steps": spec.max_steps,
        "timeout_s": spec.timeout_s,
        "ray_head": mr.build_ray_head_command(mr.available_cpus()),
        "sglang_servers": [
            {
                "port": plan.port,
                "gpus": list(plan.gpus),
                "command": mr.build_sglang_command(spec, host=mr.SGLANG_LOOPBACK, port=plan.port),
            }
            for plan in mr.plan_sglang_servers(spec)
        ],
        "trainer": mr.build_trainer_command(spec, runtime_config),
        "trainer_cuda_visible_devices": ",".join(map(str, range(spec.trainer_gpus))),
        "metrics": [command for _, command in metrics_commands(spec, paths.artifact_dir)],
        "work_dir": str(paths.work_dir),
        "artifact_dir": str(paths.artifact_dir),
        "bucket_dir": str(paths.bucket_dir),
        "missing_secrets": [name for name in REQUIRED_SECRETS if not env.get(name, "").strip()],
        "cost_usd": {
            "upper_bound": round(estimate_cost_usd(job_timeout_s(spec.timeout_s)), 2),
            "expected": round(estimate_cost_usd(EXPECTED_JOB_S), 2),
        },
    }


# The 3-step Head run took 1,157 s on Modal with a warm image and cache; a cold Job adds the image pull and the model
# download, so the expected cost leans on this figure plus that margin.
EXPECTED_JOB_S = 1157 + 360


def start_sglang_servers(spec: mr.ArmRunSpec, watch: mr.ServerLogWatch) -> list[subprocess.Popen]:
    servers: list[subprocess.Popen] = []
    for plan in mr.plan_sglang_servers(spec):
        server = subprocess.Popen(
            mr.build_sglang_command(spec, host=mr.SGLANG_LOOPBACK, port=plan.port),
            start_new_session=True,
            env={
                **os.environ,
                **SERVER_THREAD_ENV,
                "CUDA_VISIBLE_DEVICES": ",".join(map(str, plan.gpus)),
                "NCCL_CUMEM_ENABLE": "1",
            },
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        servers.append(server)
        watch.follow(server.stdout)
    return servers


def print_summaries(artifact_dir: Path, metrics_outputs: Sequence[Path]) -> None:
    """The secondary backup: every phase-timings line of the launch log and each metrics JSON, on stdout."""
    log = artifact_dir / "launch.log"
    if log.is_file():
        for line in log.read_text(errors="ignore").splitlines():
            if PHASE_TAG in line:
                sys.stdout.write(line[line.index(PHASE_TAG) :] + "\n")
    for output in metrics_outputs:
        if output.is_file():
            sys.stdout.write(f"[rl_metrics] {output.name} {json.dumps(json.loads(output.read_text()))}\n")
    sys.stdout.flush()


def pin_to_cpus(count: int) -> int:
    """Restrict this process, and every child started after, to the first ``count`` cores (what ``taskset`` does);
    returns the cores left."""
    cores = sorted(os.sched_getaffinity(0))[:count]
    os.sched_setaffinity(0, cores)
    return len(cores)


def collect_diagnostics() -> str:
    """Resource limits and Ray and grpc versions of both interpreters, for the failure a Job's limits could cause."""
    sections = []
    for command in DIAGNOSTIC_COMMANDS:
        result = subprocess.run(command, shell=True, capture_output=True, text=True, check=False)
        sections.append(f"$ {command}\n{(result.stdout + result.stderr).strip()}")
    return "\n".join(sections) + "\n"


def mark(start_t: float, label: str) -> None:
    sys.stdout.write(f"[hf_runner] t={time.monotonic() - start_t:.0f}s {label}\n")
    sys.stdout.flush()


def run_job(args: argparse.Namespace) -> int:
    """The container's work: orchestrate as ``run_halo_trainer_remote`` does, persist on every exit."""
    start_t = time.monotonic() - float(os.environ.get(BOOTSTRAP_ENV, 0))
    run_id = args.run_id or uuid4().hex
    code_dir, work_dir = Path(args.code_dir), Path(args.work_dir)
    if code_dir.resolve() != work_dir.resolve():
        shutil.copytree(code_dir, work_dir, dirs_exist_ok=True)
    os.chdir(work_dir)
    os.environ.update(container_env(str(work_dir)))
    spec = mr.build_arm_run_spec(
        args.config,
        phase=args.phase or None,
        max_steps=args.max_steps if args.max_steps > 0 else None,
        timeout_s=args.timeout_s if args.timeout_s > 0 else None,
        approve_emergency_reserve=True,
    )
    mr.verify_shared_stack(spec)
    if spec.launcher != mr.TRAINER_LAUNCHER:
        raise ValueError(
            f"{spec.config_path} uses launcher {spec.launcher!r}; hf_runner runs only the trainer launcher."
        )
    paths = run_paths(spec, run_id, work_dir=args.work_dir, runs_root=args.runs_dir)
    if args.dry_run:
        sys.stdout.write(json.dumps({"dry_run": True, **plan_run(spec, paths)}, indent=2) + "\n")
        return 0
    mr.run_preflight_checks(spec, probe_whitecircle_api=False)
    for name in ("hf", "hf/datasets", "triton_cache", "torchinductor_cache", "tmp"):
        (Path(CACHE_ROOT) / name).mkdir(parents=True, exist_ok=True)
    paths.artifact_dir.mkdir(parents=True, exist_ok=True)
    sync = ArtifactSync(paths.artifact_dir, paths.bucket_dir).start()
    ray_sync = ArtifactSync(RAY_SESSION_LOGS, paths.bucket_dir / "ray_logs").start()
    pids_trace = PidsTrace(paths.artifact_dir / "pids_trace.log").start()
    diagnostics = collect_diagnostics()
    (paths.artifact_dir / "diagnostics.txt").write_text(diagnostics)
    record_cgroup_state(paths.artifact_dir / "diagnostics.txt")
    sys.stdout.write(f"[diagnostics]\n{diagnostics}")
    mark(start_t, "spec ready")
    runtime_config_path = mr.prepare_runtime_config(
        spec,
        paths.artifact_dir / "runtime.yaml",
        output_dir=str(paths.artifact_dir / "tensorboard"),
        server_urls=spec.server_urls,
        whitecircle_env_id=os.environ.get("WHITECIRCLE_ENVIRONMENT_ID") or None,
    )
    trainer_env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": ",".join(map(str, range(spec.trainer_gpus))),
        "DIST_NCCL_TIMEOUT_MINUTES": mr.TRAINER_NCCL_TIMEOUT_MINUTES,
        **mr.RAY_ENV,
        **PROCESS_THREAD_ENV,
        **RAY_THREAD_CAPS,
    }
    servers: list[subprocess.Popen] = []
    returncode, failure = 1, None
    counts: dict[str, Any] = {}
    metrics_outputs: list[Path] = []
    sandbox_counts = mr.SandboxCounts(mr.DEFAULT_COUNTS_PATH)
    sandbox_counts.reset()
    watch = mr.ServerLogWatch()
    try:
        servers = start_sglang_servers(spec, watch)
        for url, process in zip(spec.server_urls, servers, strict=True):
            mr.wait_for_sglang(url, start_t + spec.timeout_s, process)
        sys.stdout.write("SGLang servers are ready on loopback.\n")
        mark(start_t, f"servers ready; pinned to {pin_to_cpus(RAY_CPUS)} cores")
        mr.start_ray_head({**trainer_env, **THREAD_POOL_ENV}, paths.artifact_dir / "ray_head.log", num_cpus=RAY_CPUS)
        mark(start_t, "ray head up, trainer launching")
        returncode, failure = mr.run_trainer(
            mr.build_trainer_command(spec, runtime_config_path),
            env=trainer_env,
            log_path=paths.artifact_dir / "launch.log",
            deadline=start_t + spec.timeout_s,
            watch=watch,
        )
        if failure is not None:
            logger.error("Stopped the trainer: %s", failure)
    except BaseException:
        logger.exception("The run failed before the trainer finished.")
        raise
    finally:
        record_cgroup_state(paths.artifact_dir / "diagnostics.txt")
        for server in servers:
            mr._terminate_sglang(server)
        subprocess.run(mr.build_ray_stop_command(), check=False, env=trainer_env, capture_output=True)
        pids_trace.stop()
        counts = sandbox_counts.read()
        sys.stdout.write(f"[sandboxes] {json.dumps(counts)}\n")
        if returncode == 0:
            for output, command in metrics_commands(spec, paths.artifact_dir):
                subprocess.run(command, check=False, env=trainer_env, cwd=work_dir)
                metrics_outputs.append(output)
        (paths.artifact_dir / "outcome.json").write_text(
            json.dumps(
                {
                    "arm_name": spec.arm_name,
                    "returncode": returncode,
                    "failure": failure,
                    "elapsed_s": round(time.monotonic() - start_t, 3),
                    "sandbox_counts": counts,
                },
                indent=2,
            )
        )
        print_summaries(paths.artifact_dir, metrics_outputs)
        mark(start_t, f"trainer returncode={returncode}")
        copied = sync.stop() + ray_sync.stop()
        sys.stdout.write(f"[artifacts] synced to {paths.bucket_dir} (final pass copied {copied} files)\n")
        sys.stdout.flush()
    return returncode


def check_ray(args: argparse.Namespace) -> int:
    """The registration check: a Ray head with ``num_cpus`` CPUs, an idle wait, then four torchrun ranks that connect
    to it and run a remote task. Ray's session logs reach the bucket whatever the outcome."""
    start_t = time.monotonic() - float(os.environ.get(BOOTSTRAP_ENV, 0))
    run_id = args.run_id or uuid4().hex
    work_dir = Path(args.work_dir)
    os.chdir(work_dir)
    os.environ.update(container_env(args.work_dir))
    out, bucket = Path(LOCAL_RUN_ROOT) / "ray_check" / run_id, Path(args.runs_dir) / "ray_check" / run_id
    out.mkdir(parents=True, exist_ok=True)
    sync = ArtifactSync(out, bucket).start()
    ray_sync = ArtifactSync(RAY_SESSION_LOGS, bucket / "ray_logs").start()
    env = {**os.environ, **mr.RAY_ENV, **THREAD_POOL_ENV}
    returncode = 1
    try:
        diagnostics = collect_diagnostics()
        (out / "diagnostics.txt").write_text(diagnostics)
        sys.stdout.write(f"[diagnostics]\n{diagnostics}")
        mr.start_ray_head(env, out / "ray_head.log", num_cpus=args.num_cpus)
        mark(start_t, f"ray head up with {args.num_cpus} CPUs; idle {args.idle_s}s")
        time.sleep(args.idle_s)
        status = subprocess.run(mr.build_ray_status_command(), env=env, capture_output=True, text=True, check=False)
        (out / "ray_status_after_idle.txt").write_text(status.stdout + status.stderr)
        sys.stdout.write(f"[ray status after idle] rc={status.returncode}\n{status.stdout}{status.stderr}")
        if args.actor_config:
            probe = [f"{mr.TRAINER_ENV}/bin/python", f"{work_dir}/{ACTOR_CHECK_SCRIPT}", args.actor_config]
        else:
            probe = [f"{mr.TRAINER_ENV}/bin/torchrun", "--nproc_per_node=4", f"{work_dir}/{RAY_PROBE_SCRIPT}"]
        returncode = subprocess.run([*probe, mr.RAY_HEAD_ADDRESS], env=env, check=False).returncode
        mark(start_t, f"probe returncode={returncode}")
    finally:
        subprocess.run(mr.build_ray_stop_command(), check=False, env=env, capture_output=True)
        (out / "outcome.json").write_text(json.dumps({"returncode": returncode, "num_cpus": args.num_cpus}))
        raylet_err = RAY_SESSION_LOGS / "raylet.err"
        if raylet_err.is_file():
            sys.stdout.write(f"[raylet.err tail]\n{raylet_err.read_text(errors='ignore')[-3000:]}\n")
        copied = sync.stop() + ray_sync.stop()
        sys.stdout.write(f"[artifacts] synced to {bucket} ({copied} files)\n")
        sys.stdout.flush()
    return returncode


def build_gpu_ray_probe_script(run_id: str, *, idle_s: int, ray_env: str = "/tmp/rayenv") -> str:
    """A bash script for a GPU Job that skips the trainer build: it installs Ray into ``ray_env``, starts the head with
    the run's own flags and ``CUDA_VISIBLE_DEVICES``, waits ``idle_s``, then has four torchrun ranks initialise NCCL
    and connect to the head. The Ray session logs are copied to the bucket whatever the outcome."""
    out = f"{RUNS_MOUNT}/ray_check/{run_id}"
    head = mr.build_ray_head_command(0)
    head[0] = f"{ray_env}/bin/ray"
    pin = ["taskset", "-c", f"0-{RAY_CPUS - 1}"]
    head = [*pin, *(part.replace("--num-cpus=0", f"--num-cpus={RAY_CPUS}") for part in head)]
    exports = [f"export {key}={shlex.quote(value)}" for key, value in container_env().items() if key != "PYTHONPATH"]
    status = [f"{ray_env}/bin/ray", "status", f"--address={mr.RAY_HEAD_ADDRESS}"]
    return "\n".join(
        [
            "set -uo pipefail",
            f"mkdir -p {WORK_DIR} {out} {CACHE_ROOT}/tmp && tar -xzf {CODE_MOUNT}/{CODE_ARCHIVE} -C {WORK_DIR}",
            "SECONDS=0",
            f"{mr.SGLANG_PYTHON} -m pip install --quiet --target {ray_env} ray==2.58.0 grpcio==1.81.0 2>&1 | tail -3",
            'echo "[probe] ray installed in ${SECONDS}s"',
            *exports,
            f"export PYTHONPATH={ray_env}:{WORK_DIR}",
            "export CUDA_VISIBLE_DEVICES=0,1,2,3",
            *[f"export {key}={value}" for key, value in THREAD_POOL_ENV.items()],
            f"{{ {'; '.join(DIAGNOSTIC_COMMANDS_FOR_SHELL)}; }} 2>&1 | tee {out}/diagnostics.txt",
            " ".join(head),
            f"sleep {idle_s}",
            f"{' '.join(status)} 2>&1 | tee {out}/ray_status.txt",
            f"{' '.join(pin)} {mr.SGLANG_PYTHON} -m torch.distributed.run --nproc_per_node=4 "
            f"{WORK_DIR}/{RAY_PROBE_SCRIPT} {mr.RAY_HEAD_ADDRESS}",
            "RC=$?",
            f"{ray_env}/bin/ray stop --force >/dev/null 2>&1",
            f"cp -rL {mr.RAY_TEMP_DIR}/session_latest/logs {out}/ray_logs",
            'echo "[probe] returncode=$RC elapsed=${SECONDS}s"',
            f'printf \'{{"returncode": %s}}\\n\' "$RC" > {out}/outcome.json',
            f"tail -n 20 {out}/ray_logs/raylet.err",
            "exit $RC",
        ]
    )


def launch_job(args: argparse.Namespace) -> int:
    """Stage the checkout and print or run the ``hf jobs run`` command (printed unless ``--execute``)."""
    stage = Path(args.stage_dir)
    count = stage_code(stage)
    run_id = args.run_id or uuid4().hex
    if args.probe_gpu:
        script = build_gpu_ray_probe_script(run_id, idle_s=args.idle_s)
        command = build_job_command([], code_dir=stage, job_timeout_s=args.job_timeout_s, flavor=args.flavor)
        command[-1] = script
        sys.stdout.write(f"staged {count} files in {stage}\n{shlex.join(command)}\n")
        if not args.execute:
            return 0
        return subprocess.run(["uvx", "--from", "huggingface_hub[cli]", *command], check=False).returncode
    if args.check_ray or args.check_actor:
        command_args = [
            f"{WORK_DIR}/infra/hf_runner.py",
            "check-ray",
            "--num-cpus",
            str(args.num_cpus),
            "--idle-s",
            str(args.idle_s),
            "--run-id",
            run_id,
            *(["--actor-config", args.config] if args.check_actor else []),
        ]
    else:
        command_args = run_command_args(args.config, args.phase, args.max_steps, args.timeout_s, run_id)
    command = build_job_command(command_args, code_dir=stage, job_timeout_s=args.job_timeout_s, flavor=args.flavor)
    sys.stdout.write(f"staged {count} files in {stage}\n{shlex.join(command)}\n")
    if not args.execute:
        return 0
    return subprocess.run(["uvx", "--from", "huggingface_hub[cli]", *command], check=False).returncode


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    node = sub.add_parser("node", help="run one arm on an already provisioned node, without submitting an HF Job")
    node.add_argument("--arm", choices=("base", "head"), required=True)
    node.add_argument("--live", action="store_true", help="start training and use partner services on this node")
    node.add_argument("--runs-dir", type=Path, default=Path("/tmp/halo-node-results"))

    stage = sub.add_parser("stage-code", help="pack the git-listed files, minus results, into a directory")
    stage.add_argument("dest")

    for name in ("run", "launch"):
        run = sub.add_parser(name)
        run.add_argument("--config", default="configs/opt_gemma_full_head.yaml")
        run.add_argument("--phase", default="")
        run.add_argument("--max-steps", type=int, default=0)
        run.add_argument("--timeout-s", type=int, default=DEFAULT_RUN_TIMEOUT_S)
        run.add_argument("--run-id", default="")
        if name == "run":
            run.add_argument("--code-dir", default=WORK_DIR)
            run.add_argument("--work-dir", default=WORK_DIR)
            run.add_argument("--runs-dir", default=RUNS_MOUNT)
            run.add_argument("--dry-run", action="store_true")
        else:
            run.add_argument("--stage-dir", default="/tmp/halo-code-stage")
            run.add_argument("--flavor", default=FLAVOR)
            run.add_argument("--job-timeout-s", type=int, default=DEFAULT_JOB_TIMEOUT_S, help="the Job limit")
            run.add_argument("--check-ray", action="store_true", help="launch the Ray registration check instead")
            run.add_argument(
                "--check-actor", action="store_true", help="launch the environment-actor spawn check instead"
            )
            run.add_argument("--probe-gpu", action="store_true", help="launch the build-free GPU Ray probe instead")
            run.add_argument("--num-cpus", type=int, default=184)
            run.add_argument("--idle-s", type=int, default=0)
            run.add_argument("--execute", action="store_true", help="run `hf jobs run` instead of printing it")

    check = sub.add_parser("check-ray", help="in the container: Ray head, idle wait, four torchrun ranks")
    check.add_argument("--num-cpus", type=int, default=184)
    check.add_argument("--idle-s", type=int, default=0)
    check.add_argument("--actor-config", default="", help="spawn real environment actors for this config")
    check.add_argument("--run-id", default="")
    check.add_argument("--work-dir", default=WORK_DIR)
    check.add_argument("--runs-dir", default=RUNS_MOUNT)
    return parser.parse_args(argv)


def node_setup(arm: str) -> str:
    """Print instructions only. Provisioning must be explicit on a disposable node."""
    bootstrap = "from infra.hf_runner import build_bootstrap_script; print(build_bootstrap_script('/tmp/halo-code', '/tmp/work'))"
    return "\n".join([
        f"# Start a fresh 8-H200 node with {IMAGE} and a clean Git checkout.",
        f"# If {mr.SGLANG_PYTHON} is missing, switch images before bootstrapping.",
        "set -eo pipefail",
        "python infra/hf_runner.py stage-code /tmp/halo-code",
        f'python -c "{bootstrap}" | bash',
        "cd /tmp/work",
        f"{mr.TRAINER_ENV}/bin/python infra/hf_runner.py node --arm {arm}",
    ])


def node_run(args: argparse.Namespace) -> int:
    """Use this checkout as-is. Planning only inspects local paths and variable names."""
    root = Path(__file__).resolve().parents[1]
    phase = f"opt_gemma_full_{args.arm}"
    config = root / "configs" / f"{phase}.yaml"
    required = [*REQUIRED_SECRETS, "WHITECIRCLE_ENVIRONMENT_ID"]
    binaries = [mr.SGLANG_PYTHON, *(f"{mr.TRAINER_ENV}/bin/{exe}" for exe in ("python", "torchrun", "ray"))]
    missing = [name for name in required if not os.environ.get(name, "").strip()]
    absent = [path for path in binaries if not os.access(path, os.X_OK)]
    if not args.live:
        sys.stdout.write(
            json.dumps(
                {
                    "arm": args.arm,
                    "config": str(config),
                    "max_steps": 3,
                    "gpus": 8,
                    "missing_env": missing,
                    "missing_executables": absent,
                    "image": IMAGE,
                    "provisioning": node_setup(args.arm).splitlines(),
                    "live": False,
                }
            )
            + "\n"
        )
        return 0
    if missing or absent:
        issues = ["Node prerequisites missing. No training started."]
        if missing:
            issues.append("Supply these variables through the node secret store: " + ", ".join(missing))
        if absent:
            issues.extend(["Missing executables: " + ", ".join(absent), node_setup(args.arm)])
        raise RuntimeError("\n".join(issues))
    command = [
        "run",
        "--code-dir",
        str(root),
        "--work-dir",
        str(root),
        "--runs-dir",
        str(args.runs_dir.resolve()),
        "--phase",
        phase,
        "--max-steps",
        "3",
        "--config",
        str(config),
    ]
    return run_job(parse_args(command))


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "node":
        return node_run(args)
    if args.command == "stage-code":
        sys.stdout.write(f"{stage_code(Path(args.dest))} files\n")
        return 0
    if args.command == "launch":
        return launch_job(args)
    if args.command == "check-ray":
        return check_ray(args)
    return run_job(args)


if __name__ == "__main__":
    raise SystemExit(main())
