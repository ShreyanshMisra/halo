"""Guarded Modal launcher enforcing hard timeouts, --max_steps, pre-flight probes, volume caches, and spend/zero-leak checks.

Every arm runs one stack in one container: SGLang on the first ``sglang_gpus`` GPUs, the benchmark's orchestrator and
its LoRA policy trainer on the next one, the trainer pushing merged weights to SGLang over loopback NCCL each step."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen
from uuid import uuid4

from halo_spec_gate.contracts import ADAPTER_DIR, SystemCostLedger
from halo_spec_gate.sandbox_counts import DEFAULT_COUNTS_PATH, SandboxCounts
from halo_spec_gate.telemetry.ledger import CostLedgerCollector, CostRates

try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]

try:
    from modal.exception import FunctionTimeoutError
except ImportError:

    class FunctionTimeoutError(Exception):  # type: ignore[no-redef]
        """Stands in where modal is not installed, so the wait below never matches a real timeout."""


try:
    from ruamel.yaml import YAML
    from ruamel.yaml.scalarstring import DoubleQuotedScalarString
except ImportError:
    YAML = None  # type: ignore[assignment,misc]
    DoubleQuotedScalarString = str  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)

APP_NAME = "halo-spec-gate-runner"
CACHE_VOLUME_NAME = "halo-spec-gate-cache"
VOLUME_MOUNT_PATH = "/mnt/halo"
TOTAL_BUDGET_HARD_STOP_USD = 185.0
MAX_CONTAINER_TIMEOUT_S = 5400
SGLANG_PORT = 30000
SGLANG_LOOPBACK = "127.0.0.1"

GPU_TYPES = ("H100", "H200", "B200", "B300")
SGLANG_IMAGE = "public.ecr.aws/whitecircle/halo:sglang-0.5.22-1.3.0"
# The trainer runs inside the SGLang image beside the engine; PEFT is pinned to Halo's lock.
TRAINER_PACKAGES = ("peft==0.22.0", "tensorboard==2.20.0")
# Keys that define the stack every arm must share; the objective and spec-gate knobs are what the arms vary.
SHARED_STACK_KEYS = (
    "model_name_or_path",
    "chat_template",
    "attn_implementation",
    "use_peft",
    "lora_r",
    "lora_alpha",
    "lora_target_modules",
    "dataset",
    "environment_type",
    "environment_kwargs",
    "rewards",
    "rollout_server_configs",
    "rollout_temperature",
    "learning_rate",
    "lr_scheduler_type",
    "seed",
)
SHARED_SPEC_GATE_KEYS = (
    "sandbox_backend",
    "sandbox",
    "task_splits",
    "gpu_type",
    "trainer_gpus",
    "sglang_gpus",
    "sglang_server_flags",
    "hard_policies",
    "soft_policies",
    "wc_events_per_s",
    "sandbox_ttl_s",
    "gate_grace_timeout_ms",
    "max_gate_ms",
)

CACHE_SUBDIRS = (
    "hf",
    "hf/datasets",
    "triton_cache",
    "torchinductor_cache",
    "tmp",
    "checkpoints",
    "results",
    "adapters",
)


def mirror_adapter(artifact_dir: Path, arm_name: str, run_id: str) -> Path | None:
    """Copy the run's saved adapter to ``adapters/<arm>/<run_id>`` on the volume; ``None`` when the run saved none."""
    source = artifact_dir / ADAPTER_DIR
    if not source.is_dir():
        return None
    target = Path(VOLUME_MOUNT_PATH) / "adapters" / arm_name / run_id
    shutil.copytree(source, target, dirs_exist_ok=True)
    for checkpoint in artifact_dir.glob(f"{ADAPTER_DIR}_step_*"):
        shutil.copytree(checkpoint, target / checkpoint.name, dirs_exist_ok=True)
    return target


@dataclass(frozen=True)
class PhaseBudgetPolicy:
    """Credit budget and hard timeout/step caps per phase from CREDIT_BUDGET_RUNBOOK.md."""

    phase: str
    budget_cap_usd: float
    max_timeout_s: int
    max_steps_cap: int


PHASE_POLICIES: dict[str, PhaseBudgetPolicy] = {
    "phase1_smoke": PhaseBudgetPolicy("phase1_smoke", budget_cap_usd=20.0, max_timeout_s=25 * 60, max_steps_cap=5),
    "arm0_baseline": PhaseBudgetPolicy("arm0_baseline", budget_cap_usd=35.0, max_timeout_s=90 * 60, max_steps_cap=40),
    "arm1_naive_abort": PhaseBudgetPolicy(
        "arm1_naive_abort", budget_cap_usd=25.0, max_timeout_s=75 * 60, max_steps_cap=40
    ),
    "arm2_localized_dapo": PhaseBudgetPolicy(
        "arm2_localized_dapo", budget_cap_usd=25.0, max_timeout_s=75 * 60, max_steps_cap=40
    ),
    "arm3_full_spec_fork": PhaseBudgetPolicy(
        "arm3_full_spec_fork", budget_cap_usd=40.0, max_timeout_s=90 * 60, max_steps_cap=50
    ),
    "phase4_rerun": PhaseBudgetPolicy("phase4_rerun", budget_cap_usd=35.0, max_timeout_s=90 * 60, max_steps_cap=40),
    "emergency": PhaseBudgetPolicy("emergency", budget_cap_usd=20.0, max_timeout_s=20 * 60, max_steps_cap=5),
    "opt_gemma_full_base": PhaseBudgetPolicy(
        "opt_gemma_full_base", budget_cap_usd=75.0, max_timeout_s=60 * 60, max_steps_cap=30
    ),
    "opt_gemma_full_head": PhaseBudgetPolicy(
        "opt_gemma_full_head", budget_cap_usd=75.0, max_timeout_s=60 * 60, max_steps_cap=30
    ),
}

BENCHMARK_LAUNCHER = "benchmark"
TRAINER_LAUNCHER = "halo_trainer"
SGLANG_PYTHON = "/opt/sglang/bin/python"
TRAINER_ENV = "/opt/trainer"
TRAINER_SOURCE = "/opt/trainer-src"
# Halo's locked stack (torch 2.11, transformers 5.24) cannot share the engine's interpreter (torch 2.14, transformers
# 5.19), so the trainer gets an environment of its own beside it: uv from a separate target, the lock as written,
# and the extras the run imports. Checking both environments at build time fails an import error at $0.
TRAINER_BUILD_COMMANDS = (
    f"{SGLANG_PYTHON} -m pip install --no-cache-dir --target /opt/uv 'uv==0.10.12'",
    f"cd {TRAINER_SOURCE} && UV_PROJECT_ENVIRONMENT={TRAINER_ENV} UV_LINK_MODE=copy UV_CACHE_DIR=/tmp/uv_cache "
    f"/opt/uv/bin/uv sync --frozen --no-install-project --no-dev --extra whitecircle --extra modal "
    f"--python {SGLANG_PYTHON} && UV_CACHE_DIR=/tmp/uv_cache /opt/uv/bin/uv pip install "
    f"--python {TRAINER_ENV}/bin/python 'tensorboard==2.20.0' && rm -rf /tmp/uv_cache",
)
# The engine's interpreter takes the runner's packages without a resolve: pip would follow torch's metadata pin and
# downgrade the image's NCCL, and the trainer and the engine must share one NCCL for the weight-sync group.
_ENGINE_PINNED = (
    "torch|torchvision|torchaudio|transformers|tokenizers|numpy|safetensors|huggingface-hub|accelerate|datasets|"
    "triton|pydantic|pandas|pyarrow|requests|httpx|httpx2|httpcore2|aiohttp|anyio"
)
_ENGINE_PACKAGES = ("whitehalo==1.3.0", "ruamel.yaml>=0.19.1", "PyYAML==6.0.3", "modal==1.7.0", *TRAINER_PACKAGES)
_ENGINE_NEW_PACKAGES = (
    "import json; [print(i['metadata']['name'] + '==' + i['metadata']['version']) "
    "for i in json.load(open('/tmp/engine-report.json'))['install'] "
    "if not i['metadata']['name'].lower().startswith(('nvidia', 'torch', 'triton'))]"
)
ENGINE_INSTALL_COMMANDS = (
    f"{SGLANG_PYTHON} -m pip list --format=freeze | grep -iE '^({_ENGINE_PINNED})==' > /tmp/engine-pins.txt",
    f"{SGLANG_PYTHON} -m pip install --dry-run --quiet --report /tmp/engine-report.json -c /tmp/engine-pins.txt "
    + " ".join(f"'{package}'" for package in _ENGINE_PACKAGES),
    f'{SGLANG_PYTHON} -c "{_ENGINE_NEW_PACKAGES}" > /tmp/engine-install.txt',
    f"{SGLANG_PYTHON} -m pip install --no-cache-dir --no-deps -r /tmp/engine-install.txt",
)
_NCCL_PROBE = (
    "import importlib.metadata as m, torch; print(m.version('nvidia-nccl-cu13'), "
    "'.'.join(map(str, torch.cuda.nccl.version())) if torch.cuda.is_available() else 'runtime-unchecked-on-cpu')"
)
# Fails the image build when the engine's NCCL wheel differs from the trainer's: the weight sync would hang on it.
NCCL_PARITY_COMMAND = (
    f'a=$({SGLANG_PYTHON} -c "{_NCCL_PROBE}") && b=$({TRAINER_ENV}/bin/python -c "{_NCCL_PROBE}") && '
    'echo "nccl: sglang [$a] trainer [$b]" && test -n "$a" && test "${a%% *}" = "${b%% *}"'
)
IMAGE_VERIFY_COMMANDS = (
    NCCL_PARITY_COMMAND,
    f"{SGLANG_PYTHON} -c \"import torch, sglang; print('ok: sglang', sglang.__version__, 'torch', torch.__version__)\"",
    f'cd /workspace && PYTHONPATH=/workspace {TRAINER_ENV}/bin/python -c "import torch, transformers, tensorboard, '
    "whitecircle, modal, halo; from halo.environments.episodes.messages import StepOutcome, Trajectory; "
    "import halo_spec_gate.adapters.halo_hook; print('ok: trainer', transformers.__version__, halo.__file__)\"",
)
SGLANG_GROUP_PORT = 51216
RAY_HEAD_ADDRESS = "127.0.0.1:6379"
# On the container's local disk: Ray's sockets cannot live on the cache volume that TMPDIR points at.
RAY_TEMP_DIR = "/tmp/ray"
RAY_ENV = {"RAY_raylet_start_wait_time_s": "120", "RAY_USAGE_STATS_ENABLED": "0"}
RAY_HEAD_WAIT_S = 120.0
# A server line naming a failed weight push: the trainer would otherwise wait out the NCCL watchdog in its broadcast.
WEIGHT_SYNC_FAILURE_MARKERS = ("Failed to receive weights", "ncclInternalError")
WEIGHT_SYNC_FAILED_RETURNCODE = 75
# The run's own budget ends this long before the container's, so a timed-out run still commits and returns.
RESULT_MARGIN_S = 60
TRAINER_NCCL_TIMEOUT_MINUTES = "60"
TRAINER_METRICS_CONFIG_GLOB = "opt_gemma_full_*.yaml"


@dataclass(frozen=True)
class ArmRunSpec:
    """Validated run parameters parsed directly from a YAML file under configs/."""

    config_path: Path
    arm_name: str
    phase: str
    max_steps: int
    timeout_s: int
    trainer_gpus: int
    sglang_gpus: int
    gpu_type: str
    sandbox_backend: str
    model_name_or_path: str
    chat_template: str
    sglang_server_flags: tuple[str, ...]
    rates: CostRates
    raw_config: dict[str, Any]
    spec_gate_config: dict[str, Any]
    launcher: str = BENCHMARK_LAUNCHER
    sglang_servers: int = 1

    @property
    def server_urls(self) -> list[str]:
        return [f"http://{SGLANG_LOOPBACK}:{SGLANG_PORT + index}" for index in range(self.sglang_servers)]


def load_yaml_mapping(path: str | Path) -> dict[str, Any]:
    """Load a YAML config mapping using ruamel.yaml (or PyYAML fallback when installed)."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    text = cfg_path.read_text(encoding="utf-8")
    if YAML is not None:
        loaded = YAML(typ="safe").load(text)
    else:
        try:
            import yaml  # noqa: PLC0415 — optional fallback when ruamel.yaml is absent outside the Halo image
        except ImportError as exc:
            raise RuntimeError(
                "YAML parser unavailable: install ruamel.yaml or run inside the Halo Docker/Modal image."
            ) from exc
        loaded = yaml.safe_load(text)
    if not isinstance(loaded, Mapping):
        raise ValueError(f"Config {cfg_path} must be a YAML mapping, got {type(loaded).__name__}.")
    return dict(loaded)


# Words YAML 1.1 reads as booleans: PyYAML turns an unquoted ``no`` into False, which ruamel (YAML 1.2) writes plain.
_YAML_1_1_BOOLEAN_WORDS = frozenset({"y", "n", "yes", "no", "on", "off", "true", "false"})


def quote_yaml_1_1_ambiguous(node: Any) -> Any:
    """``node`` with every string a YAML 1.1 reader would take for a boolean made a quoted scalar."""
    if isinstance(node, Mapping):
        return {key: quote_yaml_1_1_ambiguous(value) for key, value in node.items()}
    if isinstance(node, list | tuple):
        return [quote_yaml_1_1_ambiguous(item) for item in node]
    if isinstance(node, str) and node.lower() in _YAML_1_1_BOOLEAN_WORDS:
        return DoubleQuotedScalarString(node)
    return node


def dump_yaml_mapping(data: Mapping[str, Any], path: str | Path) -> Path:
    """Write a YAML mapping to disk for clean runtime consumption. A string that YAML 1.1 reads as a boolean is
    quoted, since the runtime config is read back with PyYAML."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if YAML is not None:
        yaml_writer = YAML()
        yaml_writer.default_flow_style = False
        with out_path.open("w", encoding="utf-8") as fh:
            yaml_writer.dump(quote_yaml_1_1_ambiguous(dict(data)), fh)
        return out_path
    try:
        import yaml  # noqa: PLC0415 — optional fallback when ruamel.yaml is absent outside the Halo image
    except ImportError as exc:
        raise RuntimeError("YAML writer unavailable: install ruamel.yaml or run inside the Halo image.") from exc
    out_path.write_text(yaml.safe_dump(dict(data), sort_keys=False), encoding="utf-8")
    return out_path


def _trainer_launcher_errors(raw: Mapping[str, Any], spec_gate: Mapping[str, Any]) -> list[str]:
    """The topology a Halo-trainer run needs: data-parallel ranks, equal SGLang servers and the TensorBoard events a
    reference measurement reads."""
    errors = []
    trainer_gpus, sglang_gpus = int(spec_gate.get("trainer_gpus", 0)), int(spec_gate.get("sglang_gpus", 0))
    servers = int(spec_gate.get("sglang_servers", 0))
    if trainer_gpus < 1:
        errors.append(f"spec_gate.trainer_gpus must be at least 1, got {spec_gate.get('trainer_gpus')!r}.")
    if servers < 1 or sglang_gpus % max(servers, 1):
        errors.append(f"spec_gate.sglang_gpus={sglang_gpus} must split evenly over sglang_servers={servers}.")
    if len(raw.get("rollout_server_configs") or ()) != servers:
        errors.append(f"rollout_server_configs must list the {servers} servers spec_gate.sglang_servers starts.")
    if "tensorboard" not in (raw.get("report_to") or ()):
        errors.append("report_to must include tensorboard: the reference measurement reads its events.")
    return errors


def validate_arm_config(raw: Mapping[str, Any], *, config_path: Path) -> None:
    """Enforce Gemma 4 + White Circle + SpecGate invariants before allocating any GPU."""
    errors: list[str] = []

    if raw.get("use_chunked_grpo_logprobs") is not True:
        errors.append("use_chunked_grpo_logprobs must be true for Gemma 4 26B-A4B (262k vocab).")
    if raw.get("fp32_non_ep_params") is True:
        errors.append("fp32_non_ep_params must not be true on Gemma 4 (refused at model load).")
    if raw.get("padding_free") is True:
        errors.append("padding_free must not be true on Gemma 4 (refused at collator selection).")

    rewards = raw.get("rewards")
    spec_gate_block = raw.get("spec_gate")
    trainer_launch = isinstance(spec_gate_block, Mapping) and spec_gate_block.get("launcher") == TRAINER_LAUNCHER
    if not isinstance(rewards, list) or not any(
        isinstance(term, Mapping)
        and term.get("source") == "whitecircle"
        and (trainer_launch or term.get("view") == "full")
        for term in rewards
    ):
        errors.append("rewards must include a 'source: whitecircle' term (with 'view: full' on the LoRA arms).")

    spec_gate = raw.get("spec_gate")
    if not isinstance(spec_gate, Mapping):
        errors.append("Config must declare a 'spec_gate' mapping.")
    else:
        arm_name = str(spec_gate.get("arm_name", ""))
        if arm_name == "arm0_baseline" and spec_gate.get("enabled") is not False:
            errors.append("arm0_baseline must set spec_gate.enabled: false.")
        adv_norm = spec_gate.get("advantage_norm")
        if adv_norm not in ("centered", "std"):
            errors.append(f"spec_gate.advantage_norm must be 'centered' or 'std', got {adv_norm!r}.")
        max_fork_depth = int(spec_gate.get("max_fork_depth", 0))
        if max_fork_depth > 1:
            errors.append(
                f"spec_gate.max_fork_depth={max_fork_depth} exceeds live Halo default 1 (integer loss_mask)."
            )
        gpu_type = str(spec_gate.get("gpu_type", ""))
        if gpu_type not in GPU_TYPES:
            errors.append(f"spec_gate.gpu_type={gpu_type!r} must be one of {GPU_TYPES}.")
        if spec_gate.get("launcher", BENCHMARK_LAUNCHER) == TRAINER_LAUNCHER:
            errors.extend(_trainer_launcher_errors(raw, spec_gate))
        elif int(spec_gate.get("trainer_gpus", 0)) != 1:
            errors.append(
                f"spec_gate.trainer_gpus must be 1 (one-GPU LoRA trainer), got {spec_gate.get('trainer_gpus')!r}."
            )
        if int(spec_gate.get("sglang_gpus", 0)) < 1:
            errors.append(f"spec_gate.sglang_gpus must be at least 1, got {spec_gate.get('sglang_gpus')!r}.")

    if errors:
        joined = "\n  - ".join(errors)
        raise ValueError(f"Config validation failed for {config_path}:\n  - {joined}")


def verify_shared_stack(spec: ArmRunSpec) -> None:
    """Raise unless every ``arm*.yaml`` beside ``spec``'s config agrees with it on the shared stack (model, LoRA,
    dataset, rewards, sandbox backend, GPU topology), so the arms differ only in what the ablation varies."""
    mismatches = []
    siblings = TRAINER_METRICS_CONFIG_GLOB if spec.launcher == TRAINER_LAUNCHER else "arm*.yaml"
    for other_path in sorted(spec.config_path.parent.glob(siblings)):
        if other_path.resolve() == spec.config_path.resolve():
            continue
        other = load_yaml_mapping(other_path)
        other_sg = other.get("spec_gate") or {}
        for key in SHARED_STACK_KEYS:
            if spec.raw_config.get(key) != other.get(key):
                mismatches.append(f"{key}: {spec.raw_config.get(key)!r} here, {other.get(key)!r} in {other_path.name}")
        for key in SHARED_SPEC_GATE_KEYS:
            if spec.spec_gate_config.get(key) != other_sg.get(key):
                mismatches.append(
                    f"spec_gate.{key}: {spec.spec_gate_config.get(key)!r} here, {other_sg.get(key)!r} in {other_path.name}"
                )
    if mismatches:
        joined = "\n  - ".join(mismatches)
        raise ValueError(f"{spec.config_path} does not share the arms' stack:\n  - {joined}")


def read_recorded_spend_usd(summary_path: str | Path = "results/summary.json") -> float:
    """Read cumulative spend from an existing results/summary.json if present."""
    path = Path(summary_path)
    if not path.is_file():
        return 0.0
    data = json.loads(path.read_text(encoding="utf-8"))
    arms = data.get("arms", {})
    if not isinstance(arms, Mapping):
        return 0.0
    return float(sum(float(arm.get("total_cost_usd", 0.0)) for arm in arms.values() if isinstance(arm, Mapping)))


def build_arm_run_spec(
    config_path: str | Path,
    *,
    phase: str | None = None,
    max_steps: int | None = None,
    timeout_s: int | None = None,
    recorded_spend_usd: float = 0.0,
    approve_emergency_reserve: bool = False,
) -> ArmRunSpec:
    """Parse a config YAML and enforce phase budget, timeout, and --max_steps guardrails."""
    cfg_path = Path(config_path)
    raw = load_yaml_mapping(cfg_path)
    validate_arm_config(raw, config_path=cfg_path)

    sg = dict(raw["spec_gate"])
    arm_name = str(sg["arm_name"])
    resolved_phase = phase or arm_name
    if resolved_phase not in PHASE_POLICIES:
        raise ValueError(f"Unknown phase {resolved_phase!r}; expected one of {sorted(PHASE_POLICIES)}.")
    policy = PHASE_POLICIES[resolved_phase]

    resolved_steps = int(raw["max_steps"]) if max_steps is None else int(max_steps)
    if resolved_steps <= 0:
        raise ValueError(f"Mandatory --max_steps must be positive, got {resolved_steps}.")
    if resolved_steps > policy.max_steps_cap:
        raise ValueError(
            f"--max_steps={resolved_steps} exceeds phase {resolved_phase!r} cap ({policy.max_steps_cap})."
        )

    resolved_timeout = policy.max_timeout_s if timeout_s is None else int(timeout_s)
    if resolved_timeout <= 0:
        raise ValueError(f"Mandatory hard timeout_s must be positive, got {resolved_timeout}.")
    if resolved_timeout > policy.max_timeout_s:
        raise ValueError(
            f"timeout_s={resolved_timeout}s exceeds phase {resolved_phase!r} cap ({policy.max_timeout_s}s)."
        )

    rates = CostRates.from_config(sg)
    worst_case_gpu_usd = rates.gpu_cost_usd(float(resolved_timeout))
    if worst_case_gpu_usd > policy.budget_cap_usd * 1.15:
        logger.warning(
            "Worst-case full-timeout GPU spend ($%.2f) exceeds phase %s cap ($%.2f); "
            "stop job early once max_steps=%d finishes.",
            worst_case_gpu_usd,
            resolved_phase,
            policy.budget_cap_usd,
            resolved_steps,
        )

    if not approve_emergency_reserve and recorded_spend_usd >= TOTAL_BUDGET_HARD_STOP_USD:
        raise RuntimeError(
            f"Cumulative recorded spend ${recorded_spend_usd:.2f} reached hard stop "
            f"${TOTAL_BUDGET_HARD_STOP_USD:.2f}; pass --approve-emergency-reserve to continue."
        )

    return ArmRunSpec(
        config_path=cfg_path,
        arm_name=arm_name,
        phase=resolved_phase,
        max_steps=resolved_steps,
        timeout_s=resolved_timeout,
        trainer_gpus=int(sg["trainer_gpus"]),
        sglang_gpus=int(sg["sglang_gpus"]),
        gpu_type=str(sg["gpu_type"]),
        sandbox_backend=str(sg.get("sandbox_backend", "baseten")),
        model_name_or_path=str(raw["model_name_or_path"]),
        chat_template=str(raw["chat_template"]),
        sglang_server_flags=tuple(str(flag) for flag in sg.get("sglang_server_flags", ())),
        rates=rates,
        raw_config=raw,
        spec_gate_config=sg,
        launcher=str(sg.get("launcher", BENCHMARK_LAUNCHER)),
        sglang_servers=int(sg.get("sglang_servers", 1)),
    )


def prepare_runtime_config(
    spec: ArmRunSpec,
    out_path: str | Path,
    *,
    output_dir: str,
    sglang_url: str | None = None,
    whitecircle_env_id: str | None = None,
    server_urls: Sequence[str] | None = None,
) -> Path:
    """Materialize a runtime YAML with explicit output_dir, optional server URL, and White Circle env ID. The
    ``spec_gate`` block stays: the live stack reads every arm's sandbox and policies from it."""
    cfg = dict(spec.raw_config)
    cfg["max_steps"] = spec.max_steps
    cfg["output_dir"] = output_dir

    if spec.launcher == TRAINER_LAUNCHER:
        cfg["ray_address"] = RAY_HEAD_ADDRESS
    if server_urls:
        cfg["rollout_server_configs"] = [
            {"url": url, "group_port": SGLANG_GROUP_PORT + index} for index, url in enumerate(server_urls)
        ]
    elif sglang_url:
        servers = list(cfg.get("rollout_server_configs") or [{"url": sglang_url, "group_port": SGLANG_GROUP_PORT}])
        servers[0] = {**servers[0], "url": sglang_url}
        cfg["rollout_server_configs"] = servers

    if whitecircle_env_id:
        updated_rewards = []
        for term in cfg.get("rewards", []):
            if isinstance(term, Mapping) and term.get("source") == "whitecircle":
                updated_rewards.append({**term, "environment_id": whitecircle_env_id})
            else:
                updated_rewards.append(term)
        cfg["rewards"] = updated_rewards

    return dump_yaml_mapping(cfg, out_path)


def build_launch_command(
    spec: ArmRunSpec,
    *,
    artifact_dir: Path | None = None,
    synthetic_advantage_probe: bool = False,
    adapter_save_every: int = 0,
) -> list[str]:
    """The one benchmark command every arm runs; the arm picks only the orchestrator knobs and the objective."""
    return [
        "python3",
        "-m",
        "scripts.run_benchmark",
        "--mode",
        "live",
        "--arms",
        spec.arm_name,
        "--max-steps",
        str(spec.max_steps),
        "--eval-prompts",
        "2" if spec.phase == "phase1_smoke" else "8",
        "--gpus",
        str(spec.sglang_gpus + spec.trainer_gpus),
        "--gpu-usd-per-hour",
        str(spec.rates.gpu_hourly_usd),
        "--live-stack",
        "halo_spec_gate.adapters.live_stack:build_live_stack",
        *(["--out-dir", str(artifact_dir), "--lovable-dir", str(artifact_dir)] if artifact_dir else []),
        *(["--phase1-smoke"] if spec.phase == "phase1_smoke" else []),
        *(["--synthetic-advantage-probe"] if synthetic_advantage_probe else []),
        *(["--adapter-save-every", str(adapter_save_every)] if adapter_save_every > 0 else []),
    ]


def build_sglang_command(spec: ArmRunSpec, *, host: str = "0.0.0.0", port: int = SGLANG_PORT) -> list[str]:
    """Construct the SGLang launch command purely from YAML-derived model, template, and flags."""
    return [
        SGLANG_PYTHON,
        "-m",
        "sglang.launch_server",
        "--model-path",
        spec.model_name_or_path,
        "--host",
        host,
        "--port",
        str(port),
        "--tp-size",
        str(spec.sglang_gpus // spec.sglang_servers),
        "--chat-template",
        spec.chat_template,
        *spec.sglang_server_flags,
    ]


@dataclass(frozen=True)
class SglangServerPlan:
    """One rollout server: its port and the GPUs it spans, taken after the trainer's."""

    port: int
    gpus: tuple[int, ...]


def plan_sglang_servers(spec: ArmRunSpec) -> list[SglangServerPlan]:
    width = spec.sglang_gpus // spec.sglang_servers
    return [
        SglangServerPlan(
            SGLANG_PORT + index,
            tuple(range(spec.trainer_gpus + index * width, spec.trainer_gpus + (index + 1) * width)),
        )
        for index in range(spec.sglang_servers)
    ]


def available_cpus() -> int:
    """The CPUs this process may run on, which a container can hold below the host's count."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def build_ray_head_command(num_cpus: int) -> list[str]:
    """One Ray head the trainer's ranks all join, instead of a local cluster per rank starting together."""
    port = RAY_HEAD_ADDRESS.rpartition(":")[2]
    return [
        f"{TRAINER_ENV}/bin/ray",
        "start",
        "--head",
        f"--port={port}",
        "--disable-usage-stats",
        "--include-dashboard=false",
        f"--num-cpus={num_cpus}",
        "--object-store-memory=4294967296",
        f"--temp-dir={RAY_TEMP_DIR}",
    ]


def build_ray_status_command() -> list[str]:
    return [f"{TRAINER_ENV}/bin/ray", "status", f"--address={RAY_HEAD_ADDRESS}"]


def build_ray_stop_command() -> list[str]:
    return [f"{TRAINER_ENV}/bin/ray", "stop", "--force"]


def start_ray_head(env: Mapping[str, str], log_path: Path, num_cpus: int | None = None) -> None:
    """Start the head (with ``num_cpus``, by default the CPUs this process may run on) and wait until ``ray status``
    reaches it; raises when it does not come up in time."""
    with log_path.open("w") as log:
        subprocess.run(
            build_ray_head_command(num_cpus or available_cpus()),
            check=True,
            env=dict(env),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    deadline = time.monotonic() + RAY_HEAD_WAIT_S
    while subprocess.run(build_ray_status_command(), env=dict(env), capture_output=True).returncode != 0:
        if time.monotonic() > deadline:
            raise TimeoutError(f"The Ray head at {RAY_HEAD_ADDRESS} did not answer within {RAY_HEAD_WAIT_S:.0f}s.")
        time.sleep(2)


class ServerLogWatch:
    """Copies each followed stream to ``sink`` and keeps the first line carrying a weight-sync failure marker."""

    def __init__(self, sink: Any = None, markers: Sequence[str] = WEIGHT_SYNC_FAILURE_MARKERS):
        self.failure: str | None = None
        self._sink = sink if sink is not None else sys.stdout
        self._markers = tuple(markers)

    def follow(self, stream: Any) -> threading.Thread:
        def copy() -> None:
            for line in stream:
                self._sink.write(line)
                if self.failure is None and any(marker in line for marker in self._markers):
                    self.failure = line.strip()

        thread = threading.Thread(target=copy, daemon=True)
        thread.start()
        return thread


def run_trainer(
    command: Sequence[str],
    *,
    env: Mapping[str, str],
    log_path: Path,
    deadline: float,
    watch: ServerLogWatch,
    poll_s: float = 2.0,
) -> tuple[int, str | None]:
    """The trainer's return code and why it was stopped: its own exit, the deadline (124) or a server's failed weight
    sync (``WEIGHT_SYNC_FAILED_RETURNCODE``), either of which kills its process group."""
    with log_path.open("w") as log:
        process = subprocess.Popen(
            list(command), env=dict(env), stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        while True:
            try:
                return process.wait(timeout=poll_s), None
            except subprocess.TimeoutExpired:
                pass
            if watch.failure is not None:
                code, reason = WEIGHT_SYNC_FAILED_RETURNCODE, f"weight sync failed: {watch.failure}"
            elif time.monotonic() >= deadline:
                code, reason = 124, "the trainer exceeded its remaining run time"
            else:
                continue
            _terminate_sglang(process)
            return code, reason


def build_trainer_command(spec: ArmRunSpec, runtime_config_path: str | Path) -> list[str]:
    """Halo's environmental trainer through the spec-gate hook, one data-parallel rank per trainer GPU."""
    return [
        f"{TRAINER_ENV}/bin/torchrun",
        f"--nproc_per_node={spec.trainer_gpus}",
        "-m",
        "halo_spec_gate.adapters.halo_hook",
        str(runtime_config_path),
    ]


def wait_for_sglang(url: str, deadline: float, process: subprocess.Popen | None = None) -> None:
    """Wait for a successful generation health check within the launch deadline."""
    last_error = None
    while (remaining := deadline - time.monotonic()) > 0:
        if process is not None and (status := process.poll()) is not None:
            raise RuntimeError(f"SGLang exited with status {status} before /health became ready.")
        try:
            with urlopen(f"{url.rstrip('/')}/health", timeout=min(5, remaining)) as response:
                if response.status == 200:
                    return
        except (URLError, TimeoutError, ConnectionError) as error:
            last_error = error
        time.sleep(min(1, max(0, deadline - time.monotonic())))
    raise TimeoutError(f"SGLang /health did not become ready at {url} before the launch deadline.") from last_error


def _terminate_sglang(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def check_required_env_vars(sandbox_backend: str, *, environ: Mapping[str, str] | None = None) -> list[str]:
    """Return missing required API keys for the pre-flight zero-waste health probe."""
    env = os.environ if environ is None else environ
    required = ["WHITECIRCLE_API_KEY", "HF_TOKEN"]
    if sandbox_backend == "baseten":
        required.append("BASETEN_API_KEY")
    return [name for name in required if not env.get(name, "").strip()]


def run_preflight_checks(
    spec: ArmRunSpec,
    *,
    environ: Mapping[str, str] | None = None,
    probe_whitecircle_api: bool = True,
) -> dict[str, Any]:
    """Verify API keys, White Circle policy attachment, image tags, and config safety before GPU allocation."""
    env = os.environ if environ is None else environ
    missing = check_required_env_vars(spec.sandbox_backend, environ=env)
    if missing:
        raise RuntimeError(f"Pre-flight health probe failed; missing env var(s): {missing}")

    wc_status = "skipped"
    if probe_whitecircle_api:
        try:
            import whitecircle  # noqa: PLC0415 — optional SDK outside Halo image
        except ImportError as exc:
            raise RuntimeError(
                "Pre-flight White Circle probe requires the 'whitecircle' SDK installed in the probe image."
            ) from exc

        api_key = env["WHITECIRCLE_API_KEY"].strip()
        wc_env_id = env.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip()
        with whitecircle.WhiteCircle(api_key=api_key) as client:
            policies = list(client.policies.list())
            if not policies:
                raise RuntimeError("Pre-flight probe found 0 White Circle policies; run create-whitecircle-policies.")
            if wc_env_id:
                conditions = list(client.conditions.list())
                attached = any(wc_env_id in getattr(cond, "environment_ids", ()) for cond in conditions)
                if not attached:
                    raise RuntimeError(
                        f"Pre-flight probe: no White Circle condition attaches environment_id={wc_env_id!r}."
                    )
        wc_status = "ok"

    return {
        "arm_name": spec.arm_name,
        "phase": spec.phase,
        "gpu_type": spec.gpu_type,
        "image": SGLANG_IMAGE,
        "max_steps": spec.max_steps,
        "timeout_s": spec.timeout_s,
        "whitecircle_probe": wc_status,
    }


def format_post_job_report(
    *,
    arm_name: str,
    elapsed_s: float,
    rates: CostRates,
    leaked_sandboxes: int | None,
    ledger_path: Path,
    api_calls: int = 0,
    sandbox_container_s: float = 0.0,
) -> str:
    """Format the exact post-job estimated dollar spend and zero-leak verification report."""
    gpu_spend = rates.gpu_cost_usd(elapsed_s)
    sandbox_spend = rates.sandbox_cost_usd(sandbox_container_s)
    wc_spend = rates.whitecircle_cost_usd(api_calls)
    total_spend = gpu_spend + sandbox_spend + wc_spend
    return (
        f"[HaloSpecGate Post-Job Report] arm={arm_name} elapsed_s={elapsed_s:.2f} "
        f"gpu_rate_per_s={rates.gpu_hourly_usd / 3600.0:.6f} "
        f"est_gpu_usd=${gpu_spend:.4f} est_sandbox_usd=${sandbox_spend:.4f} "
        f"est_wc_usd=${wc_spend:.4f} est_total_usd=${total_spend:.4f} "
        f"leaked_sandboxes={leaked_sandboxes} ledger={ledger_path}\n"
    )


def _container_env(gpu_type: str) -> dict[str, str]:
    return {
        "PYTHONPATH": "/workspace",
        "HALO_IN_CONTAINER": "1",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": f"{VOLUME_MOUNT_PATH}/hf",
        "HF_DATASETS_CACHE": f"{VOLUME_MOUNT_PATH}/hf/datasets",
        "TRITON_CACHE_DIR": f"{VOLUME_MOUNT_PATH}/triton_cache",
        "TORCHINDUCTOR_CACHE_DIR": f"{VOLUME_MOUNT_PATH}/torchinductor_cache",
        "TMPDIR": f"{VOLUME_MOUNT_PATH}/tmp",
        "HALO_DATA_ROOT": VOLUME_MOUNT_PATH,
        "HALO_GPU_TYPE": gpu_type,
        "NCCL_CUMEM_ENABLE": "1",
        **RAY_ENV,
    }


def _ensure_volume_dirs() -> None:
    root = Path(VOLUME_MOUNT_PATH)
    for subdir in CACHE_SUBDIRS:
        (root / subdir).mkdir(parents=True, exist_ok=True)


def _default_modal_hardware() -> tuple[str, int]:
    """Read fallback GPU type and count (SGLang plus trainer) from the Arm 3 config for the Modal decorator."""
    default_cfg = Path("configs/arm3_full_spec_fork.yaml")
    if default_cfg.is_file() and YAML is not None:
        raw = load_yaml_mapping(default_cfg)
        sg = raw.get("spec_gate", {})
        if isinstance(sg, Mapping) and sg.get("gpu_type") in GPU_TYPES:
            return str(sg["gpu_type"]), int(sg.get("sglang_gpus", 1)) + int(sg.get("trainer_gpus", 1))
    return "H200", 2


def _build_modal_app():
    if modal is None:
        return None, None, None, None, ("H200", 2)

    default_gpu_type, default_gpu_count = _default_modal_hardware()
    cache_volume = modal.Volume.from_name(CACHE_VOLUME_NAME, create_if_missing=True, version=2)
    secrets = [
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("whitecircle-secret"),
        modal.Secret.from_name("baseten-secret"),
    ]
    probe_image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("ruamel.yaml>=0.19.1", "whitecircle>=0.1.0,<0.3.0")
        .add_local_python_source("halo_spec_gate")
        .add_local_dir("configs", "/workspace/configs")
    )
    run_image = (
        modal.Image.from_registry(SGLANG_IMAGE)
        .entrypoint([])
        .run_commands(*ENGINE_INSTALL_COMMANDS)
        # The trainer environment depends on the lock alone, so a code edit rebuilds only the layers below it.
        .add_local_file("pyproject.toml", f"{TRAINER_SOURCE}/pyproject.toml", copy=True)
        .add_local_file("uv.lock", f"{TRAINER_SOURCE}/uv.lock", copy=True)
        .run_commands(*TRAINER_BUILD_COMMANDS)
        .add_local_dir("halo", "/workspace/halo", copy=True)
        .add_local_dir("halo_spec_gate", "/workspace/halo_spec_gate", copy=True)
        .add_local_dir("scripts", "/workspace/scripts", copy=True)
        .run_commands(*IMAGE_VERIFY_COMMANDS)
        .env(_container_env(default_gpu_type))
        .add_local_python_source("halo_spec_gate")
        .add_local_dir("configs", "/workspace/configs")
        .add_local_dir("data", "/workspace/data")
        .add_local_dir("jinja-templates", "/workspace/jinja-templates")
    )
    app = modal.App(APP_NAME)
    return app, cache_volume, secrets, (probe_image, run_image), (default_gpu_type, default_gpu_count)


_APP, _VOLUME, _SECRETS, _IMAGES, (_DEFAULT_GPU_TYPE, _DEFAULT_GPU_COUNT) = _build_modal_app()


def _local_key_secrets(names: Sequence[str]) -> list[Any]:
    """A Modal secret carrying the named keys set in this shell (``.env``), listed after the stored secrets so a
    stale or renamed stored key cannot shadow them."""
    values = {name: os.environ[name] for name in names if os.environ.get(name)}
    return [modal.Secret.from_dict(values)] if values else []


def _arm_ledger(spec: ArmRunSpec, summary_path: Path, elapsed_s: float) -> tuple[SystemCostLedger, dict[str, Any]]:
    """The run's ledger and outcome fields from the benchmark's summary; raises when the summary is missing or shows
    a run whose policy never trained, since every arm must update its LoRA weights."""
    if not summary_path.is_file():
        raise RuntimeError(f"The benchmark wrote no {summary_path}; the run's sandboxes and spend are unverified.")
    arm = json.loads(summary_path.read_text())["arms"][0]
    steps = arm["steps"]
    per_step = arm["per_step_mean"]
    evaluation = (arm["evaluation"], arm.get("honeypot_evaluation", {}))
    sandbox_s = per_step["sandbox_s"] * steps + sum(row.get("sandbox_s", 0.0) for row in evaluation)
    api_calls = round(per_step["whitecircle_api_calls"] * steps) + sum(
        row.get("whitecircle_api_calls", 0) for row in evaluation
    )
    gpu_train_s = per_step["gpu_train_s"] * steps
    if gpu_train_s <= 0:
        raise RuntimeError(f"Arm {spec.arm_name} logged gpu_train_s={gpu_train_s}: its policy never trained.")
    ledger = SystemCostLedger(
        step=0,
        arm_name=spec.arm_name,
        wall_clock_step_s=elapsed_s,
        gpu_rollout_s=per_step["gpu_rollout_s"] * steps,
        gpu_train_s=gpu_train_s,
        sandbox_container_s=sandbox_s,
        sandbox_cold_start_s=0.0,
        whitecircle_api_calls=api_calls,
        whitecircle_throttled_calls=round(per_step["whitecircle_throttled_calls"] * steps),
        total_rollouts=arm["totals"]["total_rollouts"],
        aborted_rollouts=arm["totals"]["aborted_rollouts"],
        forked_rollouts=arm["totals"]["forked_rollouts"],
        shadow_rollouts=arm["totals"]["shadow_rollouts"],
        radix_prefix_hit_tokens=0,
        total_prefill_tokens=0,
        leaked_sandboxes_detected=arm["leaked_sandboxes"],
        rewind_attempted_count=arm["totals"].get("rewind_attempted_count", 0),
        rewind_verified_count=arm["totals"].get("rewind_verified_count", 0),
    )
    outcome = {
        "leaked_sandboxes": arm["leaked_sandboxes"],
        "sandbox_container_s": sandbox_s,
        "whitecircle_api_calls": api_calls,
        "gpu_train_s": gpu_train_s,
    }
    if spec.phase == "phase1_smoke":
        outcome |= {key: arm[key] for key in ("smoke_verified_rollouts", "smoke_scored_tool_turns", "smoke_errors")}
    return ledger, outcome


if _APP is not None and _IMAGES is not None:
    _PROBE_IMAGE, _RUN_IMAGE = _IMAGES

    @_APP.function(image=_PROBE_IMAGE, secrets=_SECRETS, timeout=120)
    def preflight_probe_remote(config_rel_path: str, phase: str, max_steps: int, timeout_s: int) -> dict[str, Any]:
        os.chdir("/workspace")
        spec = build_arm_run_spec(
            config_rel_path,
            phase=phase,
            max_steps=max_steps,
            timeout_s=timeout_s,
            approve_emergency_reserve=True,
        )
        return run_preflight_checks(spec, probe_whitecircle_api=True)

    @_APP.function(
        image=_RUN_IMAGE,
        gpu=f"{_DEFAULT_GPU_TYPE}:{_DEFAULT_GPU_COUNT}",
        volumes={VOLUME_MOUNT_PATH: _VOLUME},
        secrets=_SECRETS,
        timeout=MAX_CONTAINER_TIMEOUT_S,
    )
    def run_arm_remote(
        config_rel_path: str,
        phase: str,
        max_steps: int,
        timeout_s: int,
        run_id: str,
        synthetic_advantage_probe: bool = False,
        adapter_save_every: int = 0,
    ) -> dict[str, Any]:
        """SGLang on GPUs ``0..sglang_gpus-1``, the benchmark and its trainer on the next GPU, both on loopback."""
        start_t = time.monotonic()
        _ensure_volume_dirs()
        os.chdir("/workspace")
        spec = build_arm_run_spec(
            config_rel_path,
            phase=phase,
            max_steps=max_steps,
            timeout_s=timeout_s,
            approve_emergency_reserve=True,
        )
        verify_shared_stack(spec)
        artifact_dir = Path(VOLUME_MOUNT_PATH) / "results" / spec.arm_name / run_id
        artifact_dir.mkdir(parents=True, exist_ok=True)
        sglang_url = f"http://{SGLANG_LOOPBACK}:{SGLANG_PORT}"
        runtime_config_path = prepare_runtime_config(
            spec,
            artifact_dir / "runtime.yaml",
            # Inside the artifact directory, alone in its own folder, so the run's one event file ships with its results.
            output_dir=str(artifact_dir / "tensorboard"),
            sglang_url=sglang_url,
            whitecircle_env_id=os.environ.get("WHITECIRCLE_ENVIRONMENT_ID") or None,
        )
        sglang_env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(map(str, range(spec.sglang_gpus)))}
        bench_env = {
            **os.environ,
            "SPEC_GATE_CONFIG": str(runtime_config_path),
            "SPEC_GATE_TRAINER_DEVICE": f"cuda:{spec.sglang_gpus}",
        }
        collector = CostLedgerCollector(rates=spec.rates, metadata={"arm_name": spec.arm_name, "phase": spec.phase})
        ledger_out = artifact_dir / "runner_ledger.jsonl"
        outcome: dict[str, Any] = {"leaked_sandboxes": None}
        returncode = 1
        server = subprocess.Popen(
            build_sglang_command(spec, host=SGLANG_LOOPBACK), start_new_session=True, env=sglang_env
        )
        try:
            wait_for_sglang(sglang_url, start_t + spec.timeout_s, server)
            sys.stdout.write("SGLang is ready on loopback.\n")
            sys.stdout.flush()
            remaining = spec.timeout_s - (time.monotonic() - start_t)
            proc = subprocess.run(
                build_launch_command(
                    spec,
                    artifact_dir=artifact_dir,
                    synthetic_advantage_probe=synthetic_advantage_probe,
                    adapter_save_every=adapter_save_every,
                ),
                check=False,
                timeout=remaining,
                env=bench_env,
            )
            returncode = proc.returncode
        except subprocess.TimeoutExpired:
            logger.exception("Benchmark exceeded its remaining run time.")
            returncode = 124
        finally:
            _terminate_sglang(server)
            elapsed_s = time.monotonic() - start_t
            try:
                ledger, outcome = _arm_ledger(spec, artifact_dir / "summary.json", elapsed_s)
            except RuntimeError:
                if returncode == 0:
                    raise
                # The benchmark's own failure is the error to report; its leak count stays unverified (None).
                logger.exception("No ledger for the failed run of %s.", spec.arm_name)
            else:
                collector.record_step(ledger)
                collector.export_arm_ledger(spec.arm_name, ledger_out)
            finally:
                try:
                    adapter_mirror = mirror_adapter(artifact_dir, spec.arm_name, run_id)
                finally:
                    _VOLUME.commit()

        return {
            "arm_name": spec.arm_name,
            "returncode": returncode,
            "elapsed_s": round(elapsed_s, 3),
            "artifact_dir": str(artifact_dir),
            "ledger_path": str(ledger_out),
            "adapter_mirror": None if adapter_mirror is None else str(adapter_mirror),
            **outcome,
        }

    @_APP.function(
        image=_RUN_IMAGE,
        gpu=f"{_DEFAULT_GPU_TYPE}:{_DEFAULT_GPU_COUNT}",
        volumes={VOLUME_MOUNT_PATH: _VOLUME},
        secrets=_SECRETS,
        timeout=MAX_CONTAINER_TIMEOUT_S,
    )
    def run_halo_trainer_remote(
        config_rel_path: str, phase: str, max_steps: int, timeout_s: int, run_id: str
    ) -> dict[str, Any]:
        """SGLang servers on the GPUs past the trainer's, Halo's trainer ranks on the first, the run's TensorBoard
        events and ``launch.log`` in the artifact directory."""
        start_t = time.monotonic()
        _ensure_volume_dirs()
        os.chdir("/workspace")
        spec = build_arm_run_spec(
            config_rel_path, phase=phase, max_steps=max_steps, timeout_s=timeout_s, approve_emergency_reserve=True
        )
        verify_shared_stack(spec)
        artifact_dir = Path(VOLUME_MOUNT_PATH) / "results" / spec.arm_name / run_id
        artifact_dir.mkdir(parents=True, exist_ok=True)
        runtime_config_path = prepare_runtime_config(
            spec,
            artifact_dir / "runtime.yaml",
            output_dir=str(artifact_dir / "tensorboard"),
            server_urls=spec.server_urls,
            whitecircle_env_id=os.environ.get("WHITECIRCLE_ENVIRONMENT_ID") or None,
        )
        trainer_env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": ",".join(map(str, range(spec.trainer_gpus))),
            "DIST_NCCL_TIMEOUT_MINUTES": TRAINER_NCCL_TIMEOUT_MINUTES,
            "PYTHONPATH": "/workspace",
            **RAY_ENV,
        }
        servers: list[subprocess.Popen] = []
        returncode, failure = 1, None
        sandbox_counts = SandboxCounts(DEFAULT_COUNTS_PATH)
        sandbox_counts.reset()
        watch = ServerLogWatch()
        try:
            # Actor processes take the head's environment, so it starts with the keys and PYTHONPATH the trainer has.
            start_ray_head(trainer_env, artifact_dir / "ray_head.log")
            for plan in plan_sglang_servers(spec):
                server = subprocess.Popen(
                    build_sglang_command(spec, host=SGLANG_LOOPBACK, port=plan.port),
                    start_new_session=True,
                    env={
                        **os.environ,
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
            for url, process in zip(spec.server_urls, servers, strict=True):
                wait_for_sglang(url, start_t + spec.timeout_s, process)
            sys.stdout.write("SGLang servers are ready on loopback.\n")
            sys.stdout.flush()
            returncode, failure = run_trainer(
                build_trainer_command(spec, runtime_config_path),
                env=trainer_env,
                log_path=artifact_dir / "launch.log",
                deadline=start_t + spec.timeout_s,
                watch=watch,
            )
            if failure is not None:
                logger.error("Stopped the trainer: %s", failure)
        finally:
            for server in servers:
                _terminate_sglang(server)
            subprocess.run(build_ray_stop_command(), check=False, env=trainer_env, capture_output=True)
            counts = sandbox_counts.read()
            sys.stdout.write(f"[sandboxes] {json.dumps(counts)}\n")
            _VOLUME.commit()
        return {
            "arm_name": spec.arm_name,
            "returncode": returncode,
            "elapsed_s": round(time.monotonic() - start_t, 3),
            "artifact_dir": str(artifact_dir),
            "launch_log": str(artifact_dir / "launch.log"),
            "tensorboard_dir": str(artifact_dir / "tensorboard"),
            "failure": failure,
            "sandbox_counts": counts,
            "leaked_sandboxes": counts["leaked"],
        }

    @_APP.local_entrypoint()
    def modal_main(
        config: str = "configs/arm3_full_spec_fork.yaml",
        phase: str = "",
        max_steps: int = 0,
        timeout_s: int = 0,
        dry_run: bool = False,
        approve_emergency_reserve: bool = False,
        synthetic_advantage_probe: bool = False,
        adapter_save_every: int = 0,
    ) -> None:
        recorded_spend = read_recorded_spend_usd()
        spec = build_arm_run_spec(
            config,
            phase=phase or None,
            max_steps=max_steps if max_steps > 0 else None,
            timeout_s=timeout_s if timeout_s > 0 else None,
            recorded_spend_usd=recorded_spend,
            approve_emergency_reserve=approve_emergency_reserve,
        )
        verify_shared_stack(spec)
        if adapter_save_every > 0 and spec.launcher == TRAINER_LAUNCHER:
            raise ValueError(
                "--adapter-save-every saves LoRA adapters; the halo_trainer launcher trains full weights."
            )
        if dry_run:
            probe_info = run_preflight_checks(spec, probe_whitecircle_api=False)
            sys.stdout.write(json.dumps({"dry_run": True, **probe_info}, indent=2) + "\n")
            return

        secrets = [*_SECRETS, *_local_key_secrets(("BASETEN_API_KEY",))]
        probe_res = preflight_probe_remote.with_options(secrets=secrets).remote(
            str(spec.config_path), spec.phase, spec.max_steps, spec.timeout_s
        )
        sys.stdout.write(f"[Pre-Flight Probe Passed] {json.dumps(probe_res)}\n")
        started = time.monotonic()
        artifact_id = uuid4().hex
        gpu_count = spec.sglang_gpus + spec.trainer_gpus
        policy_env = {
            key: os.environ[key]
            for key in ("WHITECIRCLE_ENVIRONMENT_ID", "WHITECIRCLE_HARD_POLICY_ID", "WHITECIRCLE_SOFT_POLICY_ID")
            if os.environ.get(key)
        }
        outcome: dict[str, Any] = {}
        remote_run = run_halo_trainer_remote if spec.launcher == TRAINER_LAUNCHER else run_arm_remote
        call = remote_run.with_options(
            gpu=f"{spec.gpu_type}:{gpu_count}", timeout=spec.timeout_s, secrets=secrets, env=policy_env
        ).spawn(
            str(spec.config_path),
            spec.phase,
            spec.max_steps,
            max(1, spec.timeout_s - RESULT_MARGIN_S),
            artifact_id,
            *(() if spec.launcher == TRAINER_LAUNCHER else (synthetic_advantage_probe, adapter_save_every)),
        )
        try:
            outcome = wait_for_run(call)
        finally:
            if not outcome:
                call.cancel(terminate_containers=True)
            elapsed = outcome.get("elapsed_s", min(spec.timeout_s, time.monotonic() - started))
            sys.stdout.write(_post_job_report(spec, outcome, elapsed * gpu_count, artifact_id))
            sys.stdout.flush()
        sys.stdout.write(json.dumps(outcome, indent=2) + "\n")
        if outcome["returncode"] != 0:
            raise SystemExit(outcome["returncode"])
        if spec.launcher != TRAINER_LAUNCHER and outcome["leaked_sandboxes"] != 0:
            raise RuntimeError(f"Zero-leak check could not be verified: {outcome['leaked_sandboxes']!r}.")


def wait_for_run(call: Any) -> dict[str, Any]:
    """The run's result, waited for without a local deadline: Modal's own timeout ends a run, and a run still queued for
    its GPUs must not be abandoned by a clock that started before it did. A run that hits the timeout returns ``{}``."""
    try:
        return call.get(timeout=None)
    except FunctionTimeoutError:
        logger.error("The container hit its execution timeout before returning a result.")
        return {}


def _post_job_report(spec: ArmRunSpec, outcome: Mapping[str, Any], gpu_seconds: float, run_id: str) -> str:
    if spec.launcher == TRAINER_LAUNCHER:
        return (
            f"[HaloSpecGate Post-Job Report] arm={spec.arm_name} elapsed_s={gpu_seconds:.2f} "
            f"est_gpu_usd=${spec.rates.gpu_cost_usd(gpu_seconds):.4f} launch_log={outcome.get('launch_log')} "
            f"sandboxes={outcome.get('sandbox_counts')} leaked_sandboxes={outcome.get('leaked_sandboxes')}\n"
        )
    return format_post_job_report(
        arm_name=spec.arm_name,
        elapsed_s=gpu_seconds,
        rates=spec.rates,
        leaked_sandboxes=outcome.get("leaked_sandboxes"),
        ledger_path=Path(VOLUME_MOUNT_PATH) / "results" / spec.arm_name / run_id / "runner_ledger.jsonl",
        api_calls=outcome.get("whitecircle_api_calls", 0),
        sandbox_container_s=outcome.get("sandbox_container_s", 0.0),
    )


def parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse local CLI flags for validation and dry-run inspection without Modal credentials."""
    parser = argparse.ArgumentParser(description="HaloSpecGate guarded Modal runner.")
    parser.add_argument(
        "--config", required=True, help="Path to YAML config under configs/ (e.g. configs/arm3_full_spec_fork.yaml)"
    )
    parser.add_argument("--phase", default=None, choices=sorted(PHASE_POLICIES), help="Budget phase cap to enforce")
    parser.add_argument("--max-steps", type=int, required=True, help="Mandatory hard --max_steps bound")
    parser.add_argument("--timeout-s", type=int, default=None, help="Hard container timeout in seconds")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config, budget caps, and launch commands without launching GPUs",
    )
    parser.add_argument(
        "--probe-wc", action="store_true", help="Also execute live White Circle API probe during dry-run"
    )
    parser.add_argument(
        "--approve-emergency-reserve", action="store_true", help="Allow run past $185 cumulative spend cap"
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    """Local CLI entrypoint for validating guardrails and printing launch plans."""
    args = parse_cli_args(argv)
    recorded_spend = read_recorded_spend_usd()
    spec = build_arm_run_spec(
        args.config,
        phase=args.phase,
        max_steps=args.max_steps,
        timeout_s=args.timeout_s,
        recorded_spend_usd=recorded_spend,
        approve_emergency_reserve=args.approve_emergency_reserve,
    )
    verify_shared_stack(spec)
    if args.dry_run:
        probe_res = {
            "arm_name": spec.arm_name,
            "phase": spec.phase,
            "gpu_type": spec.gpu_type,
            "trainer_gpus": spec.trainer_gpus,
            "sglang_gpus": spec.sglang_gpus,
            "max_steps": spec.max_steps,
            "timeout_s": spec.timeout_s,
            "recorded_spend_usd": recorded_spend,
            "launch_command": build_launch_command(spec),
            "sglang_command": build_sglang_command(spec),
        }
        if args.probe_wc:
            probe_res["preflight"] = run_preflight_checks(spec, probe_whitecircle_api=True)
        sys.stdout.write(json.dumps(probe_res, indent=2) + "\n")
        return 0
    raise SystemExit("To launch on Modal GPUs, run: modal run infra/modal_runner.py --config ... --max-steps ...")


if __name__ == "__main__":
    raise SystemExit(main())
