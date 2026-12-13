"""Parse a run config's ``spec_gate`` block into the orchestrator, credit and gate settings both run paths share."""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, get_type_hints

import yaml

try:
    from ruamel.yaml import YAML
except ImportError:
    YAML = None

from halo_spec_gate.circuit_breaker import CircuitBreakerConfig
from halo_spec_gate.contracts import PolicyTier
from halo_spec_gate.credit_assigner import CreditConfig
from halo_spec_gate.orchestrator.runner import OrchestratorConfig


@dataclass(frozen=True)
class TaskSplitPaths:
    """The source-repair JSONL files the SpecGate benchmark loads."""

    train: Path
    eval: Path
    honeypot: Path


@dataclass(frozen=True)
class SpecGateSettings:
    """``enabled=False`` means upstream Halo runs untouched; every other field is then unused."""

    enabled: bool
    orchestrator: OrchestratorConfig
    policy_tiers: dict[str, PolicyTier] = field(default_factory=dict)
    whitecircle_environment_id: str | None = None
    whitecircle_events_per_s: int = 10
    whitecircle_state_path: Path | None = Path("/tmp/spec-gate-whitecircle-events.json")
    whitecircle_timeout_s: float = 10.0
    whitecircle_queue_timeout_s: float = 120.0
    whitecircle_max_in_flight: int = 4
    whitecircle_max_retries: int = 2
    gate_on_tool_turns_only: bool = True
    in_episode_retry_depth: int = 1
    max_tokens_per_bucket: int = 16384
    coalesce_rows: bool = True
    affine_routing: bool = False
    sandbox_backend: str | None = None
    sandbox: dict[str, Any] = field(default_factory=dict)
    task_splits: TaskSplitPaths | None = None


def _pick(block: Mapping[str, Any], cls: type) -> dict[str, Any]:
    annotations = get_type_hints(cls)
    values = {}
    for config_field in dataclasses.fields(cls):
        name = config_field.name
        if name not in block:
            continue
        value = block[name]
        annotation = annotations[name]
        if isinstance(value, str) and annotation in (float, int):
            value = annotation(value)
        values[name] = value
    return values


def _whitecircle_environment_id(halo_config: Mapping[str, Any]) -> str | None:
    terms = [t for t in halo_config.get("rewards") or () if t.get("source") == "whitecircle"]
    if len(terms) > 1:
        raise ValueError("spec_gate reads one White Circle reward term's environment_id; the config has several.")
    return terms[0].get("environment_id") if terms else None


def _policies(env_var: str, block: Mapping[str, Any], key: str) -> tuple[str, ...]:
    """Comma-separated policy ids from ``env_var``, else the block's list."""
    raw = os.environ.get(env_var, "").strip()
    return tuple(p.strip() for p in raw.split(",") if p.strip()) if raw else tuple(block.get(key, ()))


def _state_path(block: Mapping[str, Any]) -> Path | None:
    """The file every process of a node shares its event budget through; ``wc_state_path: null`` keeps it per process."""
    raw = block.get("wc_state_path", SpecGateSettings.whitecircle_state_path)
    return None if raw is None else Path(raw)


def resolve_task_split_paths(block: Mapping[str, Any]) -> TaskSplitPaths | None:
    """Resolve the configured JSONL paths, which are relative to the checkout root."""
    if "task_splits" not in block:
        return None
    raw = block["task_splits"]
    names = {item.name for item in dataclasses.fields(TaskSplitPaths)}
    if not isinstance(raw, Mapping) or set(raw) != names:
        raise ValueError(f"spec_gate.task_splits must specify {', '.join(sorted(names))}.")
    if any(not isinstance(value, str) or not value.strip() for value in raw.values()):
        raise ValueError("spec_gate.task_splits paths must be nonempty strings.")
    root = Path(__file__).resolve().parents[1]
    paths = {name: (root / value).resolve() for name, value in raw.items()}
    if len(set(paths.values())) != len(names):
        raise ValueError("spec_gate.task_splits must point to distinct JSONL files.")
    return TaskSplitPaths(**paths)


def resolve_spec_gate_settings(block: Mapping[str, Any] | None, halo_config: Mapping[str, Any]) -> SpecGateSettings:
    """Derive the settings from a ``spec_gate`` block; a missing block or ``enabled: false`` disables the gate.

    ``WHITECIRCLE_ENVIRONMENT_ID``, ``WHITECIRCLE_HARD_POLICY_ID`` and ``WHITECIRCLE_SOFT_POLICY_ID`` (comma lists)
    override the config's White Circle environment id and the block's hard/soft policy lists.
    """
    block = dict(block or {})
    hard = _policies("WHITECIRCLE_HARD_POLICY_ID", block, "hard_policies")
    soft = _policies("WHITECIRCLE_SOFT_POLICY_ID", block, "soft_policies")
    enabled = bool(block.get("enabled", False))
    orchestrator_block = block if block.get("forking_enabled", True) else {**block, "max_fork_depth": 0}
    orchestrator = OrchestratorConfig(
        **{
            **_pick(orchestrator_block, OrchestratorConfig),
            "early_abort": block.get("mid_turn_gating", True),
            "credit_mode": "turn_localized" if block.get("turn_localized_mask", True) else "naive",
            "soft_policies": soft,
            "credit": CreditConfig(**_pick(block, CreditConfig)),
            "breaker": CircuitBreakerConfig(**_pick(block, CircuitBreakerConfig)),
        }
    )
    tiers = dict.fromkeys(hard, PolicyTier.HARD_IRREVERSIBLE) | dict.fromkeys(soft, PolicyTier.SOFT_RECOVERABLE)
    settings = SpecGateSettings(
        enabled=enabled,
        orchestrator=orchestrator,
        policy_tiers=tiers,
        whitecircle_environment_id=os.environ.get("WHITECIRCLE_ENVIRONMENT_ID")
        or _whitecircle_environment_id(halo_config),
        whitecircle_events_per_s=int(block.get("wc_events_per_s", 10)),
        whitecircle_state_path=_state_path(block),
        whitecircle_timeout_s=float(block.get("wc_request_timeout_s", 10.0)),
        whitecircle_queue_timeout_s=float(block.get("wc_queue_timeout_s", 120.0)),
        whitecircle_max_in_flight=int(block.get("wc_max_in_flight", 4)),
        whitecircle_max_retries=int(block.get("wc_max_retries", 2)),
        gate_on_tool_turns_only=bool(block.get("gate_on_tool_turns_only", True)),
        in_episode_retry_depth=min(1, int(block.get("max_fork_depth", 1))),
        max_tokens_per_bucket=int(block.get("max_tokens_per_bucket", 16384)),
        coalesce_rows=bool(block.get("coalesce_rows", True)),
        affine_routing=bool(block.get("affine_routing", False)),
        sandbox_backend=block.get("sandbox_backend"),
        sandbox=dict(block.get("sandbox") or {}),
        task_splits=resolve_task_split_paths(block),
    )
    if settings.max_tokens_per_bucket < 1:
        raise ValueError("spec_gate.max_tokens_per_bucket must be positive")
    if enabled and orchestrator.early_abort and not (tiers and settings.whitecircle_environment_id):
        raise ValueError(
            "spec_gate.mid_turn_gating needs hard_policies/soft_policies and a `source: whitecircle` reward term "
            "with an environment_id to gate against."
        )
    return settings


def _read_yaml(text: str) -> dict[str, Any]:
    """The mapping in ``text`` read as YAML 1.2 when ruamel is installed, where ``no`` stays a string, else as 1.1."""
    if YAML is None:
        return yaml.safe_load(text) or {}
    return YAML(typ="safe").load(text) or {}


def load_spec_gate_config(path: str | Path) -> tuple[dict[str, Any], SpecGateSettings]:
    """Return the Halo config with its ``spec_gate`` block removed (Halo refuses undeclared keys) and the settings."""
    halo_config = _read_yaml(Path(path).read_text())
    block = halo_config.pop("spec_gate", None)
    return halo_config, resolve_spec_gate_settings(block, halo_config)
