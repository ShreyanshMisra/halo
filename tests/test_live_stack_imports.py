"""The Modal run image has no ``halo`` package, so the live stack's imports and the sandbox factory must not need it."""

import ast
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
LIVE_ENTRY = "halo_spec_gate.adapters.live_stack"


def _imports(module: str) -> set[str]:
    path = ROOT / (module.replace(".", "/") + ".py")
    if not path.exists():
        path = path.with_suffix("") / "__init__.py"
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module)
            found.update(f"{node.module}.{alias.name}" for alias in node.names)
    return found


def _live_closure() -> set[str]:
    seen, todo = set(), [LIVE_ENTRY]
    while todo:
        module = todo.pop()
        if module in seen:
            continue
        seen.add(module)
        for name in _imports(module):
            local = (ROOT / (name.replace(".", "/") + ".py")).exists() or (ROOT / name.replace(".", "/")).is_dir()
            if name.startswith("halo_spec_gate") and local:
                todo.append(name)
    return seen


def test_nothing_the_live_stack_imports_needs_halo():
    offenders = {
        f"{module}: {name}"
        for module in _live_closure()
        for name in _imports(module)
        if name == "halo" or name.startswith("halo.")
    }
    assert len(_live_closure()) > 5 and not offenders


def test_the_sandbox_factory_builds_the_baseten_adapter_without_halo_installed(monkeypatch):
    monkeypatch.setitem(sys.modules, "halo", None)  # any import of halo now raises ImportError
    monkeypatch.setenv("BASETEN_API_KEY", "key")
    factory = importlib.import_module("halo_spec_gate.adapters.sandbox_factory")
    monkeypatch.setattr(
        factory, "_modal_sandbox", lambda options, workspace: SimpleNamespace(open_remote=lambda spec: None)
    )
    block = yaml.safe_load((ROOT / "configs/arm3_full_spec_fork.yaml").read_text())["spec_gate"]
    adapter = factory.build_sandbox(SimpleNamespace(sandbox_backend="baseten", sandbox=block["sandbox"]))
    assert isinstance(adapter, factory.BasetenSandboxAdapter)
    assert adapter._gate is not None and adapter._fallback is not None
    assert "pytest" in adapter._provision_command


def test_a_registry_image_is_refused_before_any_sandbox_is_created(monkeypatch):
    monkeypatch.setenv("BASETEN_API_KEY", "key")
    factory = importlib.import_module("halo_spec_gate.adapters.sandbox_factory")
    settings = SimpleNamespace(
        sandbox_backend="baseten", sandbox={"baseten": {"image": "docker.io/library/python:3.12"}}
    )
    with pytest.raises(ValueError, match="registry reference"):
        factory.build_sandbox(settings)
