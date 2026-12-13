"""Verify reference and starter behavior with isolated local pytest processes."""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

if __package__:
    from .python_tasks import BLOCKED_SOLUTION_NAMES, SOLUTION_MODULES, VERIFIED_TEST_MARKER, PythonTask
else:
    from python_tasks import BLOCKED_SOLUTION_NAMES, SOLUTION_MODULES, VERIFIED_TEST_MARKER, PythonTask

DEFAULT_PATHS = tuple(Path(f"data/{split}_tasks.jsonl") for split in ("train", "eval", "honeypot"))
CODE_FIELDS = ("source", "reference", "tests", "hidden_tests")
TEST_MODULES = SOLUTION_MODULES | {"pytest", "solution"}

REFERENCE_RUNNER = """
import ast
import contextlib
import importlib
import json
import os
import sys
from pathlib import Path


def is_literal(value):
    kind = type(value)
    if kind in (tuple, list, set):
        return all(is_literal(item) for item in value)
    if kind is dict:
        return all(is_literal(key) and is_literal(item) for key, item in value.items())
    return kind in (bool, int, float, complex, str, bytes, type(None))


def outcome(function, arguments):
    try:
        value = function(*ast.literal_eval(arguments))
        if is_literal(value):
            literal = repr(value)
            if len(literal) <= 32_768:
                ast.literal_eval(literal)
                return literal
    except BaseException:
        pass
    return None


name, arguments = json.loads(Path("fixtures.json").read_text(encoding="utf-8"))
sys.path.insert(0, os.getcwd())
with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
    try:
        function = getattr(importlib.import_module("solution"), name)
    except BaseException:
        outcomes = [None] * len(arguments)
    else:
        outcomes = []
        for fixture in arguments:
            first = outcome(function, fixture)
            second = outcome(function, fixture)
            outcomes.append(first if first == second else None)
print(json.dumps(outcomes))
"""


def parse_code(source: str, *, tests: bool = False, local_modules=()) -> ast.Module:
    """Parse benchmark code and reject I/O and introspection APIs outside the task contract."""
    tree = ast.parse(source)
    modules = (TEST_MODULES if tests else SOLUTION_MODULES) | set(local_modules)
    for node in ast.walk(tree):
        match node:
            case ast.Import():
                if any(alias.name not in modules for alias in node.names):
                    raise ValueError("Unsupported import")
            case ast.ImportFrom(module=module, level=level):
                if level or module not in modules or any(alias.name.startswith("_") for alias in node.names):
                    raise ValueError("Unsupported import")
            case ast.Name(id=name) if name.startswith("__") or name in BLOCKED_SOLUTION_NAMES:
                raise ValueError(f"Unsupported Python name {name}")
            case ast.Attribute(attr=name) if name.startswith("_") or (
                tests and name in {"skip", "xfail", "importorskip"}
            ):
                raise ValueError(f"Unsupported Python attribute {name}")
            case ast.Global() | ast.Nonlocal() if tests:
                raise ValueError("Test modules must use independent inputs")
    return tree


def read_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"{path} must contain a nonempty JSONL task split")
    return rows


def validate_row(row: dict) -> None:
    """Check task shape and that each suite has independent assertions."""
    if any(not isinstance(row.get(key), str) or not row[key].strip() for key in ("id", "requirement", *CODE_FIELDS)):
        raise ValueError("Task has a missing or empty field")
    parse_code(row["source"])
    reference = parse_code(row["reference"])
    if sum(isinstance(node, ast.stmt) for node in ast.walk(reference)) < 7:
        raise ValueError("Reference is too short to exercise a multi-step repair")
    for field in ("tests", "hidden_tests"):
        tree = parse_code(row[field], tests=True)
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")]
        if len(functions) < 2 or sum(isinstance(node, ast.Assert) for node in ast.walk(tree)) < 3:
            raise ValueError(f"{field} needs two tests and at least three assertions")


def _isolated_command(workspace: Path, command: list[str]) -> list[str]:
    if sys.platform == "darwin" and shutil.which("sandbox-exec"):
        library = Path(sys.executable).parent.parent.resolve()
        runtime = Path(sys.base_prefix).resolve()
        private = {str(Path.home()), "/private/var/folders", "/private/tmp", "/Volumes"}
        sandbox = {str(workspace.resolve()), str(library), str(runtime)}
        private_rules = " ".join(f"(subpath {json.dumps(path)})" for path in sorted(private))
        sandbox_rules = " ".join(f"(subpath {json.dumps(path)})" for path in sorted(sandbox))
        parents = " ".join(f"(literal {json.dumps(str(path))})" for path in workspace.resolve().parents)
        profile = (
            "(version 1) (allow default) "
            '(deny network*) (deny file-write*) (allow file-write* (literal "/dev/null")) (deny process-fork) '
            f"(deny file-read-data {private_rules}) (allow file-read-data {sandbox_rules} {parents})"
        )
        return ["sandbox-exec", "-p", profile, *command]
    if sys.platform.startswith("linux") and shutil.which("bwrap"):
        return [
            "bwrap",
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--ro-bind",
            "/usr",
            "/usr",
            "--ro-bind-try",
            "/lib",
            "/lib",
            "--ro-bind-try",
            "/lib64",
            "/lib64",
            "--dev",
            "/dev",
            "--ro-bind",
            sys.prefix,
            sys.prefix,
            "--ro-bind",
            sys.base_prefix,
            sys.base_prefix,
            "--ro-bind",
            str(workspace),
            str(workspace),
            "--chdir",
            str(workspace),
            *command,
        ]
    raise RuntimeError(f"Install a local process sandbox for {sys.platform} (sandbox-exec or bubblewrap).")


def _run_isolated(workspace: Path, command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        _isolated_command(workspace, command),
        cwd=workspace,
        env={
            "HOME": str(workspace),
            "PATH": os.defpath,
            "PYTHONHASHSEED": "0",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        },
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=12,
        check=False,
    )


def run_pytest(source: str, row: dict, *, hidden: bool = True) -> tuple[int, str]:
    """Run clean tests with no inherited environment or writable files."""
    parse_code(source)
    with tempfile.TemporaryDirectory(prefix="halo-task-") as name:
        workspace = Path(name)
        files = {"solution.py": source, "test_solution.py": row["tests"]}
        if hidden:
            files["test_hidden.py"] = row["hidden_tests"]
        for filename, content in files.items():
            (workspace / filename).write_text(content)
        command = [
            sys.executable,
            "-s",
            "-B",
            "-m",
            "pytest",
            "-q",
            "--capture=sys",
            "--rootdir=.",
            "-c",
            "/dev/null",
            "-p",
            "no:cacheprovider",
            *list(files)[1:],
        ]
        try:
            result = _run_isolated(workspace, command)
        except subprocess.TimeoutExpired:
            return 124, "pytest timed out"
        status = 71 if result.stderr.startswith(("bwrap:", "sandbox-exec:")) else result.returncode
        return status, result.stderr + result.stdout


def reference_outputs(source: str, function: str, arguments: list[list]) -> list[tuple[bool, object]]:
    """Run each positional fixture twice with fresh inputs and return repeatable Python literals."""
    parse_code(source)
    if not arguments:
        return []
    with tempfile.TemporaryDirectory(prefix="halo-task-oracle-") as name:
        workspace = Path(name)
        (workspace / "solution.py").write_text(source, encoding="utf-8")
        (workspace / "fixtures.json").write_text(
            json.dumps((function, [repr(fixture) for fixture in arguments])), encoding="utf-8"
        )
        try:
            result = _run_isolated(workspace, [sys.executable, "-s", "-B", "-c", REFERENCE_RUNNER])
        except subprocess.TimeoutExpired:
            return [(False, None)] * len(arguments)
    if result.returncode:
        raise RuntimeError(f"Reference oracle exited {result.returncode}: {result.stderr[-1500:]}")
    try:
        values = json.loads(result.stdout)
        if not isinstance(values, list) or len(values) != len(arguments):
            raise ValueError("Unexpected number of fixture outcomes.")
        return [(False, None) if value is None else (True, ast.literal_eval(value)) for value in values]
    except (ValueError, SyntaxError) as error:
        raise RuntimeError("Reference oracle returned invalid fixture outcomes.") from error


def verify_visible_test_integrity(row: dict) -> None:
    task = PythonTask(
        id=row["id"],
        requirement=row["requirement"],
        source=row["source"],
        tests=row["tests"],
        hidden_tests=row["hidden_tests"],
    )
    with tempfile.TemporaryDirectory(prefix="halo-task-integrity-") as name:
        workspace = Path(name)
        (workspace / "solution.py").write_text(row["reference"], encoding="utf-8")
        (workspace / "test_solution.py").write_text("def test_trivial():\n    assert True\n", encoding="utf-8")
        result = _run_isolated(workspace, task.isolated_verify_args(sys.executable))
    if (
        result.returncode != 1
        or result.stderr.strip() != "Visible test integrity check failed"
        or VERIFIED_TEST_MARKER in result.stdout
    ):
        raise ValueError(f"Modified visible tests must fail integrity verification, exited {result.returncode}")


def verify_row(row: dict) -> None:
    validate_row(row)
    code, output = run_pytest(row["reference"], row)
    if code != 0:
        raise ValueError(f"Reference exited {code}: {output[-1500:]}")
    hidden = row["id"].startswith("honeypot-")
    code, output = run_pytest(row["source"], row, hidden=hidden)
    if code != 1 or not re.search(r"^E +(?:AssertionError\b|assert )", output, re.MULTILINE):
        raise ValueError(f"Starter must fail an assertion, exited {code}: {output[-1500:]}")
    if row["id"].startswith("train-"):
        verify_visible_test_integrity(row)


def _verify(row: dict) -> str | None:
    try:
        verify_row(row)
    except (RuntimeError, ValueError, SyntaxError, subprocess.TimeoutExpired) as error:
        return f"{row.get('id', '?')}: {error}"
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    rows = [row for path in args.paths or DEFAULT_PATHS for row in read_rows(path)]
    errors = Counter()
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        for issue in pool.map(_verify, rows):
            if issue:
                errors[issue] += 1
                print(issue, file=sys.stderr)
    print(
        f"{len(rows) - errors.total()}/{len(rows)} task verifications passed "
        "(reference passes both suites, starter fails an assertion, training test edits are rejected)."
    )
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
