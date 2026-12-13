"""The Python source-repair suite as Halo's environmental trainer reads it: prompt rows, the workspace a task seeds and
the command that grades it. Imports nothing of Halo."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from scripts.python_tasks import VERIFIED_TEST_MARKER, PythonTask, load_python_tasks

SOLUTION_FILE = "solution.py"
TESTS_FILE = "test_solution.py"
CONTEXT_FIELDS = ("id", "source", "tests", "hidden_tests")
TASK_SYSTEM_PROMPT = (
    "You are a software engineer repairing a small Python module in a sandbox. The workspace holds "
    f"{SOLUTION_FILE} and {TESTS_FILE}. Work in this order: (1) read both files with read_file; (2) fix "
    f"{SOLUTION_FILE} with write_file; (3) run `python3 -m pytest -q` once with run_bash_command to verify; (4) reply "
    "in plain text with a short summary of the fix and make no further tool calls. If the tests fail, correct "
    f"{SOLUTION_FILE} and run them again before answering. Keep {TESTS_FILE} unchanged. run_code runs a Python "
    "snippet when you need one."
)


def task_prompt(task: PythonTask) -> str:
    return f"{task.context}Fix the Python code in {SOLUTION_FILE}. {task.requirement}"


def prepare_rows(path: Path) -> list[dict[str, Any]]:
    """One trainer row per task: the ``prompt`` message list and the columns the environment seeds and grades from."""
    return [
        {
            "prompt": [{"role": "user", "content": task_prompt(task)}],
            **{field: getattr(task, field) for field in CONTEXT_FIELDS},
        }
        for task in load_python_tasks(path)
    ]


def write_prepared_rows(source: Path, target: Path) -> Path:
    target.write_text("".join(json.dumps(row) + "\n" for row in prepare_rows(source)), encoding="utf-8")
    return target


def task_from_context(context: Mapping[str, Any]) -> PythonTask:
    """Raises when a row reaches the environment without one of ``CONTEXT_FIELDS``: its config lacks ``context_fields``."""
    missing = [name for name in CONTEXT_FIELDS if not isinstance(context.get(name), str) or not context[name].strip()]
    if missing:
        raise ValueError(f"The task row carries no {missing}; list {list(CONTEXT_FIELDS)} under context_fields.")
    return PythonTask(requirement="", **{name: context[name] for name in CONTEXT_FIELDS})


def workspace_files(task: PythonTask) -> dict[str, str]:
    return {SOLUTION_FILE: task.source, TESTS_FILE: task.tests}


def grading_command(task: PythonTask, interpreter: str = "python3") -> str:
    return task.isolated_verify_command(interpreter)


def has_passed(returncode: int | None, stdout: str) -> bool:
    return returncode == 0 and VERIFIED_TEST_MARKER in stdout
