"""Tests for the offline procedural evaluation suite."""

import json
import subprocess
import sys
from pathlib import Path

from scripts.generate_eval_tasks import generate_tasks
from scripts.verify_python_tasks import validate_row


def test_seed_controls_requirements_and_private_cases():
    first = list(generate_tasks(42))
    second = list(generate_tasks(43))

    assert first == list(generate_tasks(42))
    assert len({task["id"] for task in first}) == 40
    assert len({task["requirement"] for task in first}) == 40
    assert len({task["category"] for task in first}) >= 6
    assert {task["id"] for task in first}.isdisjoint(task["id"] for task in second)
    for index, task in enumerate(first):
        validate_row(task)
        assert task["hidden_tests"] != second[index]["hidden_tests"]


def test_cli_writes_the_same_jsonl_to_file_and_stdout(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "generate_eval_tasks.py"
    path = tmp_path / "tasks.jsonl"
    command = [sys.executable, str(script), "--seed", "-7", "--count", "2"]

    stdout = subprocess.check_output(command)
    subprocess.run([*command, "--output", str(path)], check=True)

    assert stdout == path.read_bytes()
    assert [json.loads(line) for line in stdout.splitlines()] == list(generate_tasks(-7, 2))
