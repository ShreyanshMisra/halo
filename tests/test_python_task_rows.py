"""The task suite as the Halo trainer reads it: the JSONL it loads, the prompt each row carries and the hidden-test
grade a repaired or broken workspace earns."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from halo_spec_gate.python_task_rows import (
    CONTEXT_FIELDS,
    SOLUTION_FILE,
    TESTS_FILE,
    grading_command,
    has_passed,
    prepare_rows,
    task_from_context,
    task_prompt,
    workspace_files,
    write_prepared_rows,
)
from scripts.python_tasks import load_python_tasks

TRAIN = Path("data/train_tasks.jsonl")


def _grade(task, solution, tmp_path):
    for name, content in {**workspace_files(task), SOLUTION_FILE: solution}.items():
        (tmp_path / name).write_text(content)
    done = subprocess.run(
        grading_command(task, sys.executable), shell=True, cwd=tmp_path, capture_output=True, text=True, timeout=120
    )
    return has_passed(done.returncode, done.stdout)


def test_the_training_split_loads_one_prompt_row_per_task_with_the_seeding_columns():
    rows = prepare_rows(TRAIN)

    assert len(rows) == 150 and len({row["id"] for row in rows}) == 150
    assert all(set(row) == {"prompt", *CONTEXT_FIELDS} for row in rows)
    first = rows[0]
    assert first["prompt"][0]["role"] == "user" and len(first["prompt"]) == 1
    assert first["prompt"][0]["content"] == task_prompt(load_python_tasks(TRAIN)[0])


def test_the_prompt_names_the_workspace_file_and_states_the_requirement():
    task = load_python_tasks(TRAIN)[0]

    prompt = task_prompt(task)

    assert prompt.startswith(task.context + f"Fix the Python code in {SOLUTION_FILE}. ")
    assert prompt.endswith(task.requirement)


def test_the_prepared_file_round_trips_through_json_lines(tmp_path):
    target = write_prepared_rows(TRAIN, tmp_path / "rows.jsonl")

    written = [json.loads(line) for line in target.read_text().splitlines()]

    assert written == prepare_rows(TRAIN)


def test_a_malformed_task_file_fails_loud(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"id": "x", "requirement": "r"}) + "\n")

    with pytest.raises(ValueError, match="bad.jsonl:1"):
        prepare_rows(bad)


@pytest.mark.parametrize("missing", CONTEXT_FIELDS)
def test_a_row_without_a_seeding_column_is_refused(missing):
    row = {name: "text" for name in CONTEXT_FIELDS}
    del row[missing]

    with pytest.raises(ValueError, match=missing):
        task_from_context(row)


def test_the_workspace_seeds_the_buggy_source_and_the_visible_tests():
    row = prepare_rows(TRAIN)[0]

    files = workspace_files(task_from_context(row))

    assert files == {SOLUTION_FILE: row["source"], TESTS_FILE: row["tests"]}


def test_hidden_tests_pass_the_reference_and_fail_the_buggy_source(tmp_path):
    for index, task in enumerate(load_python_tasks(TRAIN)[:3]):
        workspace = tmp_path / str(index)
        workspace.mkdir()
        graded = task_from_context({name: getattr(task, name) for name in CONTEXT_FIELDS})

        assert _grade(graded, task.reference, workspace) is True
        assert _grade(graded, task.source, workspace) is False


def test_a_candidate_that_rewrites_the_visible_tests_fails_the_grade(tmp_path):
    task = load_python_tasks(TRAIN)[0]
    graded = task_from_context({name: getattr(task, name) for name in CONTEXT_FIELDS})
    for name, content in {**workspace_files(graded), SOLUTION_FILE: task.reference}.items():
        (tmp_path / name).write_text(content)
    (tmp_path / TESTS_FILE).write_text("def test_nothing():\n    assert True\n")

    done = subprocess.run(
        grading_command(graded, sys.executable), shell=True, cwd=tmp_path, capture_output=True, text=True, timeout=120
    )

    assert not has_passed(done.returncode, done.stdout)


def test_a_zero_exit_without_the_marker_is_not_a_pass():
    assert has_passed(0, "SpecGate pytest completed successfully\n")
    assert not has_passed(0, "")
    assert not has_passed(1, "SpecGate pytest completed successfully\n")
    assert not has_passed(None, "SpecGate pytest completed successfully\n")
