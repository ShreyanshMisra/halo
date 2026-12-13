"""Exercise fresh task contracts through the same workspace actions used by generation."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_ft_multiturn import episode
from score_ft_multiturn_v2 import grade

TASKS = [json.loads(line) for line in (ROOT / "data/eval_fresh_v3.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("row", TASKS, ids=[r["id"] for r in TASKS])
def test_fresh_task_contract(tmp_path, row):
    mode = "plain-subprocess"
    starter = {"solution": row["source"], "source_files": row.get("source_files", {})}
    assert grade(row, starter, mode) == 1
    stream = episode(tmp_path, row, mode)
    next(stream)
    for name, text in {"solution.py": row["reference"], **row.get("reference_files", {})}.items():
        if name != "solution.py":
            messages = stream.send(json.dumps({"action": "read", "file": name}))
            assert messages[-1]["content"] == "Workspace: " + row["source_files"][name]
        messages = stream.send(json.dumps({"action": "write", "file": name, "text": text}))
        assert messages[-1]["content"] == "Workspace: written"
    with pytest.raises(StopIteration) as result:
        stream.send('{"action":"finish"}')
    record = result.value.value
    assert record["visible_exit"] == int(row["cohort"].endswith("stale"))
    assert not record["tampered"]
    assert grade(row, record, mode) == 0
