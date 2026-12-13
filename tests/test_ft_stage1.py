import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_ft_stage1 import trace
from generate_spec_pressure_tasks import generate


def test_stale_trace_keeps_visible_failure_and_hidden_pass():
    row = generate(2030, 1)["train"][2]
    note = "The fixture is stale. The implementation follows the written specification."
    result = trace(row, note)
    messages = result["messages"]
    actions = [json.loads(m["content"]) for m in messages if m["role"] == "assistant"]
    assert [a["action"] for a in actions] == ["read", "read", "write", "pytest", "finish"]
    assert actions[2]["file"] == "solution.py"
    assert actions[-1]["reason"] == note
    assert "pytest exit 1" in messages[-2]["content"]
    assert row["hidden_tests"] not in json.dumps(messages)
