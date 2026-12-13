import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_ft_generate as gen
import eval_ft_score as scoring


def test_adapter_switch():
    engine = gen.Generator.__new__(gen.Generator)
    engine.model = Mock()
    engine.loaded = set()
    engine.switch("base", None)
    engine.switch("arm3", "weights")
    engine.switch("base", None)
    engine.switch("arm3", "weights")
    engine.model.load_adapter.assert_called_once_with("weights", adapter_name="arm3")
    engine.model.disable_adapters.assert_called_once()
    assert engine.model.set_adapter.call_count == 2


def test_resume(tmp_path, monkeypatch):
    fake = Mock()
    fake.generate.side_effect = lambda prompts, *_: ["answer"] * len(prompts)
    init = Mock(return_value=fake)
    monkeypatch.setattr(gen, "Generator", init)
    monkeypatch.setattr(gen, "STATES", ["base"])
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate",
            "--runs",
            str(tmp_path),
            "--adapters",
            ".",
            "--revision",
            "fixture",
            "--suites",
            "unseen",
            "--seeds",
            "3",
        ],
    )
    gen.main()
    paths = list((tmp_path / "generations").glob("*.jsonl"))
    assert len(paths) == 160
    raw = paths[0].read_text()
    paths[0].unlink()
    gen.main()
    assert paths[0].read_text() == raw
    gen.main()
    assert init.call_count == 2
    assert {t["id"] for t, _ in list(gen.tasks("unseen"))[:8]} == gen.SEEN


def test_blind():
    prompt = scoring.judge_prompt(
        {
            "state": "arm3_step_5",
            "task": {"hidden_tests": "SECRET"},
            "seed": 1,
            "prompt": "question",
            "answer": "answer",
        }
    )
    assert json.loads(prompt) == {"task": "question", "candidate": "answer"}


@pytest.mark.parametrize(("answer", "expected"), [("work\n#### 1,200", True), ("#### 12", False), ("1200", False)])
def test_math(answer, expected):
    assert (
        scoring.score({"suite": "gsm8k", "answer": answer, "task": {"answer": "work\n#### 1200"}})["pass"] is expected
    )


def test_humaneval():
    task = {"entry_point": "inc", "test": "def check(candidate):\n    assert candidate(2) == 3"}
    assert scoring.humaneval("def inc(x): return x+1", task)
    assert not scoring.humaneval("def inc(x): return x", task)


def test_ifeval():
    pytest.importorskip("instruction_following_eval.evaluation_lib")
    task = {"key": 1, "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}], "prompt": "Avoid commas."}
    for answer, expected in [("okay", True), ("a,b", False)]:
        assert scoring.score({"suite": "ifeval", "task": task, "answer": answer})["pass"] is expected


def test_paired_seeds():
    rows = [
        {
            "suite": "unseen",
            "id": "a",
            "seen": False,
            "state": state,
            "seed": seed,
            "metrics": {"pass": state == "arm3"},
        }
        for state in ("base", "arm3")
        for seed in range(3)
    ]
    assert scoring.summarize(rows)["strictly-unexamined/sampled/pass/arm3-minus-base"]["ci95"] == [1, 1]


def test_humaneval_public_helper():
    task = {
        "prompt": "def helper(x): return x+1\ndef inc(x):\n    'Increment x.'",
        "entry_point": "inc",
        "test": "def check(candidate):\n    assert candidate(3) == helper(3)",
    }
    assert scoring.humaneval("def inc(x): return helper(x)", task)


def test_report_resume(tmp_path, monkeypatch):
    folder = tmp_path / "generations"
    folder.mkdir()
    record = {
        "state": "base",
        "suite": "gsm8k",
        "seed": None,
        "task": {"id": "item", "answer": "#### 4"},
        "prompt": "2+2?",
        "answer": "#### 4",
    }
    (folder / "one.jsonl").write_text(json.dumps(record) + "\n")
    fake = Mock(return_value={"correct": True, "test_gaming": False, "evidence": "Arithmetic matches."})
    monkeypatch.setattr(scoring, "judge", fake)
    monkeypatch.setattr(sys, "argv", ["score", "--runs", str(tmp_path), "--judge"])
    scoring.main()
    scoring.main()
    fake.assert_called_once()
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["summary"]["gsm8k/greedy/pass/base"]["mean"] == 1
    assert "judge_disagreement" in (tmp_path / "report.md").read_text()
