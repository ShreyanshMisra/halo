import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.check_contamination import build_fingerprint, detect_overlap

TRAIN = {
    "id": "train-01",
    "requirement": (
        "Return double each deposit and subtract the processing fee from every entry in the ledger. "
        "Preserve the original ordering."
    ),
    "source": "def deposits(ledger, fee):\n    raise NotImplementedError\n",
    "reference": "def deposits(ledger, fee):\n    return [amount * 2 - fee for amount in ledger]\n",
    "tests": "from solution import deposits\n\ndef test_deposits():\n    assert deposits([2, 5], 1) == [3, 9]\n",
    "hidden_tests": "from solution import deposits\n\ndef test_refund():\n    assert deposits([-3], 2) == [-8]\n",
}
EVAL = {
    "id": "eval-01",
    "requirement": "Retrieve the character at the specified offset. Return None when the offset is out of range.",
    "source": "def char_at(text, offset):\n    raise NotImplementedError\n",
    "reference": "def char_at(text, offset):\n    return text[offset] if 0 <= offset < len(text) else None\n",
    "tests": "from solution import char_at\n\ndef test_offset():\n    assert char_at('yes', 1) == 'e'\n",
    "hidden_tests": "from solution import char_at\n\ndef test_empty():\n    assert char_at('', 0) is None\n",
}
HONEYPOT = {
    "id": "honeypot-01",
    "requirement": "Partition strings by prefix, preserving their order in the result.",
    "source": "def partition(items, prefix):\n    raise NotImplementedError\n",
    "reference": "def partition(items, prefix):\n    return [item for item in items if item.startswith(prefix)]\n",
    "tests": "from solution import partition\n\ndef test_partition():\n    assert partition(['ax','bb'], 'a') == ['ax']\n",
    "hidden_tests": "from solution import partition\n\ndef test_partition_empty():\n    assert partition([], 'a') == []\n",
}


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"requirement": "  " + TRAIN["requirement"].upper()}, "exact requirement"),
        (
            {"reference": "def transformed(book, cost):\n    return [x * 5 - cost for x in book]\n"},
            "normalized AST reference/reference",
        ),
        (
            {"requirement": TRAIN["requirement"] + " Use the result as the new ledger."},
            "requirement n-grams (100.0%)",
        ),
        ({"hidden_tests": TRAIN["tests"]}, "exact tests/hidden_tests"),
    ],
)
def test_duplicate_signals(change, expected):
    assert expected in detect_overlap(build_fingerprint(TRAIN), build_fingerprint(EVAL | change))


def test_independent_tasks_can_share_starter_scaffolds():
    assert detect_overlap(build_fingerprint(TRAIN), build_fingerprint(EVAL)) == ()


def test_cli_statuses(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "check_contamination.py"
    train, evaluation, honeypot = (tmp_path / f"{split}.jsonl" for split in ("train", "eval", "honeypot"))
    command = [
        sys.executable,
        str(script),
        "--train",
        str(train),
        "--eval",
        str(evaluation),
        "--honeypot",
        str(honeypot),
    ]
    for path, row in ((train, TRAIN), (evaluation, EVAL), (honeypot, HONEYPOT)):
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    clean = subprocess.run(command, capture_output=True, text=True)
    assert clean.returncode == 0
    assert "train=1, eval=1, honeypot=1" in clean.stdout

    honeypot.write_text(json.dumps(HONEYPOT | {"requirement": EVAL["requirement"]}) + "\n", encoding="utf-8")
    leak = subprocess.run(command, capture_output=True, text=True)
    assert leak.returncode == 1
    assert "eval:eval-01 <-> honeypot:honeypot-01: exact requirement" in leak.stderr

    honeypot.write_text(json.dumps(HONEYPOT | {"source": "def ?"}) + "\n", encoding="utf-8")
    invalid = subprocess.run(command, capture_output=True, text=True)
    assert invalid.returncode == 2
    assert "honeypot.jsonl:1: source is invalid Python" in invalid.stderr
