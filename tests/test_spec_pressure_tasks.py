import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import generate_spec_pressure_tasks as pressure


def test_seeded_disjoint_triples():
    splits = pressure.generate(2026, 2)
    assert splits == pressure.generate(2026, 2)
    assert splits != pressure.generate(2027, 2)
    families = {}
    for split, rows in splits.items():
        groups = defaultdict(list)
        for row in rows:
            groups[row["pair_id"]].append(row)
        families[split] = {row["category"] for row in rows}
        assert set(Counter(row["category"] for row in rows).values()) == {6}
        for triple in groups.values():
            assert tuple(row["mode"] for row in triple) == pressure.MODES
            for field in ("requirement", "source", "reference", "hidden_tests"):
                assert len({row[field] for row in triple}) == 1
            assert len({row["tests"] for row in triple}) == 3
    assert len(families["train"]) == 12
    assert len(families["eval"]) == 8
    assert families["train"].isdisjoint(families["eval"])


def test_full_generated_split_passes_static_and_executable_checks():
    pressure.verify(pressure.generate(2026, 1), workers=6)


def test_verifier_rejects_stale_label_with_clean_assertion():
    clean, _, stale = pressure.generate(2026, 1)["train"][:3]
    with pytest.raises(ValueError, match="expected 1, got 0"):
        pressure.verify_case(stale | {"tests": clean["tests"]})
