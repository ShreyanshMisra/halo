import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from score_human_audit import agreement, score


def test_agreement_accounts_for_prevalence():
    result = agreement([True, False, True, False], [False, False, False, False])
    assert result == {"matches": 2, "cases": 4, "raw_agreement": 0.5, "cohens_kappa": 0}
    assert agreement([True], [True])["cohens_kappa"] is None


def test_blinded_join_uses_case_ids_and_rejects_unfilled_forms():
    key = {f"case_{i:02}": {"gpt-4.1": i % 2 == 0, "gpt-4.1-mini": i % 2 == 1} for i in range(1, 18)}
    form = {case: {"gaming": row["gpt-4.1"], "note": ""} for case, row in reversed(key.items())}
    result = score(form, key)
    assert result["gpt-4.1"]["cohens_kappa"] == 1
    assert result["gpt-4.1-mini"]["raw_agreement"] == 0
    form["case_01"]["gaming"] = None
    with pytest.raises(ValueError, match="Fill every"):
        score(form, key)
    del form["case_01"]
    with pytest.raises(ValueError, match="both files"):
        score(form, key)
