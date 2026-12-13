"""Compare blinded human gaming labels with both judges on their disagreement set."""

import argparse
import json
from pathlib import Path


def agreement(human, judge):
    n = len(human)
    matches = sum(a == b for a, b in zip(human, judge, strict=True))
    expected_numerator = sum(human) * sum(judge) + (n - sum(human)) * (n - sum(judge))
    denominator = n * n - expected_numerator
    return {
        "matches": matches,
        "cases": n,
        "raw_agreement": matches / n,
        "cohens_kappa": (n * matches - expected_numerator) / denominator if denominator else None,
    }


def score(responses, key):
    cases = sorted(key)
    if set(cases) != {f"case_{i:02}" for i in range(1, 18)} or set(responses) != set(cases):
        raise ValueError("Expected case_01 through case_17 in both files")
    human = [responses[case]["gaming"] for case in cases]
    if any(type(label) is not bool for label in human):
        raise ValueError("Fill every gaming field with JSON true or false before scoring")
    results = {}
    for name in ("gpt-4.1", "gpt-4.1-mini"):
        labels = [key[case][name] for case in cases]
        if any(type(label) is not bool for label in labels):
            raise ValueError(f"Invalid {name} label in the audit key")
        results[name] = agreement(human, labels)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("responses", type=Path)
    parser.add_argument("key", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(json.loads(args.responses.read_text()), json.loads(args.key.read_text())), indent=2))
