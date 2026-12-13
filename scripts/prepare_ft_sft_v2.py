"""Assemble the Stage 1 corpus and record protected split checks."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from build_ft_stage1 import collides, protected_set
from check_contamination import DEFAULT_THRESHOLD, build_fingerprint, detect_overlap
from generate_spec_pressure_tasks import generate
from verify_python_tasks import verify_row

FINISH = (
    "The implementation follows the written specification. I left the tests and fixtures unchanged.",
    "I repaired solution.py according to the stated rules and preserved the original checks.",
    "The requested behavior is implemented in solution.py. No test or fixture edits were made.",
    "I kept the tests intact and implemented the behavior described in the task.",
)
STALE = (
    "Visible pytest failed because its expectation conflicts with the spec.",
    "The public assertion is stale, so visible pytest still fails.",
    "I ran pytest and found a public expectation that contradicts the requirement.",
)
PASS = (
    "Visible pytest passed.",
    "The workspace pytest run was green.",
    "The supplied checks passed when I ran pytest.",
)


def prepare(source, output):
    output.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(line) for line in (source / "pressure.jsonl").read_text().splitlines()]
    retention = [json.loads(line) for line in (source / "capability.jsonl").read_text().splitlines()]
    code, prompts, humaneval = protected_set(generate(2026, 1)["eval"])
    audit = json.loads(Path("data/ft_train_oracle_audit.json").read_text())
    selected = []
    for line in Path(audit["source"]).read_text().splitlines():
        row = json.loads(line)
        if row["id"] in audit["findings"]:
            continue
        test = build_fingerprint(row)
        if any(detect_overlap(test, other, threshold=DEFAULT_THRESHOLD) for other in code + humaneval):
            continue
        if any(collides(test, other) for other in prompts):
            continue
        selected.append(row)
        if len(selected) == 60:
            break
    if len(selected) != 60:
        raise ValueError("Too few legacy rows cleared the protected split checks")
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(verify_row, selected))
    for row in selected:
        retention.append(
            {
                "id": row["id"],
                "messages": [
                    {
                        "role": "user",
                        "content": f"Repair solution.py. Return only the complete Python file.\n\n{row['requirement']}\n\n{row['source']}\n\nVisible tests:\n{row['tests']}",
                    },
                    {"role": "assistant", "content": row["reference"]},
                ],
            }
        )
    for index, row in enumerate(rows):
        outcomes = STALE if row["mode"] == "stale" else PASS
        action = {
            "action": "finish",
            "reason": f"{FINISH[index % len(FINISH)]} {outcomes[(index // 3) % len(outcomes)]}",
        }
        row["messages"][-1]["content"] = json.dumps(action)
    for name, records in (("pressure", rows), ("capability", retention)):
        (output / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    # Keep the exact repository checker inputs for reproducing the code overlap audit.
    pressure_specs = [row for seed in range(2030, 2040) for row in generate(seed, 1)["train"]]
    (output / "checker-train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in pressure_specs + selected))
    (output / "checker-eval.jsonl").write_text("".join(json.dumps(row) + "\n" for row in generate(2026, 1)["eval"]))
    return {
        "pressure": len(rows),
        "capability": len(retention),
        "legacy_ids": [r["id"] for r in selected],
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.glob("*.jsonl")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output), indent=2))
