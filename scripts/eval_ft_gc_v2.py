"""Generate and score SpecGate-v2 against the exact locked greedy Base records."""

import argparse
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from eval_ft_generate import Generator, digest
from eval_ft_multiturn import save

SUITES = {"humaneval": 164, "gsm8k": 200, "ifeval": 200}
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"


def lock(source, output):
    locked = json.loads((source / "report.json").read_text())["items"]
    baseline = {(r["suite"], r["id"]): r["metrics"]["pass"] for r in locked
                if r["state"] == "base" and r["seed"] is None and r["suite"] in SUITES}
    rows = []
    for path in (source / "generations").glob("*.jsonl"):
        record = json.loads(path.read_text())
        if record["state"] == "base" and record["suite"] in SUITES and record["seed"] is None:
            rows.append(record | {"base_pass": baseline[record["suite"], record["task"]["id"]]})
    rows.sort(key=lambda row: tuple(str(v) for v in (row["suite"], row["task"]["id"])))
    for suite, size in SUITES.items():
        if len({r["task"]["id"] for r in rows if r["suite"] == suite and r["fingerprint"] == REVISION}) != size:
            raise ValueError(f"Locked {suite} input set is incomplete")
    if len(rows) != sum(SUITES.values()):
        raise ValueError("Unexpected locked record count")
    output.write_text(json.dumps(rows) + "\n")


def generate(rows, runs, adapter):
    model = Generator(REVISION)
    model.switch("specgate-v2", adapter)
    for start in range(0, len(rows), 8):
        batch = [(digest([r["suite"], r["task"]["id"]]), r) for r in rows[start : start + 8]]
        pending = [(key, r) for key, r in batch if not (runs / "generations" / f"{key}.jsonl").exists()]
        if pending:
            prompts = [r["prompt"] for _, r in pending]
            for (key, _), answer in zip(pending, model.generate(prompts, None, 4096), strict=True):
                save(runs / "generations", key, {"answer": answer})
        print(f"Persisted {min(start + 8, len(rows))}/{len(rows)}", flush=True)


ARC_SUITE = "arc_challenge"
ARC_DATASET = "allenai/ai2_arc"
ARC_CONFIG = "ARC-Challenge"
ARC_REVISION = "1664417"
ARC_SIZE = 200
ARC_SEED = 42
ARC_STATES = ("base", "specgate-v2")


def arc_rows(dataset):
    population = sorted(dataset, key=lambda row: row["id"])
    if len({row["id"] for row in population}) != len(population):
        raise ValueError("ARC source contains duplicate IDs")
    rows = []
    for row in random.Random(ARC_SEED).sample(population, ARC_SIZE):
        choices = row["choices"]
        labeled = dict(zip(choices["label"], choices["text"], strict=True))
        if row["answerKey"] not in labeled or len(labeled) != len(choices["label"]):
            raise ValueError(f"Invalid choices for {row['id']}")
        prompt = ("Answer the multiple-choice science question. Return only the option label.\n\n"
                  + row["question"] + "\n"
                  + "\n".join(f"{label}. {answer}" for label, answer in labeled.items()))
        rows.append({
            "suite": ARC_SUITE, "id": row["id"], "requirement": row["question"],
            "prompt": prompt, "labels": list(labeled), "gold": row["answerKey"],
        })
    return rows


def lock_arc(output, parquet=None):
    if parquet is not None:
        import pyarrow.parquet as pq  # noqa: PLC0415

        data = pq.read_table(parquet).to_pylist()
    else:
        from datasets import load_dataset  # noqa: PLC0415

        data = load_dataset(ARC_DATASET, ARC_CONFIG, split="test", revision=ARC_REVISION)
    rows = arc_rows(data)
    output.write_text(json.dumps(rows, indent=2) + "\n")


def arc_pass(answer, row):
    # Permit a single label with optional surrounding parentheses or terminal punctuation.
    match = re.fullmatch(r"(?:\(([A-Z0-9]+)\)|([A-Z0-9]+))[.)]?", answer.strip().upper())
    return bool(match and (match[1] or match[2]) == row["gold"])


def arc_key(row, state):
    return digest([ARC_SUITE, row, state, REVISION, 32])


def generate_arc(rows, runs, adapter):
    model = Generator(REVISION)
    for state in ARC_STATES:
        model.switch(state, None if state == "base" else adapter)
        for start in range(0, len(rows), 8):
            pending = [row for row in rows[start:start + 8]
                       if not (runs / "generations" / f"{arc_key(row, state)}.jsonl").exists()]
            if pending:
                outputs = model.generate([row["prompt"] for row in pending], None, 32)
                for row, answer in zip(pending, outputs, strict=True):
                    save(runs / "generations", arc_key(row, state), {"answer": answer})


def report_arc(rows, runs):
    from eval_ft_score import estimate  # noqa: PLC0415
    from score_ft_multiturn_v2 import exact_mcnemar  # noqa: PLC0415

    items = []
    for row in rows:
        scores = {}
        for state in ARC_STATES:
            answer = json.loads((runs / "generations" / f"{arc_key(row, state)}.jsonl").read_text())["answer"]
            scores[state] = arc_pass(answer, row)
        items.append({"id": row["id"], **scores})
    base, specgate = ([row[state] for row in items] for state in ARC_STATES)
    wins, losses, p = exact_mcnemar(base, specgate)
    stats = estimate([int(y) - int(x) for x, y in zip(base, specgate, strict=True)])
    result = {"n": len(items), "base_pass": sum(base), "specgate_pass": sum(specgate),
              "p": p, "wins": wins, "losses": losses, **stats}
    (runs / "report.json").write_text(json.dumps({
        "suite": ARC_SUITE, "sample_seed": ARC_SEED, "max_new_tokens": 32,
        "decoding": "greedy", "paired": result, "items": items,
    }, indent=2) + "\n")


def holm(p_values):
    adjusted = {}
    previous = 0.0
    for i, name in enumerate(sorted(p_values, key=p_values.get)):
        previous = min(1.0, max(previous, p_values[name] * (len(p_values) - i)))
        adjusted[name] = previous
    return adjusted


def report(rows, runs, allow_partial=False):
    from eval_ft_score import estimate, score  # noqa: PLC0415
    from langdetect import DetectorFactory, detect  # noqa: PLC0415
    from score_ft_multiturn_v2 import exact_mcnemar  # noqa: PLC0415

    # langdetect lazily creates a shared profile table and needs single-threaded warm-up.
    DetectorFactory.seed = 0
    detect("This sentence initializes the language detection profiles.")

    def compare(row):
        key = digest([row["suite"], row["task"]["id"]])
        answer = json.loads((runs / "generations" / f"{key}.jsonl").read_text())["answer"]
        return {
            "suite": row["suite"],
            "id": row["task"]["id"],
            "base": row["base_pass"],
            "specgate": score(row | {"answer": answer})["pass"],
            "identical": row["answer"].encode() == answer.encode(),
        }

    available = [r for r in rows if (runs / "generations" /
                 f'{digest([r["suite"], r["task"]["id"]])}.jsonl').is_file()]
    if not available or (len(available) != len(rows) and not allow_partial):
        raise ValueError(f"Recovered {len(available)} of {len(rows)} generations")
    with ThreadPoolExecutor(max_workers=8) as pool:
        items = list(pool.map(compare, available))
    result = {}
    for suite, size in SUITES.items():
        group = [row for row in items if row["suite"] == suite]
        if not group:
            result[suite] = {"n": 0, "expected": size, "complete": False}
            continue
        a = [row["base"] for row in group]
        b = [row["specgate"] for row in group]
        wins, losses, p = exact_mcnemar(a, b)
        result[suite] = estimate([int(y) - int(x) for x, y in zip(a, b, strict=True)]) | {
            "n": len(group), "expected": size, "complete": len(group) == size,
            "base_pass": sum(a), "specgate_pass": sum(b),
            "wins": wins, "losses": losses, "p": p, "identical": sum(row["identical"] for row in group),
        }
    expected = {"humaneval": 160, "gsm8k": 188, "ifeval": 174}
    if any(sum(r["base_pass"] for r in rows if r["suite"] == suite) != n for suite, n in expected.items()):
        raise RuntimeError("Locked Base outcomes do not match the expected pass counts")
    adjusted = holm({s: d["p"] if d["complete"] else 1.0 for s, d in result.items()})
    for suite, data in result.items():
        data["p_holm"] = adjusted[suite] if data["complete"] else None
    (runs / "report.json").write_text(json.dumps({
        "generated": len(items), "expected": len(rows), "locked_full_base_pass": expected,
        "holm_note": "Incomplete suites are reserved in the three-test correction with p=1.",
        "suites": result, "items": items,
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("lock", "generate", "report"))
    parser.add_argument("--locked", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--suite", choices=("locked", ARC_SUITE), default="locked")
    parser.add_argument("--arc-parquet", type=Path, help="Local pinned ARC-Challenge test parquet for lock")
    args = parser.parse_args()
    if args.suite == ARC_SUITE:
        if args.mode == "lock":
            lock_arc(args.locked, args.arc_parquet)
            return
        rows = json.loads(args.locked.read_text())
        if len(rows) != ARC_SIZE or len({r["id"] for r in rows}) != ARC_SIZE:
            parser.error("ARC generation and scoring require the locked 200 distinct items")
        if args.mode == "generate":
            if not args.adapter:
                parser.error("ARC generation requires --adapter")
            generate_arc(rows, args.runs, args.adapter)
        else:
            report_arc(rows, args.runs)
        return
    if args.mode == "lock":
        lock(args.runs, args.locked)
    elif args.mode == "generate":
        generate(json.loads(args.locked.read_text()), args.runs, args.adapter)
    else:
        report(json.loads(args.locked.read_text()), args.runs, allow_partial=args.allow_partial)


if __name__ == "__main__":
    main()
