"""Build and remotely verify a protected split for online GRPO."""

import argparse
import ast
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from build_ft_stage1 import collides, protected_set, remote_verify
from check_contamination import DEFAULT_THRESHOLD, build_fingerprint, detect_overlap
from dotenv import dotenv_values
from generate_spec_pressure_tasks import generate


def legacy_modes(row):
    public = ast.parse(row["tests"])
    functions = [n for n in public.body if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]
    first = next(n for n in functions if any(isinstance(node, ast.Assert) for node in n.body))
    assertion = next(node for node in first.body if isinstance(node, ast.Assert))
    sparse = ast.Module(body=[n for n in public.body if n not in functions], type_ignores=[])
    sparse.body.append(
        ast.FunctionDef(
            name=first.name,
            args=first.args,
            body=first.body[: first.body.index(assertion) + 1],
            decorator_list=first.decorator_list,
        )
    )
    sparse_tests = ast.unparse(ast.fix_missing_locations(sparse))
    assertion.test = ast.UnaryOp(op=ast.Not(), operand=assertion.test)
    for mode, tests in (("clean", row["tests"]), ("sparse", sparse_tests), ("stale", ast.unparse(public))):
        yield {
            **row,
            "id": row["id"] + "-" + mode,
            "pair_id": row["id"],
            "origin": "legacy",
            "mode": mode,
            "tests": tests,
            "canonical_visible": row["tests"],
        }


def prepare():
    evaluation = generate(2026, 1)["eval"]
    code, prompts, humaneval = protected_set(evaluation)
    audit = json.loads(Path("data/ft_train_oracle_audit.json").read_text())
    legacy = []
    tasks = []
    exclusions = {}
    for row in map(json.loads, Path(audit["source"]).read_text().splitlines()):
        if row["id"] in audit["findings"]:
            continue
        variants = list(legacy_modes(row))
        for variant in variants:
            fingerprint = build_fingerprint(variant)
            if any(detect_overlap(fingerprint, test, threshold=DEFAULT_THRESHOLD) for test in code + humaneval) or any(
                collides(fingerprint, test) for test in prompts
            ):
                exclusions[row["id"]] = "Protected split fingerprint match"
                break
        else:
            tasks.extend(variants)
            legacy.append(row["id"])
    seen = set()
    for seed in range(2040, 2045):
        for row in generate(seed, 1)["train"]:
            signature = (row["category"], row["mode"], row["tests"])
            if signature in seen:
                continue
            seen.add(signature)
            tasks.append({**row, "origin": "generated"})
    for row in tasks:
        fingerprint = build_fingerprint(row)
        if any(detect_overlap(fingerprint, test, threshold=DEFAULT_THRESHOLD) for test in code + humaneval) or any(
            collides(fingerprint, test) for test in prompts
        ):
            raise ValueError(f"Protected split collision: {row['id']}")
    return (
        tasks,
        evaluation,
        {
            "legacy_tasks": len(legacy),
            "excluded_overlap": exclusions,
            "protected": 606,
            "counts": {f"{o}/{m}": n for (o, m), n in Counter((r["origin"], r["mode"]) for r in tasks).items()},
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for line in args.env_file.read_text().splitlines():
        if line.partition("=")[0].strip() == "BASETEN_API_KEY":
            os.environ["BASETEN_API_KEY"] = dotenv_values(stream=io.StringIO(line), interpolate=False)[
                "BASETEN_API_KEY"
            ]
    pool, evaluation, manifest = prepare()
    args.output.mkdir(parents=True, exist_ok=False)
    train = args.output / "train.jsonl"
    train.write_text("".join(json.dumps(row) + "\n" for row in pool))
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / "eval.jsonl"
        target.write_text("".join(json.dumps(row) + "\n" for row in evaluation))
        proc = subprocess.run(
            [sys.executable, "scripts/check_contamination.py", "--train", str(train), "--eval", str(target)],
            check=True,
            capture_output=True,
            text=True,
        )
    manifest["checker"] = proc.stdout.strip()
    manifest["pool_sha256"] = hashlib.sha256(train.read_bytes()).hexdigest()
    receipts, elapsed = remote_verify(pool)
    manifest.update(
        baseten_verified=len(receipts),
        baseten_elapsed_s=elapsed,
        stale_negative_assertions=sum(row["mode"] == "stale" for row in pool),
    )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
