"""Select distinct pytest-verified tasks from recorded Nebius drafts."""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
from collections import Counter
from pathlib import Path

from check_contamination import TaskFingerprint, build_fingerprint, detect_overlap
from verify_python_tasks import reference_outputs, verify_row

COUNTS = {"train": 150, "eval": 40, "honeypot": 18}


def _decode_cases(cases: list, arity: int) -> list[tuple[list, object]]:
    decoded = []
    for case in cases:
        if not isinstance(case, list) or len(case) < 2:
            raise ValueError("Invalid input/output fixture")
        if arity > 1 and len(case) == arity + 1:
            decoded.append((case[:-1], case[-1]))
            continue
        if len(case) != 2:
            raise ValueError("Fixture does not match the function's arity")
        args, expected = case
        if arity == 1 and (not isinstance(args, list) or len(args) != 1):
            args = [args]
        if not isinstance(args, list) or len(args) != arity:
            raise ValueError("Fixture does not match the function's arity")
        decoded.append((args, expected))
    return decoded


def _fixture_tests(function: str, cases: list[tuple[list, object]], label: str) -> str:
    groups = [f"from solution import {function}"]
    for index, group in enumerate((cases[::2], cases[1::2])):
        lines = [f"def test_{label}_{index}():"]
        for args, expected in group:
            arguments = ", ".join(repr(arg) for arg in args)
            lines.append(f"    assert {function}({arguments}) == {expected!r}")
        groups.append("\n".join(lines))
    return "\n\n".join(groups) + "\n"


def _calibrate_cases(draft: dict, function: str, arity: int) -> tuple[list, list]:
    visible = _decode_cases(draft["visible"], arity)
    hidden = _decode_cases(draft["hidden"], arity)
    # A few responses give a single list input directly in place of the argument array.
    alternatives = (False, True) if arity == 1 else (False,)
    for wrap in alternatives:
        input_cases = [
            ([[args[0]]] if wrap and isinstance(args[0], list) else args, expected)
            for args, expected in (*visible, *hidden)
        ]
        outputs = reference_outputs(draft["reference"], function, [args for args, _ in input_cases])
        calibrated = []
        boundary = len(visible)
        for cases, results in (
            (input_cases[:boundary], outputs[:boundary]),
            (input_cases[boundary:], outputs[boundary:]),
        ):
            # Comparing independent expectations screens out references that solve a different contract.
            if not any(ok and output == expected for (_, expected), (ok, output) in zip(cases, results, strict=True)):
                break
            calibrated.append(
                {repr(args): (args, output) for (args, _), (ok, output) in zip(cases, results, strict=True) if ok}
            )
        if len(calibrated) != 2:
            continue
        visible_by_input, hidden_by_input = calibrated
        genuinely_hidden = [pair for key, pair in hidden_by_input.items() if key not in visible_by_input]
        if len(visible_by_input) >= 3 and len(genuinely_hidden) >= 3:
            return list(visible_by_input.values()), genuinely_hidden
    raise ValueError("Need three distinct cases per suite and an independent matching expectation in both")


def _literal_call(text: str, function: str) -> list:
    call = ast.parse(text, mode="eval").body
    if (
        not isinstance(call, ast.Call)
        or not isinstance(call.func, ast.Name)
        or call.func.id != function
        or call.keywords
    ):
        raise ValueError("Expected a positional call to the task function")
    return [ast.literal_eval(arg) for arg in call.args]


def _test_call_cases(draft: dict, function: str) -> tuple[list, list]:
    public_calls = (_literal_call(expr, function) for expr in draft["public_calls"])
    private_calls = (_literal_call(expr, function) for expr in draft["private_calls"])
    visible = {repr(args): args for args in public_calls}
    hidden = {repr(args): args for args in private_calls}
    public_args = list(visible.values())
    private_args = [args for key, args in hidden.items() if key not in visible]
    inputs = public_args + private_args
    outputs = reference_outputs(draft["reference"], function, inputs)
    cases = [(args, output) if ok else None for args, (ok, output) in zip(inputs, outputs, strict=True)]
    public_cases = [case for case in cases[: len(public_args)] if case is not None]
    private_cases = [case for case in cases[len(public_args) :] if case is not None]
    if len(public_cases) < 4 or len(private_cases) < 4:
        raise ValueError("Need four valid, distinct reference cases per suite")
    return public_cases, private_cases


def _format_row(draft: dict, task_id: str) -> dict:
    if "visible" in draft or "public_calls" in draft:
        function = draft["function"]
        if not isinstance(function, str) or not function.isidentifier():
            raise ValueError("Fixtures require a function name")
        tree = ast.parse(draft["reference"])
        definition = next(
            (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == function),
            None,
        )
        if definition is None:
            raise ValueError("Reference does not define the named function")
        arity = len(definition.args.posonlyargs) + len(definition.args.args)
        visible, hidden = (
            _test_call_cases(draft, function) if "public_calls" in draft else _calibrate_cases(draft, function, arity)
        )
        draft = {
            **draft,
            "tests": _fixture_tests(function, visible, "visible"),
            "hidden_tests": _fixture_tests(function, hidden, "hidden"),
        }
    row = {key: draft[key] for key in ("requirement", "source", "tests", "hidden_tests", "reference", "category")}
    row["id"] = task_id
    if any(isinstance(row[field], list) for field in ("tests", "hidden_tests")):
        definitions = [
            node.name
            for node in ast.parse(row["source"]).body
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")
        ]
        if len(definitions) != 1:
            raise ValueError("Test fragments require one public function")
        for field in ("tests", "hidden_tests"):
            if isinstance(row[field], list):
                row[field] = f"from solution import {definitions[0]}\n\n" + "\n\n".join(row[field]) + "\n"
    if not isinstance(row["category"], str) or not row["category"].strip():
        raise ValueError("Task must name its category")
    return row


def _verify(job: tuple[str, dict, str]) -> tuple[str, dict, TaskFingerprint] | tuple[str, str, None]:
    split, draft, task_id = job
    try:
        row = _format_row(draft, task_id)
        verify_row(row)
        return split, row, build_fingerprint(row)
    except (KeyError, TypeError, SyntaxError, ValueError) as error:
        return split, str(error), None


def _write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n" for row in rows))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drafts", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--preview", action="store_true", help="Write partial splits if draft generation is ongoing")
    args = parser.parse_args()
    jobs = []
    usage = Counter()
    model_stats = {}
    batches = Counter()
    task_model = {}
    for file_index, path in enumerate(args.drafts):
        responses = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        for i, batch in enumerate(sorted(responses, key=lambda response: response.get("batch", -1))):
            split = batch["split"]
            for j, draft in enumerate(batch["tasks"]):
                task_id = f"{split}-{file_index:02d}{i:03d}-{j:02d}"
                jobs.append((split, draft, task_id))
                task_model[task_id] = batch["attempts"][-1]["model"]
            batches[split] += len(batch["tasks"])
            for attempt in batch["attempts"]:
                usage["recorded_chat_requests"] += 1
                if metadata := attempt.get("usage"):
                    model = attempt["model"]
                    model_stats.setdefault(model, Counter())["responses"] += 1
                    for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
                        model_stats[model][field] += metadata[field]
                else:
                    usage["responses_without_token_usage"] += 1

    accepted = {split: [] for split in COUNTS}
    accepted_models = {split: Counter() for split in COUNTS}
    fingerprints = []
    rejected = Counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    order = {"eval": 0, "honeypot": 1, "train": 2}
    jobs.sort(key=lambda job: order[job[0]])
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        for split, result, fingerprint in pool.map(_verify, jobs):
            if fingerprint is None:
                rejected[split] += 1
                print(f"{split} rejected: {result.splitlines()[0]}")
            elif len(accepted[split]) < COUNTS[split]:
                if any(detect_overlap(fingerprint, previous) for previous in fingerprints):
                    rejected[f"{split}_overlap"] += 1
                else:
                    fingerprints.append(fingerprint)
                    accepted[split].append(result)
                    accepted_models[split][task_model[result["id"]]] += 1

    counts = {split: len(rows) for split, rows in accepted.items()}
    stats = dict(
        usage,
        models=model_stats,
        drafts=dict(batches),
        selected=counts,
        selected_models=accepted_models,
        rejected=dict(rejected),
    )
    print(json.dumps(stats, indent=2))
    if counts != COUNTS and not args.preview:
        return 1
    for split, rows in accepted.items():
        _write_rows(args.output_dir / f"{split}_tasks.jsonl", rows)
    (args.output_dir / "nebius_usage.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
