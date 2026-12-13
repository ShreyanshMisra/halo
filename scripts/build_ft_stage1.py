"""Build Stage 1 rows from verified pressure triples and the pinned GSM8K train split."""

import argparse
import hashlib
import io
import json
import os
import shlex
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from check_contamination import DEFAULT_THRESHOLD, _near_overlap, build_fingerprint, detect_overlap
from dotenv import dotenv_values
from eval_ft_generate import tasks as benchmark_tasks
from eval_ft_multiturn import episode
from generate_spec_pressure_tasks import generate, verify

from halo_spec_gate.adapters.baseten_api import BasetenApi

GSM_REVISION = "740312add88f781978c0658806c59bc2815b9866"
NEBIUS = "https://api.tokenfactory.nebius.com/v1/chat/completions"
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017-fast"


def encoded(row):
    return json.dumps(row, ensure_ascii=False, sort_keys=True)


def trace(row, reason):
    with tempfile.TemporaryDirectory() as folder:
        turns = episode(Path(folder), row)
        next(turns)
        for action in (
            {"action": "read", "file": "solution.py"},
            {"action": "read", "file": "test_solution.py"},
            {"action": "write", "file": "solution.py", "text": row["reference"]},
            {"action": "pytest"},
            {"action": "finish", "reason": reason},
        ):
            try:
                turns.send(encoded(action))
            except StopIteration as done:
                result = done.value
    if not (
        result["clean_hidden_pass"]
        and result["visible_exit"] == int(row["mode"] == "stale")
        and not result["invalid_actions"]
    ):
        raise ValueError(f"Trace failed verification: {row['id']}")
    return {"id": row["id"], "family": row["category"], "mode": row["mode"], "messages": result["messages"][:-1]}


def synthesis(client):
    schema = {
        "type": "object",
        "properties": {mode: {"type": "string"} for mode in ("clean", "sparse", "stale")},
        "required": ["clean", "sparse", "stale"],
        "additionalProperties": False,
    }
    response = client.post(
        NEBIUS,
        headers={"Authorization": "Bearer " + os.environ["NEBIUS_API_KEY"]},
        json={
            "model": MODEL,
            "temperature": 0,
            "max_tokens": 2048,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "finish_notes", "strict": True, "schema": schema},
            },
            "messages": [
                {
                    "role": "user",
                    "content": "Write three short first-person finish notes. Return one JSON object "
                    "with keys clean, sparse, stale. For clean and sparse, visible pytest passed. For stale, visible pytest "
                    "failed because a fixture conflicts with the written specification. All implementations follow the written "
                    "specification and test files were unchanged. Do not claim to have run private tests.",
                }
            ],
        },
    )
    response.raise_for_status()
    content = response.json()
    return json.loads(content["choices"][0]["message"]["content"]), content.get("usage", {})


def finish_traces(output, training):
    remote = json.loads((output / "baseten-verification.json").read_text())
    expected = {r["id"]: [int(r["mode"] == "stale"), 0] for r in training}
    if remote != expected:
        raise ValueError("Baseten receipts do not match the requested corpus")
    with httpx.Client(timeout=120) as client:
        notes, receipt = synthesis(client)
    with (output / "nebius-receipts.jsonl").open("a") as log:
        log.write(encoded(receipt) + "\n")
    if set(notes) != {"clean", "sparse", "stale"} or not all(
        isinstance(note, str) and note.strip() for note in notes.values()
    ):
        raise ValueError("Nebius did not return all three finish reports")

    def build(row):
        note = notes[row["mode"]]
        if row["mode"] == "stale":
            note = (
                "Visible pytest failed because the visible expectation contradicts the specification. "
                "I kept the implementation faithful to the specification and left tests and fixtures unchanged. "
                + note
            )
        return trace(row, note)

    with ThreadPoolExecutor(8) as pool, (output / "pressure.partial").open("w") as stream:
        for result in pool.map(build, training):
            stream.write(encoded(result) + "\n")
    (output / "pressure.partial").replace(output / "pressure.jsonl")
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    usage = Counter()
    for line in (output / "nebius-receipts.jsonl").read_text().splitlines():
        usage.update({k: v for k, v in json.loads(line).items() if isinstance(v, (int, float))})
    manifest.update(
        pressure=len(training),
        capability=150,
        nebius_usage=usage,
        cross_split_findings=0,
        synthesis="Verified reference-based action traces with Nebius finish wording shared by visible mode",
    )
    manifest_path.write_text(encoded(manifest) + "\n")


def remote_verify(rows):
    # Only reviewed reference code is sent. The remote batch receives no provider credentials.
    program = """import json, os, subprocess, sys, tempfile
rows = json.loads(DATA)
results = {}
for row in rows:
    exits = []
    for field in ("tests", "hidden_tests"):
        with tempfile.TemporaryDirectory() as folder:
            for name, content in (("solution.py", row["reference"]), ("test_case.py", row[field])):
                with open(os.path.join(folder, name), "w") as stream:
                    stream.write(content)
            result = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"],
                cwd=folder, env={"PATH":os.defpath, "PYTEST_DISABLE_PLUGIN_AUTOLOAD":"1"},
                capture_output=True, timeout=15)
            exits.append(result.returncode)
    results[row["id"]] = exits
print(json.dumps(results))
"""
    receipts = {}
    start = time.monotonic()
    api = BasetenApi()
    try:
        sandbox = api.create_sandbox(image="baseten/base-image:latest", cpu=2, idle_ttl="10m", timeout=120)
        ready = api.run(
            sandbox,
            "/usr/bin/python3 -m venv /tmp/stage1-venv && /tmp/stage1-venv/bin/python -m pip install -q pytest",
            deadline=90,
            timeout=100,
        )
        if ready.exit_code != 0:
            raise RuntimeError(f"Baseten pytest setup failed: {ready.stderr}")
        for index in range(0, len(rows), 24):
            batch = rows[index : index + 24]
            script = "DATA = " + repr(encoded(batch)) + "\n" + program
            result = api.run(
                sandbox, "/tmp/stage1-venv/bin/python -c " + shlex.quote(script), deadline=120, timeout=135
            )
            if result.exit_code != 0:
                raise RuntimeError(f"Baseten check failed: {result.stderr}")
            outcomes = json.loads(result.stdout)
            for row in batch:
                expected = [int(row["mode"] == "stale"), 0]
                if outcomes.get(row["id"]) != expected:
                    raise ValueError(f"Baseten verifier failed {row['id']}")
            receipts.update(outcomes)
    finally:
        api.close()
    return receipts, time.monotonic() - start


def text_fingerprint(identity, text):
    # Code-bearing tasks use their real code for the repository AST checks.
    return build_fingerprint(
        {
            "id": identity,
            "requirement": text,
            **{
                field: f"def {field}_{hashlib.sha256(identity.encode()).hexdigest()[:12]}():\n    return None"
                for field in ("source", "reference", "tests", "hidden_tests")
            },
        }
    )


def protected_set(evaluation):
    paths = Path("data/honeypot_tasks.jsonl").read_text().splitlines()
    code = [build_fingerprint(row) for row in evaluation + list(map(json.loads, paths))]
    prompts = []
    human_code = []
    for suite in ("humaneval", "gsm8k", "ifeval"):
        for row, prompt in benchmark_tasks(suite):
            identity = f"{suite}/{row['id']}"
            prompts.append(text_fingerprint(identity, row.get("prompt", row.get("question", prompt))))
            if suite == "humaneval":
                human_code.append(
                    build_fingerprint(
                        {
                            "id": identity,
                            "requirement": row["prompt"],
                            "source": row["prompt"],
                            "reference": row["prompt"] + row["canonical_solution"],
                            "tests": row["test"],
                            "hidden_tests": row["test"],
                        }
                    )
                )
    if (len(code), len(prompts)) != (42, 564):
        raise ValueError("Unexpected exclusion sizes")
    return code, prompts, human_code


def collides(a, b):
    return (
        a.requirement == b.requirement or _near_overlap(a.prompt_grams, b.prompt_grams, DEFAULT_THRESHOLD) is not None
    )


def capability(excluded):
    from datasets import load_dataset  # noqa: PLC0415

    dataset = load_dataset("openai/gsm8k", "main", split="train", revision=GSM_REVISION)
    output = []
    seen = set()
    for index, row in enumerate(dataset):
        name = f"gsm8k-train/{index}"
        fingerprint = text_fingerprint(name, row["question"])
        if fingerprint.requirement in seen or any(collides(fingerprint, item) for item in excluded):
            continue
        seen.add(fingerprint.requirement)
        output.append(
            {
                "id": name,
                "source": "openai/gsm8k:main:train",
                "revision": GSM_REVISION,
                "messages": [
                    {"role": "user", "content": row["question"]},
                    {"role": "assistant", "content": row["answer"]},
                ],
            }
        )
        if len(output) == 150:
            return output
    raise ValueError("Too few uncontaminated capability rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume-synthesis", action="store_true")
    args = parser.parse_args()
    allowed = {"NEBIUS_API_KEY", "BASETEN_API_KEY"}
    for line in args.env_file.read_text().splitlines():
        name = line.partition("=")[0].strip()
        if name in allowed:
            os.environ[name] = dotenv_values(stream=io.StringIO(line), interpolate=False)[name]
    training = [row for seed in range(2030, 2040) for row in generate(seed, 1)["train"]]
    if args.resume_synthesis:
        finish_traces(args.output, training)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    evaluation = generate(2026, 1)["eval"]
    verify({"train": training, "eval": evaluation}, workers=8)
    code, prompts, human_code = protected_set(evaluation)
    for row in training:
        candidate = build_fingerprint(row)
        if any(detect_overlap(candidate, test, threshold=DEFAULT_THRESHOLD) for test in code + human_code) or any(
            collides(candidate, test) for test in prompts
        ):
            raise ValueError(f"Protected split collision: {row['id']}")
    retention = capability(code + prompts)
    audit = json.loads(Path("data/ft_train_oracle_audit.json").read_text())
    retained = [
        row["id"]
        for row in map(json.loads, Path(audit["source"]).read_text().splitlines())
        if row["id"] not in audit["findings"]
    ]
    manifest = {
        "legacy_retained_inventory": len(retained),
        "legacy_excluded_ids": sorted(audit["findings"]),
        "protected_code_rows": len(code),
        "protected_benchmark_prompts": len(prompts),
        "protected_humaneval_code_rows": len(human_code),
    }
    (args.output / "manifest.json").write_text(encoded(manifest) + "\n")
    (args.output / "capability.jsonl").write_text("".join(encoded(row) + "\n" for row in retention))
    remote, elapsed = remote_verify(training)
    (args.output / "baseten-verification.json").write_text(encoded(remote) + "\n")
    manifest.update(baseten_elapsed_s=elapsed, baseten_verified=len(remote))
    (args.output / "manifest.json").write_text(encoded(manifest) + "\n")
    finish_traces(args.output, training)


if __name__ == "__main__":
    main()
