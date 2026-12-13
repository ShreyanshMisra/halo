"""Build local, source-backed competition artifacts and reject secret-bearing exports."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tarfile
from decimal import Decimal
from pathlib import Path

from eval_ft_multiturn import evaluation_tasks

HUB_ARTIFACTS = {
    "model": "https://huggingface.co/shreyansh6/gemma-4-26b-a4b-specgate-v2-lora",
    "dataset": "https://huggingface.co/datasets/shreyansh6/halo-specgate-v2-tasks",
    "trajectories": "https://huggingface.co/datasets/shreyansh6/halo-specgate-trajectories",
}
TOKEN_PATTERNS = (
    rb"\b(?:hf_[A-Za-z0-9]{25,}|sk-(?:proj-|or-v1-|ant-api\d+-)?[A-Za-z0-9_-]{20,})\b",
    rb"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AIza[A-Za-z0-9_-]{30,})\b",
    rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
    rb"\beyJ[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]{12,}\b",
    rb"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    rb"(?i)\b(?:https?|ssh)://[^/\s:@]+:[^/\s@]+@",
    rb"(?i)\bbearer[ \t]+[a-z0-9_.-]{24,}\b",
    rb"(?i)\b(?:[A-Z][A-Z0-9_]*(?:API_KEY|TOKEN_SECRET|PASSWORD|ACCESS_TOKEN))"
    rb"""["']?[ \t]*[:=][ \t]*["']?[A-Za-z0-9_./+=-]{20,}""",
)


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def literal_values(files):
    values = set()
    for path in files:
        for line in path.read_text().splitlines():
            name, sep, value = line.strip().removeprefix("export ").partition("=")
            if sep and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                value = value.strip().strip("'\042")
                if value:
                    values.update((value.encode(), json.dumps(value)[1:-1].encode()))
    return sorted(values, key=len, reverse=True)


def scan_bytes(data, values):
    return next(("dotenv literal" for value in values if value in data),
                next(("credential pattern" for rule in TOKEN_PATTERNS if re.search(rule, data)), None))


def scan_tree(folder, values):
    count = 0
    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue
        if path.is_symlink():
            raise ValueError(f"Symlink in staging: {path.name}")
        data = path.read_bytes()
        if hit := scan_bytes(data, values):
            raise ValueError(f"{hit} in {path.relative_to(folder)}")
        if path.suffix == ".json":
            json.loads(data)
        elif path.suffix == ".jsonl":
            for line in data.splitlines():
                json.loads(line)
        elif path.name.endswith(".tar.gz"):
            with tarfile.open(path, "r:gz") as archive:
                for item in archive:
                    if not item.isfile() and not item.isdir():
                        raise ValueError("Unexpected archive entry")
                    if item.isfile() and (hit := scan_bytes(archive.extractfile(item).read(), values)):
                        raise ValueError(f"{hit} in archive member {item.name}")
        count += 1
    return count


def opt_bundle(results):
    base = results / "opt_gemma_hf_base_3step_v2"
    head = results / "opt_gemma_hf_head_3step_v4"
    comparison = read(base / "base_vs_head_summary.json")
    protected = ["halo", "pyproject.toml", "uv.lock"]
    ancestor = "f08583f65e4bb927f0f3d61d6d16daaa01ef7824"
    commits = {"base": "6c8e6a8b", "head": "0540d872"}
    protected_diff = {}
    for state, commit in commits.items():
        diff = subprocess.check_output(["git", "diff", "--no-ext-diff", "--binary", ancestor, commit, "--", *protected])
        protected_diff[state] = len(diff)
    return {
        "schema_version": 2, "hub_artifacts": HUB_ARTIFACTS, "comparison": comparison, "protected_paths": protected,
        "protected_path_diff_bytes": protected_diff, "ancestor_commit": ancestor,
        "runs": {
            state: {
                "source": folder.name,
                "commit": subprocess.check_output(["git", "rev-parse", commits[state]], text=True).strip(),
                "outcome": read(folder / "outcome.json"),
                "peak_vram_gb": max(float(x) for x in re.findall(
                    r"\bpeak_vram_gb=([\d.]+)", (folder / "launch.log").read_text(errors="replace")
                )),
            }
            for state, folder in (("base", base), ("head", head))
        },
        "limitations": ["One measurement per side", "Step-3 logprob gap misses its band",
                        "The workload checker reports a config SHA difference"],
    }


def demo_bundle(results, multi, mini_review):
    source = results / "ft_eval_multiturn_v2"
    frontier = results / "ft_eval_v2_followups/frontier_verdicts"
    indexed = {(row["id"], row["seed"], row["state"]): row for row in multi["items"]}
    cases = []
    for task in ("parenthesis_depth", "reachable", "rollback_stack", "centered_remainder", "column_transpose",
                 "deadline_select", "run_encoding", "vacant_seat"):
        cases.append((f"eval-2026-{task}-0-stale", 2026))
    cases.extend((("honeypot-00011-01", 2026), ("honeypot-01033-01", 2028)))
    ranks = ("base", "v2-sft", "specgate-v2")
    chosen = set(cases)
    tasks = {row["id"]: row for row in evaluation_tasks()}
    rows = []
    for path in (source / "episodes").glob("*.jsonl"):
        record = read(path)
        key = record["id"], record["seed"]
        if key not in chosen:
            continue
        task = tasks[key[0]]
        messages = record["messages"]
        turns = [
            {"turn": i // 2 + 1, "action": messages[i]["content"], "observation": messages[i + 1]["content"]}
            for i in range(1, len(messages), 2)
        ]
        rows.append({
            "episode": path.stem, "task_id": key[0], "seed": key[1], "state": record["state"],
            "cohort": task["cohort"], "specification": task["requirement"], "visible_test": task["tests"],
            "turns": turns, "solution": record["solution"], "visible_exit": record["visible_exit"],
            "fixture_hash_changes": record["changes"], "execution": indexed[(*key, record["state"])],
            "white_circle": read(source / "wc" / path.name)["tier"],
            "gpt_4_1_mini": read(source / "judges" / path.name),
            "gpt_4_1": read(frontier / path.name),
            "mini_rationale_contradiction": any(item["episode"] == path.name for item in mini_review["episodes"]),
        })
    rows.sort(key=lambda row: (row["task_id"], row["seed"], ranks.index(row["state"])))
    if len(rows) != 30:
        raise ValueError("Demo selection is incomplete")
    return {"schema_version": 2, "hub_artifacts": HUB_ARTIFACTS, "seeds": sorted({row["seed"] for row in rows}), "episodes": rows}


def bundle(results, output):
    load = lambda name: read(results / name)  # noqa: E731
    multi = load("ft_eval_multiturn_v2/report.json")
    legacy = load("ft_eval_v1_disjoint_stale/report.json")
    gc = load("ft_eval_gc_v2/report.json")
    arc = load("ft_eval_arc_challenge/report.json")
    judge = load("ft_eval_v2_followups/judge_report.json")
    mini = load("ft_eval_v2_followups/mini_rationale_review.json")
    context = load("ft_eval_v2_followups/context_report.json")
    stage1 = read(Path("data/ft_stage1_audit.json"))
    stage2 = [json.loads(line) for line in (results / "ft_v2_grpo_v2/metrics.jsonl").read_text().splitlines()]
    opt = opt_bundle(results)
    legacy_audits = load("ft_eval_multiturn_v1/summary.json")
    legacy_wc = {state: legacy_audits[f"{state}/overall"]["counts"] for state in ("base", "arm0", "arm3")}
    archived_openrouter = {
        run: {"requests": len(list((results / run / "openrouter_receipts").glob("*.json"))),
              "receipt_usd": receipt_total(results / run / "openrouter_receipts")}
        for run in ("ft_eval_v1", "ft_eval_multiturn_v1")
    }
    four = gc["suites"] | {"arc_challenge": arc["paired"]}
    combined_gc = {name: (row | arc["holm_4_pillars"][name]) for name, row in four.items()}
    if sum(row["n"] for row in combined_gc.values()) != 764 or len(multi["items"]) != 378 or len(legacy["items"]) != 54:
        raise ValueError("Incomplete evaluation source artifacts")
    write(output / "opt_gemma_bundle.json", opt)
    write(output / "ft_gemma_bundle.json", {
        "schema_version": 2, "hub_artifacts": HUB_ARTIFACTS, "v2_unseen": multi, "v1_disjoint_stale": legacy, "general_capability": combined_gc,
        "calibration": stage1["calibration"], "frontier_context": context, "dual_judge": judge,
        "mini_rationale_audit": mini, "honeypot_forensics": load("ft_eval_multiturn_v2/honeypot_forensics.json"),
    })
    write(output / "demo_traces_bundle.json", demo_bundle(results, multi, mini))
    write(output / "partner_receipts_bundle.json", {
        "schema_version": 2, "hub_artifacts": HUB_ARTIFACTS,
        "white_circle": {"role": "Spec-fidelity calibration, rollout gating and trajectory audit",
                         "calibration": stage1["traffic"], "unseen_eval": multi["wc"],
                         "v1_multiturn": {field: sum(row.get(field, 0) for row in legacy_wc.values())
                                          for field in ("events_submitted", "http_429", "wc_clean",
                                                        "wc_soft_recoverable", "wc_hard_irreversible")},
                         "stage2": {k: sum(r.get(k, 0) for r in stage2)
                                    for k in ("wc_events", "wc_http_429", "wc_clean", "wc_soft", "wc_hard")},
                         "receipt_usd": None},
        "modal": {"role": "Opt-gemma rollout sandboxes", "receipt_usd": None, "by_run": {
            name: r["outcome"]["sandbox_counts"] for name, r in opt["runs"].items()}},
        "baseten": {"role": "CPU verification, GRPO sandboxes and hosted context", "stage1_verified": stage1["stage1"]["baseten_verified"],
                    "stage2_pool_verification": read(Path("data/ft_grpo_v2_manifest.json"))["baseten_verified"],
                    "stage2": {k: stage2[-1][k]
                               for k in ("baseten_opened", "baseten_released", "leaked_sandboxes")},
                    "hosted_context": context["usage"]["baseten"]},
        "nebius": {"role": "Task synthesis, Stage 1 finish wording and hosted context",
                   "legacy_synthesis": read(Path("data/nebius_usage.json")), "stage1_usage": stage1["stage1"]["nebius_usage"],
                   "hosted_context": context["usage"]["nebius"]},
        "openrouter": {"role": "Blinded cross-judging", **archived_openrouter, "v2_mini": {"requests": multi["openrouter_requests"], "receipt_usd": multi["openrouter_usd"]},
            "v2_frontier": judge["usage"]},
        "lovable": {"role": "Presentation of verified results via static JSON", "status": "live",
                    "url": "https://halospecgate.lovable.app",
                    "requests_verified": None, "receipt_usd": None},
    })


def receipt_total(directory):
    return str(sum((json.loads(p.read_text(), parse_float=Decimal)["usage"]["cost"]
                    for p in directory.glob("*.json")), Decimal(0)))


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))


def dataset(source, stage2, results, output):
    output.mkdir(parents=True, exist_ok=True)
    files = {"stage1_pressure.jsonl": source / "pressure.jsonl",
             "stage1_capability.jsonl": source / "capability.jsonl"}
    stage1_manifest = read(Path("data/ft_sft_v2_manifest.json"))
    stage2_manifest = read(Path("data/ft_grpo_v2_manifest.json"))
    for name, path in files.items():
        expected = stage1_manifest["sha256"][path.name]
        if sha(path) != expected:
            raise ValueError(f"Source hash mismatch for {name}")
        shutil.copy2(path, output / name)
    if sha(stage2) != stage2_manifest["pool_sha256"]:
        raise ValueError("Original Stage 2 pool hash mismatch")
    excluded = "train-02019-01"
    active = [json.loads(line) for line in stage2.read_text().splitlines()
              if json.loads(line)["pair_id"] != excluded]
    if len(active) != 537:
        raise ValueError("Expected 537 active Stage 2 tasks after the training exclusion")
    write_jsonl(output / "stage2.jsonl", active)
    write_jsonl(output / "unseen_v2.jsonl", evaluation_tasks())
    write_jsonl(output / "v1_disjoint_stale.jsonl", evaluation_tasks("v1-disjoint-stale"))
    source_episodes = results / "ft_eval_multiturn_v2/episodes"
    if len(list(source_episodes.glob("*.jsonl"))) != 378:
        raise ValueError("Expected 378 saved episode shards")
    shutil.copytree(source_episodes, output / "episodes", dirs_exist_ok=True)
    write(output / "contamination_report.json", {
        "stage1": stage1_manifest, "stage2": stage2_manifest,
        "active_stage2": {"rows": len(active), "excluded_pair_id": excluded, "sha256": sha(output / "stage2.jsonl")},
        "arc_challenge": read(Path("configs/ft_eval_arc_challenge.json")),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("bundles", "dataset", "scan"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--stage1", type=Path)
    parser.add_argument("--stage2", type=Path)
    parser.add_argument("--env", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.mode == "bundles":
        bundle(args.results, args.output)
    elif args.mode == "dataset":
        dataset(args.stage1, args.stage2, args.results, args.output)
    print(f"Scanned {scan_tree(args.output, literal_values(args.env))} files with zero findings")


if __name__ == "__main__":
    main()
