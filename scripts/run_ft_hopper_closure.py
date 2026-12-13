"""Run the three offline Hopper checks in order using one Hugging Face model cache."""

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from eval_ft_gc_v2 import REVISION
from eval_ft_gc_v2 import holm as holm_adjust

SMOKE_IDS = ",".join(
    f"eval-2026-{family}-0-stale" for family in ("centered_remainder", "parenthesis_depth", "rollback_stack")
)
FORBIDDEN_KEYS = ("WHITECIRCLE_API_KEY", "OPENROUTER_API_KEY", "BASETEN_API_KEY", "HF_TOKEN")


def run(arguments):
    command = [sys.executable, *map(str, arguments)]
    command_text = shlex.join(command)
    print(command_text, flush=True)
    start = time.monotonic()
    subprocess.run(command, check=True)
    return command_text, time.monotonic() - start


def multi_turn(adapter, runs, subset, models):
    arguments = [
        "scripts/eval_ft_multiturn.py", "evaluate", "--suite", "v2", "--offline",
        "--sandbox-mode", "plain-subprocess", "--local-files-only", "--revision", REVISION,
        "--models", models, "--adapter-specgate", adapter, "--runs", runs, *subset,
    ]
    command, elapsed = run(arguments)
    report = json.loads((runs / "report_offline.json").read_text())
    report.update(command=command, running_seconds=elapsed)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--locked-arc", type=Path, required=True)
    parser.add_argument("--locked-gc", type=Path, required=True)
    args = parser.parse_args()
    if any(key in os.environ for key in FORBIDDEN_KEYS):
        parser.error("Unset service keys and HF_TOKEN before running the closure")
    root = args.root
    arc = root / "ft_eval_arc_challenge"
    specgate = root / "ft_v2_grpo_v2/adapter_final"
    sft = root / "ft_v2_sft/adapter_final"
    shared = ["--suite", "arc_challenge", "--locked", args.locked_arc, "--runs", arc]
    run(["scripts/eval_ft_gc_v2.py", "generate", *shared, "--adapter", specgate])
    run(["scripts/eval_ft_gc_v2.py", "report", *shared])
    arc_report = arc / "report.json"
    report = json.loads(arc_report.read_text())
    past = json.loads(args.locked_gc.read_text())
    p_values = {suite: past[suite] for suite in ("humaneval", "gsm8k", "ifeval")}
    p_values["arc_challenge"] = report["paired"]["p"]
    report["holm_4_pillars"] = {name: {"p": p_values[name], "p_holm": p} for name, p in holm_adjust(p_values).items()}
    arc_report.write_text(json.dumps(report, indent=2) + "\n")

    smoke = root / "ft_eval_hopper_repro/smoke"
    report = multi_turn(specgate, smoke, ["--task-ids", SMOKE_IDS, "--seed", 2026], "base,specgate_v2")
    (smoke.parent / "smoke_report.json").write_text(json.dumps(report, indent=2) + "\n")

    legacy = root / "ft_eval_v1_disjoint_stale"
    report = multi_turn(specgate, legacy, ["--task-set", "v1-disjoint-stale", "--adapter-sft", sft],
                        "base,v2_sft,specgate_v2")
    (legacy / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
