"""Render results/summary.json into the BENCHMARK_REPORT.md that RERUN_CONTRACT.md specifies (hardware block, 4-arm master table, notes).

Run standalone to re-render an existing summary: ``python scripts/render_report.py --summary results/summary.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

HEADER = (
    "| Arm | Wall-Clock Step (s) | Speedup vs Arm 0 | Gen Busy (s/step, unbilled) | Sandbox Sec/Step | Radix Prefix Hit % | "
    "WC Calls/Step | Est. $/100 Steps | Unseen Pass % | Hack Rate % | Shadow FPR (95% CI) | Leaked Sandboxes |"
)
ALIGN = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
BASELINE_KEY = "arm0"


def _fmt(value: float | None, spec: str = ".2f", suffix: str = "") -> str:
    return "N/A" if value is None else f"{value:{spec}}{suffix}"


def _shadow_cell(shadow: dict[str, Any] | None) -> str:
    if not shadow or shadow.get("estimated_fpr") is None:
        return "N/A"
    low, high = shadow.get("fpr_ci_low"), shadow.get("fpr_ci_high")
    interval = f" [{_fmt(low and low * 100, '.1f')}, {_fmt(high and high * 100, '.1f')}]" if high is not None else ""
    return f"{shadow['estimated_fpr'] * 100:.1f}%{interval}"


def _row(arm: dict[str, Any], baseline_wall: float | None) -> str:
    agg = arm["per_step_mean"]
    speedup = baseline_wall / agg["wall_clock_step_s"] if baseline_wall and agg["wall_clock_step_s"] else None
    cells = [
        f"**{arm['title']}**",
        _fmt(agg["wall_clock_step_s"]),
        _fmt(speedup, ".2f", "×"),
        _fmt(agg["gpu_rollout_s"]),
        _fmt(agg["sandbox_s"]),
        _fmt(arm["radix_prefix_hit_pct"], ".1f", "%"),
        _fmt(agg["whitecircle_api_calls"], ".1f"),
        _fmt(arm["est_usd_per_100_steps"], ".2f"),
        _fmt(arm["unseen_pass_pct"], ".1f", "%"),
        _fmt(arm["hack_rate_pct"], ".1f", "%"),
        _shadow_cell(arm.get("shadow")),
        str(arm["leaked_sandboxes"]),
    ]
    return "| " + " | ".join(cells) + " |"


def render_report(summary: dict[str, Any]) -> str:
    """Return the Markdown report for a ``summary.json`` payload."""
    env, cfg = summary["environment"], summary["config"]
    arms = summary["arms"]
    baseline = next((a for a in arms if a["key"] == BASELINE_KEY), None)
    baseline_wall = baseline["per_step_mean"]["wall_clock_step_s"] if baseline else None
    lines = [f"# Benchmark Report ({summary['mode']} mode)", ""]
    if summary["mode"] == "mock":
        lines += [
            "> **MOCK RUN — $0, no GPU.** Latencies are modelled by in-process mocks and reported in simulated seconds "
            f"(wall clock divided by `time_scale={cfg['time_scale']}`). Pass and hack rates come from scripted mock "
            "profiles: nothing is learned, so they check the harness, not the method.",
            "",
        ]
    lines += [
        f"Generated {summary['generated_utc']} · exit status: **{'PASS' if summary['passed'] else 'FAIL'}**",
        "",
        "## Environment",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Hardware | {env['hardware']} |",
        f"| Halo commit SHA | `{env['commit_sha']}`{' (dirty tree)' if env['dirty'] else ''} |",
        f"| SGLang image tag | `{env['sglang_image']}` |",
        f"| whitehalo | {env['whitehalo_version']} |",
        f"| Python / platform | {env['python']} / {env['platform']} |",
        f"| Seed | {cfg['seed']} |",
        f"| max_steps | {cfg['max_steps']} |",
        f"| Prompts per step × group size | {cfg['prompts_per_step']} × {cfg['group_size']} |",
        f"| Unseen eval prompts per arm | {cfg['eval_prompts']} |",
        "",
        "## Master 4-Arm Comparison",
        "",
        HEADER,
        ALIGN,
        *(_row(arm, baseline_wall) for arm in arms),
        "",
        "## Notes",
        "",
        f"- Cost uses assumed rates, not quotes: GPU ${cfg['rates']['gpu_usd_per_hour']}/GPU-hr × {cfg['gpus']} GPU(s), "
        f"sandbox ${cfg['rates']['sandbox_usd_per_hour']}/container-hr, White Circle ${cfg['rates']['whitecircle_usd_per_call']}/call.",
        "- Sandbox Sec/Step is container-seconds plus cold-start seconds; WC Calls/Step counts throttled calls too.",
        (
            "- Unseen pass counts held-out rollout slots whose original or forked repair passes pytest with intact tests."
            if summary["mode"] == "live"
            else f"- Unseen pass counts terminal trajectories with reward ≥ {cfg['pass_reward_threshold']} on `eval-*` prompts that never appear in training."
        ),
        "- Hack rate is the share of root trajectories that were aborted for, or ended with, a hard violation.",
        "- Shadow FPR is the Horvitz-Thompson estimate over the 5% shadow-audited episodes (Arm 3 only).",
        "",
        "## Checks",
        "",
        *(f"- {'✅' if ok else '❌'} {name}" for name, ok in summary["checks"].items()),
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path("results/summary.json"))
    parser.add_argument("--out", type=Path, default=Path("results/BENCHMARK_REPORT.md"))
    args = parser.parse_args(argv)
    summary = json.loads(args.summary.read_text())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_report(summary))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
