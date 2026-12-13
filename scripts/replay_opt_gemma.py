"""Rebuild the archived comparison without training, network access or credentials.

A successful replay means the measurements and check outcomes match the archive.
It does not turn a failed comparison check into a pass.
"""

import argparse
import hashlib
import json
import statistics
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/benchmarks/reference"))

import rl_metrics as kit  # noqa: E402

ARMS = {"base": "base_3step_v2", "head": "head_3step_v4"}
ISR = (
    "logratio_mean",
    "is_ratio_extreme_frac",
    "is_masked_token_frac",
    "is_veto_masked_frac",
    "is_ess_frac",
    "update_skipped",
    "zero_gradient_round",
    "is_geo_band_masked_frac",
    "is_masked_traj_frac",
)


def read_arm(arm, out):
    folder = ROOT / "results" / ("opt_gemma_hf_" + ARMS[arm])
    outcome = json.loads((folder / "outcome.json").read_text())
    if outcome["returncode"] != 0 or outcome["failure"]:
        raise ValueError(f"{arm} did not complete")
    config = ROOT / "configs" / f"opt_gemma_full_{arm}.yaml"
    log = kit.read_run_log(kit.require_event_file(folder / "tensorboard"))
    launch = kit.read_launch_log((folder / "sanitized/launch.log").read_text())
    windows = {}
    for k in (2, 3):
        data = kit.build_result(log, "grpo-environmental", 8, k, False) | launch
        archived = json.loads((folder / f"rl_metrics_from{k}.json").read_text())
        # The local checkout cannot establish which commit the archived job used.
        data.update(
            config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
            halo_commit=archived["halo_commit"],
            kit_sha256=kit.scoring_sha256(),
        )
        if data != archived:
            changed = sorted(key for key in data.keys() | archived.keys() if data.get(key) != archived.get(key))
            raise ValueError(f"{arm} from step {k} differs from archive: {changed}")
        (out / f"{arm}_from{k}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        windows[k] = data
    steps = (1, 2, 3)
    series = {key: kit.require_series(log, "sampling/" + key, steps) for key in ISR}
    telemetry = {
        "training_s": kit.require_series(log, "train_runtime", [3])[0],
        "job_s": outcome["elapsed_s"],
        "truncation_frac": kit.require_series(log, "episode/truncation_rate", steps),
        "rollout_s": kit.require_series(log, "async/mean_rollout_latency", steps),
        "cumulative_rollout_s": kit.require_series(log, "async/cumulative_mean_rollout_latency", [3])[0],
        "sampling_mean": {key: statistics.mean(vals) for key, vals in series.items()},
        "sampling_step3": {key: vals[-1] for key, vals in series.items()},
    }
    return windows, telemetry


def compare(base, head):
    def check(fn, key):
        return fn([base[key]], [head[key]])

    key = "samples_per_second_per_gpu"
    return {
        "reward": check(kit.check_reward, "reward_window_mean"),
        "generation_length": check(kit.check_generation_length, "generation_length_window_mean"),
        "logprob_gap": check(kit.check_logprob_gap, "logprob_gap_window_mean"),
        "workload": kit.check_workload([base], [head]),
        "parity_probe_nats": {"base": base["parity_probe_nats"], "head": head["parity_probe_nats"]},
        "throughput": {
            "base_sps_per_gpu": base[key],
            "head_sps_per_gpu": head[key],
            "speedup": head[key] / base[key],
            "base_step_wall_s": base["steady_wall_s"],
            "head_step_wall_s": head["steady_wall_s"],
        },
    }


def replay(out):
    base, b = read_arm("base", out)
    head, h = read_arm("head", out)
    expected = json.loads((ROOT / "results/opt_gemma_hf_base_3step_v2/base_vs_head_summary.json").read_text())
    result = {
        "base": b,
        "head": h,
        "training_speedup": b["training_s"] / h["training_s"],
        "elapsed_speedup": b["job_s"] / h["job_s"],
    }
    for k in (2, 3):
        name = f"from{k}"
        result[name] = compare(base[k], head[k])
        if result[name] != expected[name]:
            raise ValueError(f"Reconstructed {name} does not match the archived comparison")
    (out / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new output directory (default: unique directory under /tmp)")
    args = parser.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
    directory = args.out or Path(tempfile.mkdtemp(prefix="halo-opt-", dir="/tmp"))
    report = replay(directory)
    for window in ("from2", "from3"):
        row = report[window]
        failed = [key for key, value in row.items() if value.get("pass") is False]
        print(f"{window}: {row['throughput']['speedup']:.4f}x, failed checks: {', '.join(failed)}")
    print(f"Logged training {report['training_speedup']:.4f}x, job elapsed {report['elapsed_speedup']:.3f}x")
    print(f"Archive matches. See {directory}/comparison.json")
