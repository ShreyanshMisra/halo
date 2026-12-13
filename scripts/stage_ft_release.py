"""Verify the public training inputs and prepare a new run. No provider calls or training."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TASK_REVISION = "fdbe13f1f49b8b138ec68c3612b57b33368a1e75"
RELEASE = json.loads((ROOT / "configs/ft_eval_fresh_v3.json").read_text())
DATA = {
    "stage1_pressure.jsonl": ("a8e7990bf7b1e52c6ea69716ef96efaeb7d9273081b12357473fecba3965a0d0", 360),
    "stage1_capability.jsonl": ("b3aca1a441fc63f17be1289a3e1a4bf14f2a4c20acf5ce936adfcf5b11fce92f", 210),
    "stage2.jsonl": ("47993114104d7a062d36e3cea534dd7e49418a4c6a3b6f672ea7fc06874f081b", 537),
}
SFT = {Path(k).name: v for k, v in RELEASE["adapter_sha256"].items() if k.startswith("stage1_v2_sft/")}


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Wrong SHA-256 for {path.name}")


def stage(dataset, runs, released_sft=None):
    runs = runs.resolve()
    config = yaml.safe_load((ROOT / "configs/ft_v2_specgate_grpo.yaml").read_text())
    for name, (digest, count) in DATA.items():
        file = dataset / name
        verify(file, digest)
        rows = [json.loads(line) for line in file.read_text().splitlines()]
        if len(rows) != count:
            raise ValueError(f"Wrong row count for {name}")
        if name == "stage2.jsonl" and any(r["pair_id"] in config["excluded_pair_ids"] for r in rows):
            raise ValueError("Excluded pair in training set")
    if released_sft:
        for name, digest in SFT.items():
            verify(released_sft / name, digest)
    runs.mkdir(parents=True, exist_ok=False)
    sft = runs / "ft_v2_sft"
    inputs = sft / "inputs"
    inputs.mkdir(parents=True)
    for cohort in ("pressure", "capability"):
        shutil.copyfile(dataset / f"stage1_{cohort}.jsonl", inputs / f"{cohort}.jsonl")
    adapter = sft / "adapter_final"
    if released_sft:
        adapter.mkdir()
        for name in SFT:
            shutil.copyfile(released_sft / name, adapter / name)
    output = runs / "ft_v2_grpo_v2"
    staged = output / "inputs"
    staged.mkdir(parents=True)
    pool = staged / "train.jsonl"
    shutil.copyfile(dataset / "stage2.jsonl", pool)
    digest, count = DATA["stage2.jsonl"]
    manifest = {
        "pool_sha256": digest,
        "baseten_verified": count,
        "dataset_revision": TASK_REVISION,
        "excluded_pair_ids": config["excluded_pair_ids"],
    }
    (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    # Only the stopping boundary changes. The cosine scheduler still has 20 updates.
    config.update(pool=str(pool), adapter=str(adapter), output=str(output), stop_after_updates=18)
    (runs / "stage2.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True, help="new directory on a shared volume")
    parser.add_argument("--released-sft", type=Path, help="verified stage1_v2_sft subdirectory to skip SFT")
    args = parser.parse_args()
    print(stage(args.dataset, args.runs, args.released_sft))
