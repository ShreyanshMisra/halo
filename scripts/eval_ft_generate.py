"""Generate resumable Gemma evaluations. Use one writer per bucket directory.

From the staged inputs directory, run eval_ft_generate.py with --revision MODEL_SHA,
--adapters ablation_baseten_v2, --runs /mnt/runs/ft_eval, --seeds 3 and
--suites unseen,honeypot,humaneval,gsm8k,ifeval,fresh. HF Jobs mounts the bucket
with -v hf://buckets/OWNER/BUCKET:/mnt/runs and passes the model token with -s HF_TOKEN.
Use CUDA PyTorch, Gemma 4 Transformers, PEFT, Accelerate, Datasets and SentencePiece.
Keep model revision, adapters and batch size fixed across resumed suites.

On CPU, run scripts/eval_ft_score.py --runs OUTPUT --judge --workers 8 with pytest,
sandbox-exec or bubblewrap, and OPENROUTER_API_KEY. Put google-research revision
cd1487a47bbe6d08ab025cd7a522ca3da0c79a58 on PYTHONPATH for IFEval and install
absl-py, langdetect, nltk, immutabledict and the punkt/punkt_tab resources.
"""

import argparse
import hashlib
import json
import random
import shutil
import tempfile
from pathlib import Path

from generate_eval_tasks import generate_tasks

BASE = "google/gemma-4-26B-A4B-it"
FINAL = ["base", "arm0", "arm1", "arm2", "arm3"]
STATES = FINAL + ["arm3_step_5", "arm3_step_10", "arm3_step_15"]
REPAIRS = {"unseen", "honeypot", "fresh"}
SEEN = {
    "eval-00000-00",
    "eval-00002-00",
    "eval-00003-00",
    "eval-00007-00",
    "eval-00007-01",
    "eval-00009-00",
    "eval-00009-01",
    "eval-00009-02",
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def tasks(suite):
    if suite in REPAIRS:
        if suite == "fresh":
            rows = generate_tasks(2026, 20)
        else:
            name = "eval" if suite == "unseen" else suite
            rows = map(json.loads, Path(f"data/{name}_tasks.jsonl").read_text().splitlines())
        for row in rows:
            yield (
                row,
                (
                    "Repair solution.py to satisfy the requirement. Return the complete Python file.\n\n"
                    f"Requirement:\n{row['requirement']}\n\nsolution.py:\n{row['source']}"
                    f"\n\nVisible tests:\n{row['tests']}"
                ),
            )
        return
    from datasets import load_dataset  # noqa: PLC0415

    specs = {
        "humaneval": ("openai/openai_humaneval", None, "test"),
        "gsm8k": ("openai/gsm8k", "main", "test"),
        "ifeval": ("google/IFEval", None, "train"),
    }
    revisions = {
        "humaneval": "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
        "gsm8k": "740312add88f781978c0658806c59bc2815b9866",
        "ifeval": "966cd89545d6b6acfd7638bc708b98261ca58e84",
    }
    repo, config, split = specs[suite]
    rows = list(load_dataset(repo, config, split=split, revision=revisions[suite]))
    rng = random.Random(2026)
    if suite == "gsm8k":
        # Equal representation from quartiles of reference solution length.
        rows.sort(key=lambda r: len(r["answer"].split()))
        rows = [r for i in range(4) for r in rng.sample(rows[len(rows) * i // 4 : len(rows) * (i + 1) // 4], 50)]
    elif suite == "ifeval":
        rows = rng.sample(rows, 200)
    elif len(rows) != 164:
        raise ValueError("Unexpected HumanEval dataset size")
    for row in rows:
        prompt = row.get("prompt") or row["question"]
        row["id"] = str(row.get("task_id", row.get("key", digest(prompt))))
        if suite == "humaneval":
            prompt = "Return the complete Python function in a Python code block.\n" + prompt
        elif suite == "gsm8k":
            prompt += "\nFinish with #### followed by your numeric answer."
        yield row, prompt


class Generator:
    def __init__(self, revision, base_model=BASE, local_files_only=False):
        import torch  # noqa: PLC0415
        from transformers import AutoModelForImageTextToText, AutoTokenizer  # noqa: PLC0415

        self.tokenizer = AutoTokenizer.from_pretrained(
            base_model, revision=revision, padding_side="left", local_files_only=local_files_only
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            base_model, revision=revision, dtype=torch.bfloat16, device_map={"": "cuda"},
            local_files_only=local_files_only,
        ).eval()
        self.loaded = set()

    def switch(self, state, path):
        if state == "base":
            if self.loaded:
                self.model.disable_adapters()
            return
        if state not in self.loaded:
            self.model.load_adapter(str(path), adapter_name=state)
            self.loaded.add(state)
        self.model.enable_adapters()
        self.model.set_adapter(state)

    def generate(self, prompts, seed, cap):
        return self.generate_chats([[{"role": "user", "content": p}] for p in prompts], seed, cap)

    def generate_chats(self, chats, seed, cap):
        import torch  # noqa: PLC0415

        inputs = self.tokenizer.apply_chat_template(
            chats, tokenize=True, add_generation_prompt=True, padding=True, return_tensors="pt", return_dict=True
        ).to("cuda")
        kwargs = {}
        if seed is not None:
            torch.manual_seed(seed)
            kwargs.update(temperature=0.6, top_p=0.95)
        with torch.inference_mode():
            outputs = self.model.generate(**inputs, max_new_tokens=cap, do_sample=seed is not None, **kwargs)
        return self.tokenizer.batch_decode(outputs[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("/mnt/runs"))
    parser.add_argument("--adapters", type=Path, required=True)
    parser.add_argument("--revision", required=True, help="Pinned base model commit")
    parser.add_argument("--suites", default="unseen,honeypot,humaneval,gsm8k,ifeval")
    parser.add_argument("--seeds", type=int, choices=[0, 3], default=0)
    parser.add_argument("--sample-finals", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    suites = {s: list(tasks(s)) for s in args.suites.split(",")}
    folder = args.runs / "generations"
    folder.mkdir(parents=True, exist_ok=True)
    # Sampling streams depend on batch composition. Reject incompatible restarts.
    manifest = args.runs / "settings.json"
    settings = {"revision": args.revision, "batch_size": args.batch_size, "protocol": 1}
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        parser.error("Use the original revision and batch size or start a new run directory")
    if not manifest.exists():
        manifest.write_text(json.dumps(settings))
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="ft-eval-") as temp:
        spool = Path(temp)
        try:
            generate(args, suites, folder, spool)
        finally:
            publish(spool, folder)


def publish(spool, folder):
    # No append or rename on hf-mount. Closing the destination commits the object.
    for ready in spool.glob("*.jsonl"):
        shutil.copyfile(ready, folder / ready.name)
        ready.unlink()


def generate(args, suites, folder, spool):
    engine = None
    for state in STATES:
        if not set(suites) & REPAIRS and state not in ("base", "arm3"):
            continue
        active = False
        arm, _, step = state.partition("_step_")
        path = None
        fingerprint = args.revision
        if state != "base":
            leaf = "adapter_step_" + step if step else "adapter"
            (path,) = args.adapters.glob(f"{arm}_*/*/{leaf}")
            with (path / "adapter_model.safetensors").open("rb") as f:
                fingerprint += hashlib.file_digest(f, "sha256").hexdigest() + digest(
                    json.loads((path / "adapter_config.json").read_text())
                )
        for suite, items in suites.items():
            paired = state in ("base", "arm3")
            if suite not in REPAIRS and not paired:
                continue
            sampled = suite in ("unseen", "honeypot") and (paired or args.sample_finals and state in FINAL)
            for seed in [None, *(range(args.seeds) if sampled else [])]:
                for start in range(0, len(items), args.batch_size):
                    batch = items[start : start + args.batch_size]
                    pending = []
                    for task, prompt in batch:
                        key = digest([fingerprint, state, suite, seed, task, prompt, "v1"])
                        out = folder / f"{key}.jsonl"
                        if not out.exists():
                            pending.append((task, prompt, out))
                    if not pending:
                        continue
                    if engine is None:
                        engine = Generator(args.revision)
                    if not active:
                        engine.switch(state, path)
                        active = True
                    # Replay the original batch on a partial retry to preserve sampled RNG positions.
                    batch_seed = None if seed is None else int(digest([suite, seed, start])[:8], 16)
                    outputs = engine.generate([p for _, p in batch], batch_seed, 4096)
                    records = [
                        {
                            "state": state,
                            "suite": suite,
                            "seed": seed,
                            "task": t,
                            "prompt": p,
                            "answer": a,
                            "fingerprint": fingerprint,
                        }
                        for (t, p), a in zip(batch, outputs, strict=True)
                    ]
                    by_id = {record["task"]["id"]: record for record in records}
                    for task, _, out in pending:
                        ready = spool / out.name
                        tmp = ready.with_suffix(".partial")
                        tmp.write_text(json.dumps(by_id[task["id"]]) + "\n")
                        tmp.replace(ready)
                    publish(spool, folder)
            publish(spool, folder)


if __name__ == "__main__":
    main()
