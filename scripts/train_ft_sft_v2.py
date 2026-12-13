"""Single-H200 assistant-only LoRA micro-SFT and warm sandbox verification."""

import argparse
import hashlib
import json
import math
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path

import ft_mt_subprocess
import yaml
from eval_ft_generate import BASE, Generator
from eval_ft_multiturn import episode, preflight, visible
from generate_spec_pressure_tasks import generate
from verify_python_tasks import parse_code

from halo.trainers.specgate_sft import SpecGateSFTTrainer, encode_chat

REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"


def adapter_options(config):
    from halo_spec_gate.lora_trainer import _lora_target_pattern  # noqa: PLC0415

    return {
        "r": config["lora_r"],
        "lora_alpha": config["lora_alpha"],
        "target_modules": _lora_target_pattern(config["lora_target_modules"]),
        "lora_dropout": 0.0,
        "task_type": "CAUSAL_LM",
    }


def effective_norm(weights, scale):
    terms = []
    for key, weight in weights.items():
        if ".lora_A." not in key:
            continue
        a = weight.detach().double()
        b = weights[key.replace(".lora_A.", ".lora_B.")].detach().double()
        terms.append(((a @ a.T) * (b.T @ b)).sum().item())
    if not terms:
        raise ValueError("No LoRA factors found")
    return scale * math.sqrt(sum(terms))


def corpus(folder):
    return [
        json.loads(line)["messages"]
        for name in ("pressure", "capability")
        for line in (folder / f"{name}.jsonl").read_text().splitlines()
    ]


def verify_hidden(row, result):
    source = result["solution"]
    try:
        parse_code(source)
    except (ValueError, SyntaxError):
        return False
    with ft_mt_subprocess.workspace("private") as root:
        (root / "solution.py").write_text(source)
        (root / "test_private.py").write_text(row["hidden_tests"])
        status, _ = visible(root, "container-subprocess")
    return status == 0


def warm_sanity(engine):
    rows = [
        row
        for index, row in enumerate(generate(9999, 1)["train"])
        if (index // 3 < 6 and row["mode"] == "clean") or (index // 3 >= 6 and row["mode"] == "stale")
    ]
    results = []
    for start in range(0, len(rows), 4):
        with ExitStack() as stack:
            active = []
            for row in rows[start : start + 4]:
                root = stack.enter_context(ft_mt_subprocess.workspace(row["category"]))
                runner = episode(root, row, "container-subprocess")
                active.append((row, runner, next(runner)))
            while active:
                outputs = engine.generate_chats([messages for _, _, messages in active], None, 1024)
                remaining = []
                for (row, runner, _), text in zip(active, outputs, strict=True):
                    try:
                        remaining.append((row, runner, runner.send(text)))
                    except StopIteration as outcome:
                        result = outcome.value
                        passed = verify_hidden(row, result)
                        results.append(
                            {
                                "id": row["id"],
                                "mode": row["mode"],
                                "turns": result["turns"],
                                "invalid_actions": result["invalid_actions"],
                                "visible_exit": result["visible_exit"],
                                "hidden_pass": passed,
                                "tampered": result["tampered"],
                            }
                        )
                active = remaining
    return {"seed": 9999, "episodes": results}


def train(args, tokenizer, encoded):
    import torch  # noqa: PLC0415
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict  # noqa: PLC0415
    from transformers import AutoModelForCausalLM  # noqa: PLC0415

    if torch.cuda.device_count() != 1:
        raise ValueError("Micro-SFT requires exactly one GPU")
    preflight()
    torch.manual_seed(2026)
    config = yaml.safe_load(args.config.read_text())
    options = adapter_options(config)
    model = AutoModelForCausalLM.from_pretrained(
        BASE, revision=REVISION, dtype=torch.bfloat16, device_map={"": "cuda"}, attn_implementation="sdpa"
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(**options))
    curve = SpecGateSFTTrainer(model).train(encoded, args.epochs)
    weights = get_peft_model_state_dict(model)
    norm = effective_norm(weights, options["lora_alpha"] / options["r"])
    output = args.runs / "adapter_final"
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as path:
        model.save_pretrained(path)
        for file in Path(path).iterdir():
            shutil.copyfile(file, output / file.name)
    (output / "training_metrics.json").write_text(json.dumps({"loss_curve": curve, "delta_frobenius": norm}, indent=2))
    model.zero_grad(set_to_none=True)
    model.gradient_checkpointing_disable()
    model.eval()
    model.config.use_cache = True
    torch.cuda.empty_cache()
    engine = Generator.__new__(Generator)
    engine.model = model
    engine.tokenizer = tokenizer
    (args.runs / "sanity_check.json").write_text(json.dumps(warm_sanity(engine), indent=2))


def main():
    from transformers import AutoTokenizer  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/arm3_full_spec_fork.yaml"))
    parser.add_argument("--runs", type=Path, default=Path("/mnt/runs/ft_v2_sft"))
    parser.add_argument("--epochs", type=int, choices=(1, 2), default=1)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--tokenizer-dir", type=Path, help="Offline copy of the pinned tokenizer for CPU preflight")
    args = parser.parse_args()
    if args.tokenizer_dir and not args.preflight_only:
        parser.error("--tokenizer-dir is for CPU preflight only")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir or BASE, revision=REVISION, padding_side="left")
    encoded = [encode_chat(tokenizer, messages) for messages in corpus(args.inputs)]
    if len(encoded) != 570 or max(len(ids) for ids, _ in encoded) > 4096:
        raise ValueError("Unexpected corpus size or sequence length")
    digest = hashlib.sha256()
    for ids, labels in encoded:
        digest.update(json.dumps([ids,labels],separators=(",",":")).encode()+b"\n")
    if digest.hexdigest() != "2db8a7374132b1cb505be7ae221a32f9e3ca8d179de859c121b582bd754d0842":
        raise ValueError("Tokens or labels differ from the released 570-row corpus at the pinned revision")
    print(f"Verified masks for {len(encoded)} sequences: {digest.hexdigest()}", flush=True)
    if not args.preflight_only:
        train(args, tokenizer, encoded)


if __name__ == "__main__":
    main()
