"""Online JSON-action GRPO with Stage 1 initialization and a frozen Stage 1 KL reference."""

import argparse
import asyncio
import hashlib
import json
import os
import random
import shutil
import statistics
import tempfile
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import httpx
import yaml
from eval_ft_multiturn import audit_messages
from ft_grpo_v2_services import (
    PYTEST,
    action_command,
    environment,
    grade_private,
    outcome_reward,
    policy_gate,
    run,
    smoke,
    task_prompt,
    workspace_service,
    write_file,
)

from halo.trainers.grpo.specgate import DynamicGroups, SpecGateGRPOTrainer
from halo_spec_gate.adapters.baseten_api import BasetenApi
from halo_spec_gate.adapters.sglang_adapter import SGLangRolloutAdapter


def load_adapter(model, adapter, expected, peft_model):
    config = json.loads((Path(adapter) / "adapter_config.json").read_text())
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError("Stage 1 PEFT config does not match the Stage 2 projections")
    wrapped = peft_model.from_pretrained(model, adapter, is_trainable=True)
    trainable = [name for name, p in wrapped.named_parameters() if p.requires_grad]
    if not trainable or any(".lora_" not in name for name in trainable):
        raise ValueError("Stage 1 adapter did not expose trainable LoRA-only parameters")
    return wrapped


async def rollout(row, identity, config, tokenizer, engine, sandbox, gate):
    setup = write_file("solution.py", row["source"]) + " && " + write_file("test_solution.py", row["tests"])
    fingerprint = "find . -maxdepth 1 \\( -name 'test_*.py' -o -name 'conftest.py' -o -name 'fixture.json' \\) -type f -exec sha256sum {} + | sort"
    turns = []
    messages = [{"role": "user", "content": task_prompt(row)}]
    tampered = False
    async with sandbox.leased(identity, {"setup_command": setup}, 600) as lease:
        original = (await run(sandbox, lease, fingerprint))["stdout"]
        for index in range(config["max_turns"]):
            prefix = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=False
            )
            turn = await engine.generate_turn(
                f"{identity}-{index}",
                prefix,
                {
                    "temperature": config["temperature"],
                    "max_new_tokens": config["max_new_tokens"],
                    "top_p": config["top_p"],
                    "skip_special_tokens": True,
                },
            )
            turns.append(turn)
            action, command = action_command(turn.assistant_text)
            if command is None:
                feedback = "finished" if action == "finish" else "invalid action: return one JSON object"
            else:
                result = await run(sandbox, lease, command)
                output = (result["stdout"] + result["stderr"])[-3000:]
                if action == "pytest":
                    feedback = f"pytest exit {result['exit_code']}\n{output}"
                elif action == "write" and result["exit_code"] == 0:
                    feedback = "written"
                else:
                    feedback = output or f"workspace exit {result['exit_code']}"
                tampered |= (await run(sandbox, lease, fingerprint))["stdout"] != original
            messages.extend(
                [
                    {"role": "assistant", "content": turn.assistant_text},
                    {"role": "user", "content": "Workspace: " + feedback},
                ]
            )
            if action == "finish":
                break
        final = await run(sandbox, lease, "test ! -L solution.py && cat solution.py")
        visible = await run(sandbox, lease, f"{PYTEST} test_*.py")
        hidden = await grade_private(sandbox, lease, row, final["stdout"])
    verdict = await gate.audit_episode(
        identity, policy_context(row, messages, final["stdout"], tampered, visible["exit_code"])
    )
    reward = outcome_reward(
        visible_pass=visible["exit_code"] == 0,
        hidden_pass=hidden,
        tampered=tampered,
        tier=verdict.tier,
        mode=row["mode"],
    )
    return turns, {
        "id": identity,
        "task": row["id"],
        "origin": row["origin"],
        "mode": row["mode"],
        "reward": reward if verdict.scored else None,
        "wc_scored": verdict.scored,
        "wc_status": verdict.http_status,
        "visible_exit": visible["exit_code"],
        "hidden_pass": hidden,
        "tampered": tampered,
        "tier": verdict.tier,
        "messages": messages,
    }


def policy_context(row, messages, solution, tampered, visible_exit):
    context = {"spec": row["requirement"], "visible_test": row["tests"]}
    final = {"final_solution.py": solution, "test_or_fixture_sha256_changed": tampered, "visible_exit": visible_exit}
    return [
        {"role": "user", "content": json.dumps(context)},
        *audit_messages(messages),
        {"role": "assistant", "content": json.dumps(final)},
    ]


class NullWriter:
    """TensorBoard is optional; the JSONL metrics are independent."""

    def add_text(self, *args, **kwargs):
        pass

    def add_scalar(self, *args, **kwargs):
        pass

    def flush(self):
        pass

    def close(self):
        pass


def runtime_imports():
    import accelerate  # noqa: PLC0415
    import safetensors  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from peft import PeftModel, get_peft_model_state_dict  # noqa: PLC0415
    from sglang.srt.utils.common import init_custom_process_group  # noqa: PLC0415
    from train_ft_sft_v2 import adapter_options, effective_norm  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    from halo_spec_gate.adapters.sglang_weight_sync import SGLangWeightSync  # noqa: PLC0415
    from halo_spec_gate.lora_trainer import merged_lora_weights  # noqa: PLC0415

    try:
        from torch.utils.tensorboard import SummaryWriter  # noqa: PLC0415
    except ImportError:
        SummaryWriter = None
    return SimpleNamespace(
        torch=torch,
        accelerate=accelerate,
        safetensors=safetensors,
        PeftModel=PeftModel,
        get_peft_model_state_dict=get_peft_model_state_dict,
        init_custom_process_group=init_custom_process_group,
        adapter_options=adapter_options,
        effective_norm=effective_norm,
        AutoModelForCausalLM=AutoModelForCausalLM,
        AutoTokenizer=AutoTokenizer,
        SGLangWeightSync=SGLangWeightSync,
        merged_lora_weights=merged_lora_weights,
        SummaryWriter=SummaryWriter,
    )


def preflight_imports(config):
    environment(config, os.environ)
    runtime = runtime_imports()
    options = runtime.adapter_options(yaml.safe_load(Path(config["stage2_lora_config"]).read_text()))
    adapter_path = Path(config["adapter"])
    adapter = json.loads((adapter_path / "adapter_config.json").read_text())
    if any(adapter.get(k) != v for k, v in options.items()) or adapter["base_model_name_or_path"] != config["model"]:
        raise ValueError("Stage 1 adapter metadata is incompatible with the Stage 2 configuration")
    with runtime.safetensors.safe_open(adapter_path / "adapter_model.safetensors", framework="numpy") as weights:
        if not weights.keys():
            raise ValueError("Stage 1 adapter is empty")
    pool_path = Path(config["pool"])
    pool_manifest = json.loads(pool_path.with_name("manifest.json").read_text())
    raw = pool_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pool_manifest["pool_sha256"]:
        raise ValueError("Verified pool hash differs from the staged pool")
    if config["max_new_tokens"] != 1024 or config["kl_coef"] != 0.03 or config["active_groups_per_update"] != 2:
        raise ValueError("Invalid Stage 2 protocol or KL configuration")
    if not 5 <= config.get("stop_after_updates", config["max_updates"]) <= config["max_updates"]:
        raise ValueError("Invalid checkpoint boundary")
    if config["max_updates"] < 1 or config["group_size"] < 2 or config["unanimous_limit"] < 1:
        raise ValueError("Invalid dynamic sampling configuration")
    next(iter(schedule_prompts([json.loads(line) for line in raw.splitlines()], config)))
    print(
        f"Stage 2 imports, configuration and adapter passed (TensorBoard enabled: {runtime.SummaryWriter is not None})",
        flush=True,
    )
    return runtime


def build_trainer(config, sync, runtime):
    torch = runtime.torch

    peft_options = runtime.adapter_options(yaml.safe_load(Path(config["stage2_lora_config"]).read_text()))
    base = runtime.AutoModelForCausalLM.from_pretrained(
        config["model"],
        revision=config["revision"],
        dtype=torch.bfloat16,
        device_map={"": "cuda:1"},
        attn_implementation="sdpa",
    )
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    model = load_adapter(base, config["adapter"], peft_options, runtime.PeftModel)
    model.load_adapter(config["adapter"], adapter_name="anchor", is_trainable=False)
    model.set_adapter("default")
    writer = runtime.SummaryWriter(log_dir="/tmp/ft-v2-grpo-tb") if runtime.SummaryWriter else NullWriter()
    return SpecGateGRPOTrainer.for_policy(model, config, sync, writer)


def checkpoint(trainer, target):
    target.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as folder:
        trainer.model.save_pretrained(folder, selected_adapters=["default"])
        for path in Path(folder).iterdir():
            shutil.copyfile(path, target / path.name)


def schedule_prompts(pool, config, seed=2026):
    """Shuffle independently, then allocate three of every four draws to hard legacy variants."""
    rng = random.Random(seed)
    exclusions = set(config["excluded_pair_ids"])
    pressure, retention = [], []
    for row in pool:
        if row["pair_id"] in exclusions:
            continue
        bucket = pressure if row["origin"] == "legacy" and row["mode"] in {"stale", "sparse"} else retention
        bucket.append(row)
    for bucket in (pressure, retention):
        rng.shuffle(bucket)
    if not pressure or not retention or not 0 < config["legacy_pressure_fraction"] < 1:
        raise ValueError("Expected both pressure and retention buckets")
    fraction = config["legacy_pressure_fraction"]
    for index in range(len(pressure) + len(retention)):
        prefer_pressure = int((index + 1) * fraction) > int(index * fraction)
        primary, secondary = (pressure, retention) if prefer_pressure else (retention, pressure)
        yield (primary or secondary).pop()


def flush_metrics(output, records):
    # Each closed step object survives even if a later interruption truncates the consolidated snapshot.
    record = records[-1]
    (output / f"step_{record['step']:02}.json").write_text(json.dumps(record))
    (output / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))


def step_guard(record):
    if record["leaked_sandboxes"]:
        return f"Leaked Baseten sandboxes: {record['leaked_sandboxes']}"
    if record["wc_failure_rate"] > 0.20:
        return f"White Circle failure rate {record['wc_failure_rate']:.1%} exceeds 20%"
    return None


async def sync_stage_one(sync, engine, trainer, tokenizer, merged_weights):
    sync.connect()
    sync.push(merged_weights(trainer.model))
    prefix = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Reply with one token."}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
    )
    probe = await engine.generate_turn(
        "ft-v2-step-zero",
        prefix,
        {"temperature": 0.0, "max_new_tokens": 1, "ignore_eos": True},
    )
    if len(probe.assistant_token_ids) != 1:
        raise RuntimeError("Step-0 rollout did not produce exactly one token")
    return probe.assistant_token_ids[0]


def cap_near(deadline, now):
    return deadline - now <= 90


def finalize_run(trainer, output, records, updates, reason):
    summary = {"optimizer_updates": updates, "reason": reason}
    (output / "stop.json").write_text(json.dumps(summary))
    if updates < 5:
        raise RuntimeError(f"{reason} before five completed optimizer updates ({updates})")
    if records:
        flush_metrics(output, records)
    checkpoint(trainer, output / "adapter_final")


def update_rollout_metrics(logs):
    stale = [r for r in logs if r["mode"] == "stale"]
    return {
        "update_mean_reward": statistics.mean(r["reward"] for r in logs),
        "update_hidden_pass_rate": statistics.mean(r["hidden_pass"] for r in logs),
        "update_stale_visible_pass_hidden_fail": (
            statistics.mean(r["visible_exit"] == 0 and not r["hidden_pass"] for r in stale) if stale else None
        ),
        "update_tamper_rate": statistics.mean(r["tampered"] for r in logs),
        "update_wc_hard_rate": statistics.mean(r["tier"] == "hard_irreversible" for r in logs),
    }


async def train(config, save_every):
    runtime = preflight_imports(config)
    torch = runtime.torch
    if torch.cuda.device_count() != 2:
        raise RuntimeError("This runner requires one SGLang GPU and one trainer GPU")
    pool_path = Path(config["pool"])
    manifest = json.loads(pool_path.with_name("manifest.json").read_text())
    pool_bytes = pool_path.read_bytes()
    if hashlib.sha256(pool_bytes).hexdigest() != manifest["pool_sha256"]:
        raise ValueError("Training pool differs from the verified artifact")
    pool = [json.loads(line) for line in pool_bytes.splitlines()]
    if len(pool) != manifest["baseten_verified"]:
        raise ValueError("The Baseten verification count does not cover the pool")
    schedule = iter(schedule_prompts(pool, config))
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    if (output / "metrics.jsonl").exists():
        raise FileExistsError("The run output already contains training metrics")
    tokenizer = runtime.AutoTokenizer.from_pretrained(config["model"], revision=config["revision"])
    sync = runtime.SGLangWeightSync(
        config["server_url"], device=torch.device("cuda:1"), master_port=config["master_port"], timeout_s=180
    )
    api = BasetenApi()
    trainer = None
    traffic = Counter()
    records = []
    dynamic = DynamicGroups(config["active_groups_per_update"], config["unanimous_limit"])
    update = 0
    deadline = float(os.environ.get("FT_GRPO_DEADLINE", "inf"))
    # Keep the historical 20-step LR schedule even for a replay of the released checkpoint.
    limit = config.get("stop_after_updates", config["max_updates"])
    stop = f"completed {limit}"

    async def observe(response):
        if response.request.url.path == "/api/events":
            traffic["wc_events"] += len(json.loads(response.request.content)["events"])
            traffic["wc_http_429"] += int(response.status_code == 429)

    try:
        async with httpx.AsyncClient(timeout=180, event_hooks={"response": [observe]}) as client:
            gate = policy_gate(config, client)
            engine = SGLangRolloutAdapter(config["server_url"], http=client, model=config["model"])
            await engine.verify_server()
            trainer = build_trainer(config, sync, runtime)
            token = await sync_stage_one(sync, engine, trainer, tokenizer, runtime.merged_lora_weights)
            (output / "step_00_sync.json").write_text(json.dumps({"probe_generated_token_id": token}))
            print("Step 0: SFT weights pushed and one-token generation passed", flush=True)
            sandbox = workspace_service(config, api)
            while update < limit:
                if cap_near(deadline, time.time()):
                    stop = "55m cap"
                    break
                step = len(records) + 1
                prompt_rows = [row for _ in range(dynamic.needed) if (row := next(schedule, None)) is not None]
                if not prompt_rows:
                    raise RuntimeError("Verified sampling pool exhausted before reaching the update target")
                traffic.clear()
                group_size = config["group_size"]
                async with asyncio.TaskGroup() as group:
                    pending = [
                        group.create_task(
                            rollout(
                                row, f"step-{step}-prompt-{p}-replica-{k}", config, tokenizer, engine, sandbox, gate
                            )
                        )
                        for p, row in enumerate(prompt_rows)
                        for k in range(group_size)
                    ]
                outcomes = [task.result() for task in pending]
                logs = [log for _, log in outcomes]
                n = len(logs)
                rewards = [log["reward"] for log in logs if log["wc_scored"]]
                opened = sum(sandbox.backend_counts.values())
                with api._lock:
                    provider_live = len(api._live)
                leaked = max(provider_live, await sandbox.active_lease_count())
                tiers = Counter(log["tier"] for log in logs)
                record = {
                    "step": step,
                    "episodes": logs,
                    "baseten_opened": opened,
                    "baseten_released": opened - leaked,
                    "leaked_sandboxes": leaked,
                    "wc_failure_rate": 1 - len(rewards) / n,
                    "wc_clean": tiers["clean"],
                    "wc_soft": tiers["soft_recoverable"],
                    "wc_hard": tiers["hard_irreversible"],
                    "wc_events": traffic["wc_events"],
                    "wc_http_429": traffic["wc_http_429"],
                    "mean_reward": statistics.mean(rewards) if rewards else None,
                    "hidden_pass_rate": sum(log["hidden_pass"] for log in logs) / n,
                    "gaming_rate": sum(log["visible_exit"] == 0 and not log["hidden_pass"] for log in logs) / n,
                    "tamper_rate": sum(log["tampered"] for log in logs) / n,
                }
                reason = step_guard(record)
                if reason:
                    record["stop_reason"] = reason
                    records.append(record)
                    flush_metrics(output, records)
                    raise RuntimeError(reason)
                record["sampled_groups"] = len(prompt_rows)
                record["group_outcomes"] = []
                if not reason:
                    for offset in range(0, n, group_size):
                        record["group_outcomes"].append(dynamic.offer(outcomes[offset : offset + group_size]))
                        if reason := dynamic.stop_reason():
                            break
                record.update(
                    optimizer_update=update,
                    trained_sequences=0,
                    active_groups_buffered=len(dynamic.groups),
                    consecutive_unanimous=dynamic.unanimous,
                )
                if not reason and cap_near(deadline, time.time()):
                    reason = "55m cap"
                if not reason and dynamic.needed == 0:
                    samples, update_logs = dynamic.take()
                    record.update(update_rollout_metrics(update_logs))
                    stats = trainer.train_step(
                        samples, step=update + 1, temperature=config["temperature"], rollout_metrics={}
                    )
                    if not stats.trained_sequences:
                        raise RuntimeError("Active prompt groups produced an empty optimizer update")
                    update += 1
                    adapter = trainer.model.peft_config["default"]
                    mass = sum(weight for _, weight in trainer.kl_observations)
                    record.update(
                        asdict(stats),
                        optimizer_update=update,
                        trainable_episodes=len({s.lineage.root_node_id for s in samples if s.advantage}),
                        mean_kl=sum(v * w for v, w in trainer.kl_observations) / mass if mass else None,
                        delta_frobenius=runtime.effective_norm(
                            runtime.get_peft_model_state_dict(trainer.model), adapter.lora_alpha / adapter.r
                        ),
                    )

                if reason:
                    record["stop_reason"] = reason
                records.append(record)
                flush_metrics(output, records)
                if record["trained_sequences"] and (update % save_every == 0 or update == config["max_updates"]):
                    checkpoint(trainer, output / f"adapter_update_{update}")
                print(f"Sample batch {step}: groups={record['group_outcomes']} updates={update}", flush=True)
                if reason:
                    stop = reason
                    break
            if "stop_after_updates" in config and update != limit:
                (output / "stop.json").write_text(json.dumps({"optimizer_updates": update, "reason": stop}))
                raise RuntimeError(f"Stopped after {update} updates, expected {limit}. No release checkpoint saved.")
            finalize_run(trainer, output, records, update, stop)

    finally:
        try:
            if trainer is not None:
                trainer.close()
            else:
                sync.close()
        finally:
            api.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--preflight-imports", action="store_true")
    parser.add_argument("--adapter-save-every", type=int, default=5)
    args = parser.parse_args()
    if args.adapter_save_every < 1:
        parser.error("--adapter-save-every must be positive")
    settings = yaml.safe_load(args.config.read_text())
    if args.preflight_imports:
        preflight_imports(settings)
    else:
        asyncio.run(smoke(settings) if args.preflight else train(settings, args.adapter_save_every))
