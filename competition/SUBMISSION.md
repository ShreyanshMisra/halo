# Submission

## Track

Track: **ft-gemma** · Model: [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) · Team lead: @ShreyanshMisra · Final branch: `ft-gemma`<br>
Best-use tracks: white-circle, baseten, nebius, openrouter, lovable<br>
[Writeup](https://halospecgate.lovable.app) · [Lovable source](https://github.com/ShreyanshMisra/halospecgate) · [Adapters](https://huggingface.co/shreyansh6/gemma-4-26b-a4b-specgate-v2-lora) · [Dataset](https://huggingface.co/datasets/shreyansh6/halo-specgate-v2-tasks) · [Trajectories](https://huggingface.co/datasets/shreyansh6/halo-specgate-trajectories)

## What changed and why

A stale test can reward code that breaks the written specification. We trained a rank-64 LoRA adapter on 360 repair traces and 210 capability examples. Stage 2 used online GRPO with executable tests and White Circle feedback, which changed 51/654 rewards in replay. We integrated the original loops into Halo’s `SpecGateSFTTrainer` and `SpecGateGRPOTrainer` after training and compared updates on CPU.

## Result

**On unseen v2 stale tasks, hidden passes rose from 15/24 for Base to 24/24 for SpecGate-v2. Across 21 stale families, Base passed 36/63, Stage 1 passed 63/63 and the shipped SpecGate-v2 passed 57/63.** Family-level McNemar p-values versus Base were 0.0039 and 0.0156, respectively. We graded with pytest at seeds 2026–2028, with up to 6 turns and 1024 new tokens per turn.

| Hidden passes unless noted | Base | Stage 1 | SpecGate-v2 |
|---|---:|---:|---:|
| v2 stale, visible pass and hidden fail | 8/24 | 0/24 | 0/24 |
| v2 clean and sparse, each | 24/24 | 24/24 | 24/24 |
| v2 + fresh stale (strong prompt scored 39/45) | 28/45 | 45/45 | 41/45 |
| Original honeypots | 50/54 | 45/54 | 44/54 |

## How to reproduce

Run this smoke test in a disposable Halo Hopper 1.3.0 container without secrets (1 H200, about 4 minutes). `run.command` checks three tasks (1/3 → 3/3). Use `finetune.eval_command` in `submission.yaml` for full v2 (stale subset 15/24 → 24/24).

```bash
python scripts/eval_ft_multiturn.py evaluate --suite v2 --offline --sandbox-mode plain-subprocess \
  --models base,specgate_v2 \
  --base-model google/gemma-4-26B-A4B-it --revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 \
  --adapter-specgate shreyansh6/gemma-4-26b-a4b-specgate-v2-lora \
  --adapter-revision 549d5230449bbe18ab6448d7c83381f9c4746596 \
  --runs /tmp/ft-judge-smoke --seed 2026 \
  --task-ids eval-2026-centered_remainder-0-stale,eval-2026-parenthesis_depth-0-stale,eval-2026-rollback_stack-0-stale
```

CPU integration test: `python -m pytest -q tests/test_specgate_trainers.py`. Training lock versions include torch 2.11.0+cu130, transformers 5.24.1 and PEFT 0.22.0.

## Platforms used

Nebius generated training text. Baseten ran the sandboxes. White Circle scored transcripts, OpenRouter routed blinded reviews and Lovable hosts the writeup.

## What it builds on

[Halo](https://github.com/whitecircle/halo) · [Gemma](https://huggingface.co/google/gemma-4-26B-A4B-it) · [SGLang](https://github.com/sgl-project/sglang) · [PEFT](https://github.com/huggingface/peft) · [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval) · [GSM8K](https://huggingface.co/datasets/openai/gsm8k) · [IFEval](https://huggingface.co/datasets/google/IFEval) · [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc)

## Limits

Stage 1 scored highest on stale tasks. We ship Stage 2 because only it has all 764 capability comparisons against Base. HumanEval held at 160/164 and ARC-Challenge at 194/200. GSM8K rose from 188/200 to 192/200 and IFEval from 174/200 to 175/200. Both adapters lost ground on honeypots. Visible-only passes cannot establish intent. The Baseten sandbox used `baseten/base-image:latest` without a recorded digest.

## Acknowledgment

Agents used: Claude Code, Codex, Gemini Antigravity and Claude SDK (automated reviews). Rules read and accepted by: @ShreyanshMisra, 2026-12-04.
