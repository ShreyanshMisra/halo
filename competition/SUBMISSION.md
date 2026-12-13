# Submission

## Track

Track: **opt-gemma** · Model: [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) · Category: async-rl · Reference row: none (custom)<br>
Best-use tracks: white-circle, modal, baseten, lovable · Team lead: @ShreyanshMisra · Final branch: `opt-gemma`<br>
[Writeup](https://halospecgate.lovable.app) · [Lovable source](https://github.com/ShreyanshMisra/halospecgate) · [Trajectories](https://huggingface.co/datasets/shreyansh6/halo-specgate-trajectories)

## What changed and why

FSDP2 spent most of each update scoring and backpropagating one turn at a time. Our [external hook](../halo_spec_gate/adapters/halo_hook.py) groups similar-length turns into right-padded 2D batches and synchronizes zero-mask pruning across 4 data-parallel ranks. Single rows may exceed the 16,384-token bucket budget. **Steady-state throughput rose 2.4046× with 0 bytes changed in `halo/`, `pyproject.toml` or `uv.lock`.**

Head runs White Circle checks alongside tool calls, verifies rewinds with SHA-256 and uses prompt-affine SGLang routing. It replaces batch reward scaling with centered advantages (scale 1.0), masks the offending turn and permits one retry beyond 8 turns.

## Result

We ran separate three-step jobs on 8 H200s with seed 42 and 192 samples per arm in steps 2–3. Organizers confirmed one repeat per side and separate jobs in the competition Discord.

| Timing boundary | Base v2 | Head v4 | Speedup |
|---|---:|---:|---:|
| Steps 2–3 | 414.58 s · 0.0579 samples/s/GPU | 172.41 s · 0.1392 samples/s/GPU | **2.4046×** |
| Step 3 alone (default) | 198.49 s · 0.0605 samples/s/GPU | 85.28 s · 0.1407 samples/s/GPU | 2.3277× |
| Logged training | 929.5 s | 414.1 s | 2.2443× |
| Job including bootstrap | 1,764.49 s | 1,261.66 s | 1.3985× |

**Step 3.** No-grad scoring fell from 41.0 to 11.6 s and backward from 155.5 to 49.2 s. Rollout latency rose from 35.73 to 63.42 s (mean across steps 33.95 → 57.85 s). Exposed wait rose from 0.0 to 22.1 s. Across all steps, mean effective sample size rose from 98.45% to 99.43% with no skipped updates.

**Separate LoRA ablation.** Across 3,212 rollouts, Arms 0–3 took 54.53, 57.79, 57.88 and 54.31 s per step. Arms 1–2 slowed down. Unseen pass rates were 50%, 31.25%, 50% and 50%. Honeypot passes were 19, 22, 21 and 21 out of 36.

## How to reproduce

**CPU first.** Run `python scripts/replay_opt_gemma.py` with TensorBoard 2.20.0 to reconstruct the timing table and failed checks from committed events and logs.

**Live rerun.** On a fresh 8-H200 node, run `python infra/hf_runner.py node --arm head` for the SGLang image, bootstrap commands and required HF, Modal and White Circle credentials. Follow the setup instructions if executables are missing. After preflight clears, add `--live` for Head (~21 min) or use `--arm base --live` for Base (~29 min). The measurements used HF Jobs. Direct node mode has only passed CPU preflight.

## What it builds on

[Halo](https://github.com/whitecircle/halo) · [Gemma 4](https://huggingface.co/google/gemma-4-26B-A4B-it) · [SGLang](https://github.com/sgl-project/sglang) · [PyTorch FSDP2](https://github.com/pytorch/pytorch)

## Platforms used

HF Jobs supplied compute. White Circle scored 288/288 Base and 287/288 Head episodes. Head logged 1,694 mid-turn calls, one throttled, and closed-client warnings. Modal supplied 384 sandboxes per arm. The LoRA ablation used 3,407 Baseten sandboxes and one Modal fallback. All were released. Lovable hosts the report.

## Limits

Reward and generation length passed both windows. Both failed `check_workload` because `config_sha256` differs. The logprob gap passed over steps 2–3 and missed the step-3 limit by 3.80% (0.0021941 vs 0.0021138). Step-3 gradient norms differed (25.96 vs 7.34). This pair measures batching and policy changes together. It cannot establish run-to-run variance, convergence or BF16 gradient equivalence.

## Acknowledgment

Agents used: Claude Code, Codex, Gemini Antigravity and Claude SDK (automated reviews). Rules read and accepted by: @ShreyanshMisra, 2026-12-04.
