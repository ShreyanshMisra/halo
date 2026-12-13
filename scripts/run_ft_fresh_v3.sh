#!/usr/bin/env bash
# From the checkout, --plan prints the proposed job. --submit requires explicit GPU approval.
set -euo pipefail
action=${1:---plan}
seeds=${2:-2}
case "$seeds" in 2|3) ;; *) echo 'Choose 2 or 3 fresh seeds' >&2; exit 2 ;; esac

case "$action" in
  --plan|--submit)
    revision=$(git rev-parse HEAD)
    output="hf://buckets/shreyansh6/halo-spec-gate-runs/ft_fresh_v3/${revision}/${seeds}-seeds:/output"
    stage=$(mktemp -d)
    trap 'rm -rf "$stage"' EXIT
    job=(hf jobs run --detach --flavor h200 --timeout 75m --attempts 1 --name ft-gemma-fresh-v3
         -v "$stage:/evaluation:ro" -v "$output"
         public.ecr.aws/whitecircle/halo:hopper-1.3.0 --
         bash -ec 'cd /evaluation && exec bash scripts/run_ft_fresh_v3.sh --inside "$1"' evaluation "$seeds")
    if [[ "$action" == --plan ]]; then
      printf 'Planned %d episodes. Single attempt. 75 minutes at $5/hr = $6.25 maximum compute.\n' "$((84 + 48 * seeds))"
      printf '%q ' "${job[@]}"
      printf '\n'
      exit 0
    fi
    # Stage the reviewed commit alone, without credentials, results or the Git database.
    git archive "$revision" scripts configs/ft_eval_fresh_v3.json data/honeypot_tasks.jsonl data/eval_fresh_v3.jsonl | tar -x -C "$stage"
    "${job[@]}"
    ;;
  --inside)
    export HF_TOKEN='' WHITECIRCLE_API_KEY='' BASETEN_API_KEY='' OPENROUTER_API_KEY=''
    export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HOME=/tmp/ft-fresh-hf
    if [[ -e /output/smoke/episodes ]]; then
      echo 'The smoke output already exists for this commit and seed count' >&2; exit 1
    fi
    # The four independently pinned digests are from the released adapter bundle.
    adapter=$(python - <<'PY'
import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download

config = json.loads(Path("configs/ft_eval_fresh_v3.json").read_text())
digests = config["adapter_sha256"]
root = Path(snapshot_download(config["public_adapter"], revision=config["adapter_revision"], token=False, allow_patterns=list(digests)))
for name, expected in digests.items():
    with (root / name).open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError(f"Adapter SHA-256 mismatch in {name}")
print(root)
PY
)
    eval_cmd=(python scripts/eval_ft_multiturn.py evaluate --suite v2 --offline --sandbox-mode plain-subprocess
              --revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52)
    smoke=eval-2026-centered_remainder-0-stale,eval-2026-parenthesis_depth-0-stale,eval-2026-rollback_stack-0-stale
    "${eval_cmd[@]}" --models base,specgate_v2 --task-ids "$smoke" --seed 2026 --adapter-specgate "$adapter" \
      --runs /output/smoke
    "${eval_cmd[@]}" --local-files-only --models base_strong_prompt --task-set stale-and-honeypot --runs /output/strong
    fresh_seeds=(--seed 2026 --seed 2027)
    if [[ "$seeds" == 3 ]]; then fresh_seeds+=(--seed 2028); fi
    "${eval_cmd[@]}" --local-files-only --models base,base_strong_prompt,v2_sft,specgate_v2 --task-set fresh-v3 \
      --adapter-sft "$adapter/stage1_v2_sft" --adapter-specgate "$adapter" "${fresh_seeds[@]}" --runs /output/fresh
    ;;
  *) echo "Usage: $0 [--plan|--submit] [2|3]" >&2; exit 2 ;;
esac
