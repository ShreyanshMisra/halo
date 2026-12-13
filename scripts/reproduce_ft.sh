#!/bin/bash
# Use separate, dedicated environments for the one-GPU and two-GPU stages.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
if [[ $# != 2 || "$2" != /* ]]; then
  echo "Usage: bash scripts/reproduce_ft.sh {check-sft|train-sft|check-grpo|train-grpo} /absolute/staged/root" >&2
  exit 2
fi
sft="$2/ft_v2_sft"
export FT_STAGE2_CONFIG="$2/stage2.yaml"
test -f "$FT_STAGE2_CONFIG"
case "$1" in
  check-sft) exec python scripts/train_ft_sft_v2.py --inputs "$sft/inputs" --preflight-only ;;
  train-sft) exec python scripts/train_ft_sft_v2.py --inputs "$sft/inputs" --runs "$sft" --epochs 1 ;;
  check-grpo) exec bash scripts/launch_ft_grpo_v2.sh --preflight-imports ;;
  train-grpo)
    test -s "$sft/adapter_final/adapter_model.safetensors"
    bash scripts/launch_ft_grpo_v2.sh --preflight-imports
    bash scripts/launch_ft_grpo_v2.sh --preflight
    exec bash scripts/launch_ft_grpo_v2.sh --train ;;
  *) echo "Unknown phase: $1" >&2; exit 2 ;;
esac
