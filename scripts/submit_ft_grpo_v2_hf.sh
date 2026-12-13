#!/bin/bash
# Supply the listed credentials in the environment.
set -euo pipefail
case "${1:---dry-run}" in
  --dry-run) launch=(hf jobs run --dry-run); flavor=h200x2; timeout=75m; action=--train ;;
  --submit) launch=(hf jobs run); flavor=h200x2; timeout=75m; action=--train ;;
  --preflight-imports) launch=(hf jobs run); flavor=cpu-basic; timeout=10m; action=--preflight-imports ;;
  *) echo "Usage: $0 [--dry-run|--submit|--preflight-imports]" >&2; exit 2 ;;
esac
"${launch[@]}" --detach --flavor "$flavor" --timeout "$timeout" --attempts 1 \
  --name ft-v2-specgate-grpo \
  -s HF_TOKEN -s BASETEN_API_KEY -s WHITECIRCLE_API_KEY \
  -s WHITECIRCLE_V2_ENVIRONMENT_ID -s WHITECIRCLE_SPEC_FIDELITY_POLICY_ID \
  -s WHITECIRCLE_HARD_POLICY_ID -s WHITECIRCLE_SOFT_POLICY_ID \
  -v hf://buckets/shreyansh6/halo-spec-gate-runs:/mnt/runs \
  cr.hf.co/shreyansh6/halo:sglang-0.5.22-1.3.0 -- \
  bash -ec 'exec bash /mnt/runs/ft_v2_grpo_v2/inputs/scripts/launch_ft_grpo_v2.sh "$1"' ft-grpo "$action"
