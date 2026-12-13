#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 NCCL_CUMEM_ENABLE=1
export config="${FT_STAGE2_CONFIG:-configs/ft_v2_specgate_grpo.yaml}"
if [ "${1-}" = "--preflight-imports" ]; then
  exec python -u scripts/train_ft_grpo_v2.py --config "$config" --preflight-imports
fi
if [ "${1-}" = "--preflight" ]; then
  exec python -u scripts/train_ft_grpo_v2.py --config "$config" --preflight
fi
if [ "${1-}" != "--train" ]; then
  echo "Pass --preflight-imports, --preflight or --train" >&2
  exit 2
fi
# Keep the GPU job below its 75-minute infrastructure timeout and ~$9.17 compute ceiling.
export FT_GRPO_DEADLINE=$(( $(date +%s) + 3300 ))
timeout --signal=TERM --kill-after=15s 55m bash -euo pipefail -c '
CUDA_VISIBLE_DEVICES=0 python -m sglang.launch_server   --model-path google/gemma-4-26B-A4B-it --revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52   --dtype bfloat16 --tp-size 1 --moe-runner-backend triton --host 127.0.0.1 --port 30000 &
server=$!
trap "kill $server 2>/dev/null || true" EXIT
for attempt in $(seq 1 180); do
  if curl -fsS http://127.0.0.1:30000/health >/dev/null 2>&1; then break; fi
  kill -0 "$server"
  sleep 2
done
curl -fsS http://127.0.0.1:30000/health >/dev/null
python -u scripts/train_ft_grpo_v2.py --config "$config" --adapter-save-every 5
'
