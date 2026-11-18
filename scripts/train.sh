#!/usr/bin/env bash
# Everything the evaluation loads, for one backbone, trained on a GPU server:
#   1. the 8 unseen-task LoRA adapters for Oracle   adapters/<model>/<task>/     (train/train_adapter.py)
#   2. On-LoRA per seed                              checkpoints/<model>/onlora_seed<s>.pt  (train/train_onlora.py)
# Finished steps are skipped (rerun = resume). Logs: logs/train/<model>/.
# usage (from the repository root):  CUDA_VISIBLE_DEVICES=0 bash scripts/train.sh Qwen2.5-1.5B-Instruct ["0 1 2"]
set -uo pipefail
cd "$(dirname "$0")/.."
MODEL=${1:?backbone, e.g. Qwen2.5-1.5B-Instruct}
SEEDS=${2:-"0 1 2"}
PY=${PY:-python}
LOG=logs/train/$MODEL; mkdir -p "$LOG"

echo "[run ] adapters (8 unseen tasks)"
$PY train/train_adapter.py "$MODEL" --tasks unseen > "$LOG/adapters.log" 2>&1 || { echo "[FAIL] see $LOG/adapters.log"; exit 1; }
for s in $SEEDS; do
  ck=${CKPT_DIR:-checkpoints}/$MODEL/onlora_seed$s.pt
  if [[ -f $ck ]]; then echo "[skip] onlora seed$s ($ck exists)"; continue; fi
  echo "[run ] onlora seed$s"
  SEED=$s $PY train/train_onlora.py "$MODEL" > "$LOG/onlora_seed$s.log" 2>&1 || { echo "[FAIL] see $LOG/onlora_seed$s.log"; exit 1; }
done
echo "[done] $MODEL"
