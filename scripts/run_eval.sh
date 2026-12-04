#!/usr/bin/env bash
# Evaluation matrix on one device: backbone x method x seed, ONE fresh process each (eval/eval.py).
# Same command on a GPU server and on a Jetson (LOWMEM=1 everywhere, batch 1). Runs that already have a result JSON
# with status ok / oom are skipped (rerun = resume). OOM is a result (exit 3), not a failure.
#
# usage (from the repository root):
#   GPU server:  CUDA_VISIBLE_DEVICES=0 bash scripts/run_eval.sh "Qwen2.5-0.5B-Instruct Qwen2.5-1.5B-Instruct"
#   Jetson:      bash scripts/run_jetson_eval.sh Qwen2.5-0.5B-Instruct
#   optional 2nd/3rd args: methods (default "frozen oracle onlora"), seeds (default "0 1 2")
#   ORDER=shuffle (default) or rr;  PY = python interpreter or wrapper (default: python)
set -uo pipefail
cd "$(dirname "$0")/.."
MODELS=${1:?backbones}
METHODS=${2:-"frozen oracle onlora"}
SEEDS=${3:-"0 1 2"}
PY=${PY:-python}
export ORDER=${ORDER:-shuffle} LOWMEM=1
KIND=eval; [[ ${PHASES:-} == gpu_time ]] && KIND=gpu_time      # same paths as eval/eval.py
RES=${RESULTS_DIR:-results}/$KIND/$ORDER
for model in $MODELS; do
  LOG=$RES/$model/logs; mkdir -p "$LOG"
  for seed in $SEEDS; do
    for m in $METHODS; do
      out=$RES/$model/${m}_seed$seed.json
      if [[ -f $out ]] && grep -qE '"status": "(ok|oom)"' "$out"; then echo "[skip] $model $m seed$seed"; continue; fi
      echo "[run ] $model $m seed$seed  $(date +%H:%M:%S)"
      SEED=$seed $PY eval/eval.py "$model" "$m" > "$LOG/${m}_seed$seed.log" 2>&1
      rc=$?
      case $rc in 0) echo "[ok  ]";; 3) echo "[oom ]";; *) echo "[FAIL] rc=$rc  (see $LOG/${m}_seed$seed.log)";; esac
      grep -E '^(RESULT|LATENCY|GPU_TIME)' "$LOG/${m}_seed$seed.log" | sed 's/^/       /'
    done
  done
done
