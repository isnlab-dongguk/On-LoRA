#!/usr/bin/env bash
# Evaluation on a Jetson (e.g. Orin Nano 8GB): every method x seed 0..2 for one backbone, under guard_py.sh
# (last-resort memory net). Same eval/eval.py / run_eval.sh as on a GPU server. Resumable (finished runs are skipped).
# Checkpoints and adapters are trained on a GPU server and copied to the Jetson (checkpoints/, adapters/).
# usage (from the repository root):  bash scripts/run_jetson_eval.sh Qwen2.5-0.5B-Instruct ["shuffle rr"]
set -uo pipefail
cd "$(dirname "$0")/.."
M=${1:?backbone}
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PY=scripts/guard_py.sh
for o in ${2:-shuffle}; do
  echo "=== $M $o start $(date +%F_%T)"
  ORDER=$o bash scripts/run_eval.sh "$M"
done
echo "=== $M done $(date +%F_%T)"
