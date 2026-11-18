#!/usr/bin/env bash
# Jetson: last-resort memory net around one eval/eval.py process (used as PY= for scripts/run_eval.sh).
# The torch cap of LOWMEM=1 (utils/lowmem.py) is the real protection: an allocation over the cap raises a
# catchable OOM and eval/eval.py records status "oom". Memory outside torch (host side, CUDA context) is not
# capped, so this watches MemAvailable and kills the run below GUARD_MIN_MB before the board swaps itself
# unresponsive. A killed run is recorded as status "oom" (killed_by_guard) so the matrix moves on.
# usage: PY=scripts/guard_py.sh bash scripts/run_eval.sh <model>      (from the repository root)
#        scripts/guard_py.sh eval/eval.py <model> <method>
TH=${GUARD_MIN_MB:-500}
${PYTHON:-python} "$@" &
P=$!; MIN=999999; KILLED=0
while kill -0 $P 2>/dev/null; do
  A=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); (( A < MIN )) && MIN=$A
  if (( A < TH )); then kill -9 $P; KILLED=$A; break; fi
  sleep 0.5
done
wait $P 2>/dev/null; rc=$?
echo "GUARD: rc=$rc min_MemAvailable=${MIN}MB threshold=${TH}MB killed=$([[ $KILLED != 0 ]] && echo yes || echo no)"
if [[ $KILLED != 0 ]]; then
  out=${OUT:-${RESULTS_DIR:-results}/eval/${ORDER:-shuffle}/$2/$3_seed${SEED:-0}.json}   # same path as eval/eval.py
  mkdir -p "$(dirname "$out")"
  printf '{\n  "model": "%s",\n  "method": "%s",\n  "seed": %s,\n  "status": "oom",\n  "killed_by_guard": true,\n  "error": "killed by guard_py.sh: MemAvailable %sMB < %sMB (memory outside the torch cap)"\n}\n' \
    "$2" "$3" "${SEED:-0}" "$KILLED" "$TH" > "$out"
  exit 3
fi
exit $rc
