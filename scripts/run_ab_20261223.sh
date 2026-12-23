#!/usr/bin/env bash
# Train both arms of the path_consistency A/B, four runs at a time.
# Usage: PYTHONPATH=. scripts/run_ab_20261223.sh
set -euo pipefail
export OMP_NUM_THREADS=1

train() {
  local arm=$1 seed=$2 out="runs/path_$1_s$2" extra=()
  [[ $arm == cand ]] && extra=(--extra-features path_consistency)
  mkdir -p "$out"
  python scripts/train.py --data-dir data/dev --eval-frac 0.2 --seed "$seed" \
    --total-timesteps 120000 --n-envs 4 --n-steps 1024 --initial-cash 1 \
    --half-spread 0.01 --no-idle-fills --viz-every-n-episodes 1000000 \
    --out-dir "$out" "${extra[@]}" > "$out/train.log" 2>&1
}
export -f train
printf '%s\n' "cand "{0..4} "base "{0..4} | xargs -P 4 -L 1 bash -c 'train "$0" "$1"'
