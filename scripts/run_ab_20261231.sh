#!/usr/bin/env bash
# Train the open_position_gain A/B, four runs at a time (about 20 minutes). Usage: PYTHONPATH=. scripts/run_ab_20261231.sh
set -euo pipefail
export OMP_NUM_THREADS=1

train() {
  local arm=$1 seed=$2 out="runs/$1_s$2" extra=()
  [[ $arm == cand ]] && extra=(--extra-features open_position_gain)
  mkdir -p "$out"
  python scripts/train.py --data-dir data/dev31 --eval-frac 0.3 --seed "$seed" \
    --total-timesteps 120000 --n-envs 4 --n-steps 1024 --initial-cash 1 \
    --half-spread 0.005 --no-idle-fills --viz-every-n-episodes 1000000 \
    --out-dir "$out" "${extra[@]}" > "$out/train.log" 2>&1
}
export -f train
for s in 0 1 2 3 4; do for a in base cand; do echo "$a $s"; done; done |
  xargs -P 4 -L 1 bash -c 'train "$0" "$1"'
