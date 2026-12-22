#!/usr/bin/env bash
# Train both arms of the logit_channel_position A/B, four runs at a time.
# Usage: PYTHON=python scripts/run_ab_20261222_channel.sh
set -euo pipefail
export OMP_NUM_THREADS=1 PYTHON="${PYTHON:-python}"

train() {
  local arm=$1 seed=$2 out="runs/channel_$1_s$2" extra=()
  [[ $arm == cand ]] && extra=(--extra-features logit_channel_position)
  mkdir -p "$out"
  "$PYTHON" scripts/train.py --data-dir data/real/dev --eval-frac 0.2 --seed "$seed" \
    --total-timesteps 200000 --n-envs 4 --n-steps 1024 --initial-cash 1 --mask-clock \
    --viz-every-n-episodes 1000000 --out-dir "$out" "${extra[@]}" > "$out/train.log" 2>&1
}
export -f train
printf '%s\n' "cand "{0..4} "base "{0..4} | xargs -P 4 -L 1 bash -c 'train "$0" "$1"'
