#!/usr/bin/env bash
# Train the baseline-only pilot or the taker_size_skew A/B, five runs at a time.
# Usage: PYTHONPATH=. scripts/run_ab_20261225.sh pilot
#        PYTHONPATH=. scripts/run_ab_20261225.sh ab A|B|C
set -euo pipefail
export OMP_NUM_THREADS=1

train() {
  local arm=$1 setting=$2 seed=$3 out="runs/$1_s$3" ent=0.01 spread=0.01 extra=()
  [[ $setting == B ]] && ent=0.05
  [[ $setting == C ]] && spread=0
  [[ $arm == cand ]] && extra=(--extra-features taker_size_skew)
  mkdir -p "$out"
  python scripts/train.py --data-dir data/dev --eval-frac 0.2 --seed "$seed" \
    --total-timesteps 120000 --n-envs 4 --n-steps 1024 --initial-cash 1 \
    --half-spread "$spread" --ent-coef "$ent" --no-idle-fills \
    --viz-every-n-episodes 1000000 --out-dir "$out" "${extra[@]}" > "$out/train.log" 2>&1
}
export -f train
if [[ $1 == pilot ]]; then
  for s in 0 1 2; do for x in A B C; do echo "pilot$x $x $s"; done; done
else
  # Baseline seeds 0 to 2 are the pilot runs of the chosen setting: same command, same seed.
  for s in 0 1 2; do cp -r "runs/pilot$2_s$s" "runs/base_s$s"; done
  for s in 0 1 2 3 4; do echo "cand $2 $s"; done
  for s in 3 4; do echo "base $2 $s"; done
fi | xargs -P 5 -L 1 bash -c 'train "$0" "$1" "$2"'
