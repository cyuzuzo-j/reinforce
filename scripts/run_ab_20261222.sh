#!/usr/bin/env bash
# A/B for implied_resolution_clock: 2 datasets x 2 arms x 3 seeds, 3 runs at a time.
# --initial-cash 1 puts the reward on a unit scale (the observation is unaffected).
set -euo pipefail
export OMP_NUM_THREADS=1
one() {
  IFS=: read -r data arm seed <<<"$1"
  extra=(); [[ $arm == treat ]] && extra=(--extra-features implied_resolution_clock)
  out="runs/20261222_${data}_${arm}_s${seed}"
  python scripts/train.py --data-dir "data_synth/$data" --total-timesteps 50000 \
    --n-envs 2 --n-steps 1024 --initial-cash 1 --seed "$seed" --eval-freq 10000 \
    --viz-every-n-episodes 100000 --out-dir "$out" "${extra[@]}" >"$out.log" 2>&1
}
export -f one
printf '%s\n' {trend,null}:{base,treat}:{0,1,2} | xargs -P 3 -I{} bash -c 'one {}'
