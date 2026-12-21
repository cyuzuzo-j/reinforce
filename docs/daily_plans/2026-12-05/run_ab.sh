#!/bin/bash
cd /home/user/reinforce
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_NUM_THREADS=1
S=${S:-/tmp/reinforce_ab}
COMMON="--total-timesteps 40960 --n-envs 2 --n-steps 512 --batch-size 256 --viz-every-n-episodes 100000 --eval-freq 100000 --checkpoint-freq 1000000"
run() { python scripts/train.py --data-dir data/$1 --seed $2 --out-dir $S/runs/$1_$3_s$2 $COMMON $4 > $S/runs/log_$1_$3_s$2.txt 2>&1; echo "$1 $3 s$2 exit=$?"; }
mkdir -p $S/runs
for d in edge null; do
  for s in 0 1; do
    run $d $s base "" &
    run $d $s feat "--extra-features logit_vwap_expz" &
  done
  wait
done
