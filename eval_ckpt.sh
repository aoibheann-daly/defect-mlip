#!/bin/bash
R=site_split_v1/experiments/medium_foundation_12_42_1_ef
for ep in 0 2 4 6 24 44; do
  f=$R/checkpoints/medium_foundation_12_42_1_ef_run-1_epoch-${ep}.pt
  [ -f "$f" ] && sbatch slurm_eval.sh "$f" per_atom/ckpt_ep${ep}.csv && sleep 5
done
