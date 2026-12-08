#!/bin/bash
E=site_split_v1/experiments
P=phase2_p_sweep/experiments
for s in 2 3; do
  sbatch slurm/slurm_eval.sh $E/medium_foundation_12_42_${s}_ef/models/medium_foundation_12_42_${s}_ef.model results/per_atom/baseline_seed${s}.csv
  sleep 5
done
for s in 1 2 3; do
  for arm in efp3 efp4; do
    sbatch slurm/slurm_eval.sh $P/medium_foundation_12_42_${s}_${arm}/models/medium_foundation_12_42_${s}_${arm}.model results/per_atom/${arm}_seed${s}.csv
    sleep 5
  done
done
