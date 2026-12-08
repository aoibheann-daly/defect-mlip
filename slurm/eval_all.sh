#!/bin/bash
# Submit per-atom test-set evaluations (slurm_eval.sh) for the 12-site
# fine-tuned baseline (seeds 2, 3) and the p=3 / p=4 power-loss arms (seeds 1-3).
# Writes results/per_atom/{baseline,efp3,efp4}_seed*.csv. Run from the project
# directory. baseline_seed1.csv is not produced here.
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
