#!/bin/bash
# Submit per-atom test-set evaluations for the distance-weighted arm (seeds 1-3).
# Writes results/per_atom/efdw_seed*.csv. Run from the project directory.
P=phase3_distance_weighted/experiments
for s in 1 2 3; do
  sbatch slurm/slurm_eval.sh $P/medium_foundation_12_42_${s}_efdw/models/medium_foundation_12_42_${s}_efdw.model results/per_atom/efdw_seed${s}.csv
  sleep 5
done
