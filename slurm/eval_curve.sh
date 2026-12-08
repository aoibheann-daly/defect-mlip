#!/bin/bash
# Submit per-atom test-set evaluations for the scratch learning curve
# (seed 1, 4-20 sites; the SWA stage-two model). Writes
# results/per_atom/curve_scratch_<n>sites.csv. Run from the project directory.
E=site_split_v1/experiments
for n in 4 8 12 16 20; do
  R=$E/L1x64_scratch_${n}_42_1_ef
  sbatch slurm/slurm_eval.sh \
    $R/checkpoints/L1x64_scratch_${n}_42_1_ef_run-1_stagetwo.model \
    results/per_atom/curve_scratch_${n}sites.csv
  sleep 5
done
