#!/bin/bash
for d in BaY2O4_Va_O3_0 LiYSiO4_Va_O2_0 NaYGeO4_Va_O1_0 NaYSiO4_Va_O2_0 YBO3_Va_O1_0; do
  sbatch slurm/slurm_relax.sh \
    site_split_v1/experiments/medium_foundation_20_42_1_ef/models/medium_foundation_20_42_1_ef.model \
    results/relax/relax_${d}.csv $d
  sleep 5
done
