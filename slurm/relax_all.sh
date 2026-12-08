#!/bin/bash
# Submit the MLIP relaxation test (slurm_relax.sh) for five defects with the
# 20-site fine-tuned model (seed 1). Writes results/relax/relax_<defect>.csv.
# results/relax/relax_Cs3YO3.csv is not produced by this script.
for d in BaY2O4_Va_O3_0 LiYSiO4_Va_O2_0 NaYGeO4_Va_O1_0 NaYSiO4_Va_O2_0 YBO3_Va_O1_0; do
  sbatch slurm/slurm_relax.sh \
    site_split_v1/experiments/medium_foundation_20_42_1_ef/models/medium_foundation_20_42_1_ef.model \
    results/relax/relax_${d}.csv $d
  sleep 5
done
