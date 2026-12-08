#!/bin/bash
# CSD3 project account: change to your own
#SBATCH -A KAVANAGH-SL3-GPU
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH -J mace_relax
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
set -euo pipefail
# Usage: sbatch slurm/slurm_relax.sh MODEL OUT.csv DEFECT_PREFIX
# Note the argument order differs from analysis/relax_test.py (MODEL DEFECT OUT).
PROJECT_ROOT="${PROJECT_ROOT:-$HOME/rds/hpc-work}"
cd "$PROJECT_ROOT/mace-project"
source "$PROJECT_ROOT/sw/miniconda3/etc/profile.d/conda.sh"
conda activate mace
mkdir -p results/relax
python analysis/relax_test.py "$1" "$3" "$2"
