#!/bin/bash
#SBATCH -A KAVANAGH-SL3-GPU
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH -J mace_eval
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
set -euo pipefail
cd "$HOME/rds/hpc-work/mace-project"
source ~/rds/hpc-work/sw/miniconda3/etc/profile.d/conda.sh
conda activate mace
mkdir -p per_atom
python eval_per_atom_any.py "$1" "$2" "$3"
