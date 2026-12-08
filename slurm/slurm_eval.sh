#!/bin/bash
# CSD3 project account: change to your own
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
PROJECT_ROOT="${PROJECT_ROOT:-$HOME/rds/hpc-work}"
cd "$PROJECT_ROOT/mace-project"
source "$PROJECT_ROOT/sw/miniconda3/etc/profile.d/conda.sh"
conda activate mace
mkdir -p results/per_atom
python analysis/eval_per_atom_any.py "$1" "$2" "${3:-site_split_v1/data/test.extxyz}"
