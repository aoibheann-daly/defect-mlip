#!/bin/bash
# =============================================================================
# slurm_mace_smoke.sh — 2-epoch SMOKE test of the CSD3 environment.
#
# Purpose: prove the environment works end-to-end (GPU visible, conda env,
# paths under ~/rds/hpc-work, float32 reaching MACE) WITHOUT running a full
# job. It caps training at 2 epochs via run_experiment.py's built-in `--smoke`
# flag, which changes max_num_epochs->2 (and patience/start_swa) IN MEMORY ONLY
# for this run. base_config.yml is NOT edited, and the 30 completed campaign
# runs are untouched. `--smoke` writes rows with status=smoke.
#
# Usage
#   mkdir -p logs
#   sbatch slurm_mace_smoke.sh overrides/campaign/L1x64_scratch_12_42_1_ef.yml
#
# NOTE: --smoke reuses the config's run-id, so its outputs land in
#       $MACE_RUN_ROOT/experiments/<run_id>/ (status=smoke). Delete that run
#       directory before launching the real run, OR point MACE_RUN_ROOT at a
#       throwaway sandbox that has data/ + mace_E0s.json + split_summary.json
#       symlinked in (see the commented block below).
# =============================================================================

#SBATCH -A KAVANAGH-SL3-GPU
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH -J mace_smoke
#SBATCH -o logs/%x_%A-%a_%j.out
#SBATCH -e logs/%x_%A-%a_%j.err

set -euo pipefail

PROJECT="$HOME/rds/hpc-work/mace-project"
export MACE_RUN_ROOT="$PROJECT/site_split_v1"
export MACE_RAW_DATA="$PROJECT/raw/Y_oxides_processed_data_all_frames_32_defects_2024_05_15_15_39.extxyz"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-32}"

# --- Optional isolated sandbox (uncomment to keep smoke outputs separate) -----
export MACE_RUN_ROOT="$PROJECT/site_split_v1_smoke"
mkdir -p "$MACE_RUN_ROOT"
ln -sfn "$PROJECT/site_split_v1/data"               "$MACE_RUN_ROOT/data"
ln -sf  "$PROJECT/site_split_v1/mace_E0s.json"       "$MACE_RUN_ROOT/mace_E0s.json"
ln -sf  "$PROJECT/site_split_v1/split_summary.json"  "$MACE_RUN_ROOT/split_summary.json"

cd "$PROJECT"

ARG="${1:?Usage: sbatch slurm_mace_smoke.sh <override.yml>}"
CONFIG="$ARG"

source ~/rds/hpc-work/sw/miniconda3/etc/profile.d/conda.sh
conda activate mace

echo "================ MACE SMOKE start ================"
echo "host=$(hostname)  date=$(date -Is)  JOB=${SLURM_JOB_ID:-}"
echo "MACE_RUN_ROOT= $MACE_RUN_ROOT"
echo "CONFIG       = $CONFIG   (running with --smoke: 2-epoch cap, in-memory only)"
grep -E '^default_dtype' base_config.yml || true
nvidia-smi
python -c "import torch; print('torch', torch.__version__, '| cuda', torch.version.cuda, '|', torch.cuda.get_device_name(0))"
echo "================================================="

python run_experiment.py --override "$CONFIG" --smoke

echo "================ SMOKE done ($(date -Is)) ================"
