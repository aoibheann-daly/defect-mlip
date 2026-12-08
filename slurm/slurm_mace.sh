#!/bin/bash
# =============================================================================
# slurm_mace.sh — run one MACE experiment (run_experiment.py) on CSD3 (ampere).
#
# Scientific settings are UNCHANGED: this script only sets paths + environment
# and calls run_experiment.py exactly as Colab did
#     python run_experiment.py --override <config.yml>
# Seeds / sizes / init live inside the override YAMLs (unchanged).
#
# Usage
#   mkdir -p logs                                   # SBATCH won't create it
#
#   # single run:
#   sbatch slurm/slurm_mace.sh overrides/campaign/L1x64_scratch_12_42_1_ef.yml
#
#   # job array over a WHOLE directory of overrides (sorted); one task per file.
#   # overrides/campaign holds exactly 30 files -> indices 0..29:
#   sbatch --array=0-29 slurm/slurm_mace.sh overrides/campaign
#   # (an out-of-range SLURM_ARRAY_TASK_ID fails loudly, it does not no-op)
#
#   # array over a subset:
#   sbatch --array=0-2 slurm/slurm_mace.sh overrides/campaign
#
# Requires the portable-paths change (resolve_paths() in run_experiment.py):
# run_experiment reads MACE_RUN_ROOT / MACE_RAW_DATA from the environment, which we export
# below. On Colab those vars are unset and the /content defaults are used.
# =============================================================================

# CSD3 project account: change to your own
#SBATCH -A KAVANAGH-SL3-GPU
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH -J mace
#SBATCH -o logs/%x_%A-%a_%j.out
#SBATCH -e logs/%x_%A-%a_%j.err

set -euo pipefail

# --- Project + data roots (all I/O under ~/rds/hpc-work, never /home) ---------
# PROJECT_ROOT defaults to the CSD3 RDS work dir; export it to run elsewhere.
PROJECT_ROOT="${PROJECT_ROOT:-$HOME/rds/hpc-work}"
PROJECT="$PROJECT_ROOT/mace-project"
export MACE_RUN_ROOT="$PROJECT/site_split_v1"
export MACE_RAW_DATA="$PROJECT/raw/Y_oxides_processed_data_all_frames_32_defects_2024_05_15_15_39.extxyz"

# CPU-side dataloading only (neighbour lists); does NOT affect trained model.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-32}"

cd "$PROJECT"

# --- Resolve which config this task runs -------------------------------------
ARG="${1:?Usage: sbatch [--array=N-M] slurm/slurm_mace.sh <override.yml | overrides_dir>}"
if [[ -d "$ARG" ]]; then
    mapfile -t CFGS < <(ls "$ARG"/*.yml | sort)
    NCFG=${#CFGS[@]}
    (( NCFG > 0 )) || { echo "ERROR: no *.yml overrides found in $ARG" >&2; exit 1; }
    IDX="${SLURM_ARRAY_TASK_ID:-0}"
    if (( IDX < 0 || IDX >= NCFG )); then
        echo "ERROR: SLURM_ARRAY_TASK_ID=$IDX is out of range for $ARG" >&2
        echo "       $NCFG override(s) present -> valid indices are 0..$((NCFG-1))" >&2
        echo "       submit with:  sbatch --array=0-$((NCFG-1)) slurm/slurm_mace.sh $ARG" >&2
        exit 1
    fi
    CONFIG="${CFGS[$IDX]}"
else
    CONFIG="$ARG"
fi

# --- Environment ---------------------------------------------------------------
source "$PROJECT_ROOT/sw/miniconda3/etc/profile.d/conda.sh"
conda activate mace

# --- Start-of-job diagnostics (verify GPU + dtype) ----------------------------
echo "================ MACE job start ================"
echo "host=$(hostname)  date=$(date -Is)"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-}  ARRAY=${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID:-}"
echo "PROJECT      = $PROJECT"
echo "MACE_RUN_ROOT= $MACE_RUN_ROOT"
echo "MACE_RAW_DATA= $MACE_RAW_DATA"
echo "CONFIG       = $CONFIG"
echo "--- default_dtype (base + this override) ---"
grep -E '^default_dtype' base_config.yml || true
grep -E 'default_dtype' "$CONFIG" || echo "(override does not set default_dtype -> inherits base: float32)"
echo "--- nvidia-smi ---"
nvidia-smi
echo "--- torch / CUDA ---"
python -c "import torch; print('torch', torch.__version__, '| cuda', torch.version.cuda, '|', torch.cuda.get_device_name(0))"
echo "================================================"

# --- Run (same invocation as Colab) -------------------------------------------
python run_experiment.py --override "$CONFIG"

echo "================ MACE job done ($(date -Is)) ================"
