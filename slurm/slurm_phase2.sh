#!/bin/bash
# =============================================================================
# slurm_phase2.sh — Phase 2 forces-loss p-sweep on CSD3 (ampere).
#
# Identical to slurm_mace.sh EXCEPT it runs under an ISOLATED run_root
# ($PROJECT/phase2_p_sweep) so the completed campaign under site_split_v1 can
# never be overwritten, and all three arms (forces_p 2/3/4) land in ONE
# self-contained master_results.csv. The reference splits are SYMLINKED in, not
# copied, so we don't duplicate the ~48MB of train/val/test.
#
# Scientific settings are UNCHANGED: this only sets paths + environment and
# calls run_experiment.py. forces_p lives in each override's loss block; p=2 is
# byte-identical to the stock loss (power_loss.install(2) is a no-op).
#
# Usage
#   mkdir -p logs                                   # SBATCH won't create it
#
#   # single run:
#   sbatch slurm/slurm_phase2.sh overrides/phase2/medium_foundation_12_42_1_efp4.yml
#
#   # job array over the whole Phase 2 set (sorted); one task per file.
#   # overrides/phase2 holds exactly 9 files -> indices 0..8:
#   sbatch --array=0-8 slurm/slurm_phase2.sh overrides/phase2
#   # (an out-of-range SLURM_ARRAY_TASK_ID fails loudly, it does not no-op)
#
# Requires the portable-paths change (resolve_paths() in run_experiment.py):
# run_experiment reads MACE_RUN_ROOT / MACE_RAW_DATA from the environment, exported below.
# =============================================================================

# CSD3 project account: change to your own
#SBATCH -A KAVANAGH-SL3-GPU
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH -J mace_p2
#SBATCH -o logs/%x_%A-%a_%j.out
#SBATCH -e logs/%x_%A-%a_%j.err

set -euo pipefail

# --- Project + data roots (all I/O under ~/rds/hpc-work, never /home) ---------
# PROJECT_ROOT defaults to the CSD3 RDS work dir; export it to run elsewhere.
PROJECT_ROOT="${PROJECT_ROOT:-$HOME/rds/hpc-work}"
PROJECT="$PROJECT_ROOT/mace-project"
REFERENCE="$PROJECT/site_split_v1"                 # the campaign run_root (read-only here)
export MACE_RUN_ROOT="$PROJECT/phase2_p_sweep"     # ISOLATED Phase 2 run_root
export MACE_RAW_DATA="$PROJECT/raw/Y_oxides_processed_data_all_frames_32_defects_2024_05_15_15_39.extxyz"

# CPU-side dataloading only (neighbour lists); does NOT affect trained model.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-32}"

# --- Sandbox: symlink the reference splits into the Phase 2 run_root ----------
# resolve_paths derives val/test/E0/split_summary from MACE_RUN_ROOT, so these
# links let Phase 2 reuse the campaign's exact reference files WITHOUT copying
# the ~48MB. Only experiments/ (outputs + the self-contained CSV) is written
# here, under MACE_RUN_ROOT, never into the reference dir. ln -sfn is idempotent
# and safe when 9 array tasks run it; it completes at job start, long before any
# file read (and the reader-retry tolerates the sub-ms replace window anyway).
mkdir -p "$MACE_RUN_ROOT"
ln -sfn "$REFERENCE/data"               "$MACE_RUN_ROOT/data"
ln -sfn "$REFERENCE/mace_E0s.json"      "$MACE_RUN_ROOT/mace_E0s.json"
ln -sfn "$REFERENCE/split_summary.json" "$MACE_RUN_ROOT/split_summary.json"
# Reuse the campaign's exact 12-site/seed42 subset so the baseline arm trains on
# byte-identical frames and nothing is rebuilt. Drop this line to rebuild the
# subset fresh from the raw file instead.
ln -sfn "$REFERENCE/data_stepwise_12sites_seed42" "$MACE_RUN_ROOT/data_stepwise_12sites_seed42"

cd "$PROJECT"

# --- Resolve which config this task runs -------------------------------------
ARG="${1:?Usage: sbatch [--array=N-M] slurm/slurm_phase2.sh <override.yml | overrides_dir>}"
if [[ -d "$ARG" ]]; then
    mapfile -t CFGS < <(ls "$ARG"/*.yml | sort)
    NCFG=${#CFGS[@]}
    (( NCFG > 0 )) || { echo "ERROR: no *.yml overrides found in $ARG" >&2; exit 1; }
    IDX="${SLURM_ARRAY_TASK_ID:-0}"
    if (( IDX < 0 || IDX >= NCFG )); then
        echo "ERROR: SLURM_ARRAY_TASK_ID=$IDX is out of range for $ARG" >&2
        echo "       $NCFG override(s) present -> valid indices are 0..$((NCFG-1))" >&2
        echo "       submit with:  sbatch --array=0-$((NCFG-1)) slurm/slurm_phase2.sh $ARG" >&2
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
echo "================ MACE Phase 2 job start ================"
echo "host=$(hostname)  date=$(date -Is)"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-}  ARRAY=${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID:-}"
echo "PROJECT      = $PROJECT"
echo "MACE_RUN_ROOT= $MACE_RUN_ROOT   (isolated; splits symlinked from $REFERENCE)"
echo "MACE_RAW_DATA= $MACE_RAW_DATA"
echo "CONFIG       = $CONFIG"
echo "--- forces_p (this override) ---"
grep -E 'forces_p' "$CONFIG" || echo "(override does not set forces_p -> p=2, stock squared loss)"
echo "--- default_dtype (base + this override) ---"
grep -E '^default_dtype' base_config.yml || true
grep -E 'default_dtype' "$CONFIG" || echo "(override does not set default_dtype -> inherits base: float32)"
echo "--- nvidia-smi ---"
nvidia-smi
echo "--- torch / CUDA ---"
python -c "import torch; print('torch', torch.__version__, '| cuda', torch.version.cuda, '|', torch.cuda.get_device_name(0))"
echo "========================================================"

# --- Run -----------------------------------------------------------------------
python run_experiment.py --override "$CONFIG"

echo "================ MACE Phase 2 job done ($(date -Is)) ================"
