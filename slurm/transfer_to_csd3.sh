#!/bin/bash
# =============================================================================
# transfer_to_csd3.sh — copy the PRIMARY pipeline files to CSD3 with rsync/ssh.
#
# Copies the pipeline inputs into
#     ~/rds/hpc-work/mace-project   on   $REMOTE
# Set REMOTE=<your-crsid>@login.hpc.cam.ac.uk before running.
# This INCLUDES the derived data_stepwise_*sites_seed42/ subset caches (copied
# by default, so new runs use the exact frames the reported runs used,
# rather than risking a rebuild under a different ASE version). Only genuine
# run outputs (experiments/, checkpoints) are left behind.
#
# SAFETY: DRY-RUN by default (rsync -n). Nothing is written until you flip it.
#   Preview :  ./slurm/transfer_to_csd3.sh
#   For real:  DRYRUN=0 ./slurm/transfer_to_csd3.sh
#
# MFA: CSD3 login requires multi-factor auth. Each rsync call opens one ssh
# connection and will PROMPT you interactively (password + MFA). Do NOT try to
# automate credentials. To authenticate ONCE for all ssh/rsync calls, enable the
# SSH ControlMaster block below before running.
# =============================================================================

set -euo pipefail

REMOTE="${REMOTE:-YOUR_CRSID@login.hpc.cam.ac.uk}"
DEST="\$HOME/rds/hpc-work/mace-project"     # expanded on the REMOTE side

# --- Local source locations (EDIT THESE to match your machine) ----------------
# CODE_SRC: this repository (run_experiment.py, overrides/, ...).
# DATA_SRC: where the reference data actually lives locally. On Colab this is a
#           Google-Drive mount; adjust to wherever you have the files.
CODE_SRC="$(cd "$(dirname "$0")/.." && pwd)"
DATA_SRC="${DATA_SRC:-$HOME/Y_oxide_MACE/site_split_v1}"          # run_root contents
RAW_SRC="${RAW_SRC:-$HOME/Y_oxide_MACE/Y_oxides_processed_data_all_frames_32_defects_2024_05_15_15_39.extxyz}"

# --- Dry-run toggle -----------------------------------------------------------
DRYRUN="${DRYRUN:-1}"
RSYNC_OPTS=(-avz --human-readable --partial)
[[ "$DRYRUN" == "1" ]] && RSYNC_OPTS+=(-n) && echo ">>> DRY-RUN (set DRYRUN=0 to transfer for real) <<<"

# --- Optional: one MFA prompt for the whole run (SSH connection sharing) ------
# mkdir -p ~/.ssh/cm
# SSH="ssh -o ControlMaster=auto -o ControlPath=~/.ssh/cm/%r@%h:%p -o ControlPersist=10m"
SSH="ssh"
RSYNC_OPTS+=(-e "$SSH")

echo "REMOTE = $REMOTE:$DEST"
echo "CODE   = $CODE_SRC"
echo "DATA   = $DATA_SRC"
echo "RAW    = $RAW_SRC"
echo

# 0) Create the destination tree on the remote (rsync does not create missing
#    parent dirs, and macOS's stock rsync lacks --mkpath). First MFA prompt.
if [[ "$DRYRUN" == "1" ]]; then
    echo "[dry-run] would: ssh $REMOTE 'mkdir -p $DEST/{site_split_v1,raw}'"
else
    $SSH "$REMOTE" "mkdir -p $DEST/site_split_v1 $DEST/raw"
fi

# 1) PIPELINE CODE + overrides + config (~0.2 MB). Explicit include-list so we
#    never sweep up notebooks, __pycache__, or the derived data_stepwise dirs.
rsync "${RSYNC_OPTS[@]}" \
    "$CODE_SRC/run_experiment.py" \
    "$CODE_SRC/evaluate.py" \
    "$CODE_SRC/subsample.py" \
    "$CODE_SRC/config_generator.py" \
    "$CODE_SRC/power_loss.py" \
    "$CODE_SRC/distance_loss.py" \
    "$CODE_SRC/base_config.yml" \
    "$REMOTE:$DEST/"
rsync "${RSYNC_OPTS[@]}" --exclude='__pycache__' \
    "$CODE_SRC/overrides" \
    "$CODE_SRC/slurm" \
    "$CODE_SRC/analysis" \
    "$CODE_SRC/experiment2" \
    "$REMOTE:$DEST/"

# 2) REFERENCE SPLIT + E0 + split manifest -> run_root layout
#    (run_root/data/{train,val,test}.extxyz, run_root/mace_E0s.json,
#     run_root/split_summary.json). These must arrive byte-identical to the source.
rsync "${RSYNC_OPTS[@]}" \
    "$DATA_SRC/data/train.extxyz" \
    "$DATA_SRC/data/val.extxyz" \
    "$DATA_SRC/data/test.extxyz" \
    "$DATA_SRC/mace_E0s.json" \
    "$DATA_SRC/split_summary.json" \
    "$REMOTE:$DEST/site_split_v1/"

# 3) RAW all-frames extxyz (largest primary; needed to rebuild subset training
#    files for sizes 4/8/12/16). Goes to $MACE_RAW_DATA.
rsync "${RSYNC_OPTS[@]}" \
    "$RAW_SRC" \
    "$REMOTE:$DEST/raw/"

# 4) STEPWISE SUBSET CACHES (data_stepwise_*sites_seed42/) -> run_root.
#    Technically DERIVED, but copied BY DEFAULT: regenerating them on a fresh
#    cluster env is only byte-identical if the ASE version matches, and the new
#    runs must train on the SAME frames as the reported runs. A few MB is
#    cheaper than that risk. Glob-guarded so it skips cleanly if none are found
#    under DATA_SRC (e.g. wrong DATA_SRC, or they only exist on Drive).
STEP_CACHES=( "$DATA_SRC"/data_stepwise_*sites_seed42 )
if [[ -e "${STEP_CACHES[0]}" ]]; then
    rsync "${RSYNC_OPTS[@]}" --exclude='__pycache__' \
        "${STEP_CACHES[@]}" \
        "$REMOTE:$DEST/site_split_v1/"
else
    echo "WARNING: no data_stepwise_*sites_seed42 dirs under $DATA_SRC — NOT transferred."
    echo "         Point DATA_SRC at them, or the cluster will REBUILD them from the raw"
    echo "         file (byte-identical only if the ASE version matches)."
fi

echo
echo "Done.${DRYRUN:+ (dry-run — no data written; re-run with DRYRUN=0)}"
