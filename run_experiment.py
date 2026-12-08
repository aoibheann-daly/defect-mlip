"""Parameterised experiment runner for the Y-oxide MACE study (Stage 2a).

A "run" = base_config.yml deep-merged with a small override file. This script:

  1. merges base + override,
  2. builds a run-id (also the run directory name and master-CSV key),
  3. prepares the train/val/test split for the run,
  4. trains MACE via the existing MACE training call,
  5. evaluates the trained model with the Stage-1 evaluate.py (imported, not
     reimplemented),
  6. appends ONE row to the master CSV.

Eval-only runs (e.g. the raw foundation model, zero-shot) skip steps 3-4 and
still get a master-CSV row, with training-only fields left null.

Science note: split logic, E0 handling and metric definitions are unchanged.
The ONE deliberate change is the schedule (early stopping + max-epoch cap
instead of a fixed epoch count) — see base_config.yml and the PR notes.

Stage boundaries honoured here:
  * 2a: only the default full-20-site stepwise split is wired up. Requesting a
    different n_train_sites or stratification raises, so nothing silently does
    the wrong science before 2b/2c implement it.

Usage:
    python run_experiment.py --override overrides/scratch_full.yml
    python run_experiment.py --override overrides/scratch_full.yml --smoke
    python run_experiment.py --override overrides/scratch_full.yml --dry-run
    python run_experiment.py --eval-only --model PATH --label raw_foundation \
        --run-id medium_foundation_na_na_na_na
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import argparse
import json
import os
import re
import sys
import time

import pandas as pd
import yaml

# NOTE: the Stage-1 evaluator (evaluate.py) is imported lazily inside the
# functions that actually evaluate, so a --dry-run plumbing check does not need
# the ase/scipy/mace science stack installed. It is imported, never modified.


# ==========================================================================
# Config loading / merging
# ==========================================================================

def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base (override wins). Returns a copy."""
    out = deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(base_path, override_path):
    with open(base_path) as handle:
        base = yaml.safe_load(handle)
    override = {}
    if override_path is not None:
        with open(override_path) as handle:
            override = yaml.safe_load(handle) or {}
    return deep_merge(base, override)


def resolve_paths(cfg):
    """Fill null data paths from run_root using the pipeline's layout."""
    # Portability (Colab <-> CSD3): let the environment redirect the two
    # machine-specific roots WITHOUT editing this file or any scientific
    # setting. Unset on Colab -> the /content defaults in base_config.yml are
    # used; the SLURM script exports them to point under ~/rds/hpc-work.
    cfg["run_root"] = os.environ.get("MACE_RUN_ROOT", cfg["run_root"])
    cfg["raw_data_file"] = os.environ.get("MACE_RAW_DATA", cfg.get("raw_data_file"))
    run_root = Path(cfg["run_root"])
    data_dir = run_root / "data"
    cfg["train_file"] = cfg["train_file"] or str(data_dir / "train.extxyz")
    cfg["val_file"] = cfg["val_file"] or str(data_dir / "val.extxyz")
    cfg["test_file"] = cfg["test_file"] or str(data_dir / "test.extxyz")
    cfg["e0_file"] = cfg["e0_file"] or str(run_root / "mace_E0s.json")
    # Reference split manifest (lists train/validation/test sites) written by
    # the pipeline; used to (a) know the training sites for the `energy`
    # strategy and (b) verify val/test sites are untouched.
    cfg["split_summary"] = cfg.get("split_summary") or str(run_root / "split_summary.json")
    return cfg


# ==========================================================================
# Run-id: {arch}_{init}_{size}_{subsetseed}_{modelseed}_{loss}
# ==========================================================================

def build_run_id(cfg):
    return "_".join(
        str(x)
        for x in (
            cfg["architecture"]["name"],
            cfg["init"],
            cfg["n_train_sites"],
            cfg["subset_seed"],
            cfg["seed"],
            cfg["loss"]["name"],
        )
    )


# ==========================================================================
# Split preparation (Stage 2b)
#
# THE INVARIANT: validation and test are ALWAYS the reference files the pipeline
# wrote. This function never regenerates them; only the TRAINING file changes
# with the stratification strategy. That is what makes stepwise vs. energy
# directly comparable. `verify_val_test_untouched` proves it every run.
#
# n_train_sites subsetting (nested subsets) is still 2c; a non-default value
# raises here so nothing silently trains on the full set under a subset id.
# ==========================================================================

def _sha256(path):
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_val_test_untouched(cfg, val_file, test_file):
    """Assert val/test are exactly the reference split — SITES and BYTES.

    Two independent checks:
      1. Site check: the physical vacancy sites present in val/test equal the
         reference sets recorded in split_summary.json. (Catches any change to
         *which* configurations are in val/test.)
      2. Byte check: sha256 of val/test is stable across every run/strategy,
         cached in experiments/valtest_checksums.json. (Catches any change to
         the *contents*, even if the site set happened to match.)
    Raises AssertionError with a specific message if either check fails.
    """
    from ase.io import read

    with open(cfg["split_summary"]) as handle:
        summary = json.load(handle)
    ref_val = set(summary["validation_sites"])
    ref_test = set(summary["test_sites"])

    from evaluate import physical_defect_key

    def sites(path):
        return {physical_defect_key(a) for a in read(str(path), index=":", format="extxyz")}

    got_val, got_test = sites(val_file), sites(test_file)
    assert got_val == ref_val, (
        f"VALIDATION sites changed!\n  expected {sorted(ref_val)}\n  got      {sorted(got_val)}"
    )
    assert got_test == ref_test, (
        f"TEST sites changed!\n  expected {sorted(ref_test)}\n  got      {sorted(got_test)}"
    )

    # Byte-level stability across strategies/runs.
    checks_path = Path(cfg["run_root"]) / "experiments" / "valtest_checksums.json"
    current = {"val": _sha256(val_file), "test": _sha256(test_file)}
    if checks_path.exists():
        with open(checks_path) as handle:
            stored = json.load(handle)
        assert stored == current, (
            "val/test file CONTENTS changed since the first run!\n"
            f"  stored  {stored}\n  current {current}"
        )
    else:
        checks_path.parent.mkdir(parents=True, exist_ok=True)
        with open(checks_path, "w") as handle:
            json.dump(current, handle, indent=2)
    return True


def select_training_sites(cfg):
    """Return the sorted training sites for this run's n_train_sites.

    size 20 -> all reference training sites; otherwise the nested, composition-
    stratified subset of that size (subset_seed, separate from the model seed).
    """
    with open(cfg["split_summary"]) as handle:
        full_train = json.load(handle)["train_sites"]

    size = int(cfg["n_train_sites"])
    if size == 20:
        return sorted(full_train)

    from subsample import build_nested_subsets

    _, subsets = build_nested_subsets(full_train, subset_seed=cfg["subset_seed"])
    return subsets[size]


def training_file_for(cfg, selected_sites, size, strategy):
    """Path to the training file for (size, strategy), generating+caching if needed.

    Anchor case: stepwise + full 20 sites reuses the pipeline's reference
    train.extxyz byte-for-byte (so the known-good full-data run is unchanged).
    Every other (size, strategy) is built from the raw trajectories restricted
    to `selected_sites`, cached under a size/strategy/seed-keyed directory.
    """
    if strategy == "stepwise" and size == 20:
        return cfg["train_file"]  # reference anchor, identical to the pipeline

    from subsample import build_training_frames, write_training_file

    out_path = (
        Path(cfg["run_root"])
        / f"data_{strategy}_{size}sites_seed{cfg['subset_seed']}"
        / "train.extxyz"
    )
    if out_path.exists():
        return str(out_path)  # deterministic; reuse the cached file

    frames = build_training_frames(
        raw_data_file=cfg["raw_data_file"],
        train_sites=selected_sites,
        strategy=strategy,
        frames_per_trajectory=cfg["frames_per_trajectory"],
        energy_threshold_eV=float(cfg["energy_frame_min_diff_meV"]) * 1e-3,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_training_file(frames, out_path)
    print(f"Built {strategy} train ({size} sites, {len(frames)} frames): {out_path}")
    return str(out_path)


def prepare_split(cfg):
    size = int(cfg["n_train_sites"])
    if size not in (4, 8, 12, 16, 20):
        raise ValueError(f"n_train_sites must be one of 4/8/12/16/20, got {size}")
    strategy = cfg["stratification"]
    if strategy not in ("stepwise", "energy"):
        raise ValueError(f"Unknown stratification: {strategy!r}")

    # Validation and test are the reference files, unconditionally. Verify it.
    val_file, test_file = cfg["val_file"], cfg["test_file"]
    verify_val_test_untouched(cfg, val_file, test_file)

    # Only the training set depends on (size, strategy); val/test never change.
    selected_sites = select_training_sites(cfg)
    train_file = training_file_for(cfg, selected_sites, size, strategy)

    return train_file, val_file, test_file


# ==========================================================================
# MACE training config assembly + call
# ==========================================================================

def _read_frames_with_retry(path, attempts=5, delay=0.5):
    """Read all frames from an extxyz file, tolerating a brief window in which a
    concurrently-(re)built subset file is momentarily absent on a shared
    filesystem (NFS/Lustre metadata lag under many concurrent SLURM jobs).

    Retries ONLY on FileNotFoundError, and does not change which frames are read
    or their contents -- purely I/O robustness. Partial-read corruption is
    prevented upstream by the atomic write in subsample.write_training_file.
    """
    from ase.io import read

    for attempt in range(attempts):
        try:
            return read(str(path), index=":", format="extxyz")
        except FileNotFoundError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay)


def _elements_in(path):
    """Set of atomic numbers present in an extxyz file."""
    zs = set()
    for atoms in _read_frames_with_retry(path):
        zs.update(int(z) for z in atoms.numbers)
    return zs


def build_run_e0(cfg, train_file, val_file, test_file, run_dir):
    """Write a per-run E0 file matching this run's element set.

    Flagged science-adjacent decision: MACE builds its z-table from the elements
    present in train+valid+test and REQUIRES the E0 set to match it exactly. A
    training subset can contain fewer elements than the full dataset, so the
    shared 12-element mace_E0s.json would over-specify and crash (mat shapes
    12x1 vs Nx10). We therefore filter the SAME PBEsol reference down to exactly
    the elements this run sees. E0 *values* are unchanged; for the full 20-site
    run the union is all 12, so the file is identical to the original.
    """
    with open(cfg["e0_file"]) as handle:
        full = {int(k): v for k, v in json.load(handle).items()}

    zs = set()
    for path in (train_file, val_file, test_file):
        zs |= _elements_in(path)

    missing = sorted(z for z in zs if z not in full)
    if missing:
        raise ValueError(f"PBEsol E0 reference is missing elements: {missing}")

    subset = {z: full[z] for z in sorted(zs)}
    out_path = Path(run_dir) / "mace_E0s_run.json"
    with open(out_path, "w") as handle:
        json.dump(subset, handle, indent=2)
    return str(out_path), sorted(zs)


def build_mace_config(cfg, run_dir, train_file, val_file, test_file, run_id):
    """Assemble the MACE run_train config from the merged experiment config.

    The init preset (scratch/foundation) supplies the training-mechanics
    fields copied verbatim from the pipeline; we then layer on names, dirs,
    data files, seed, loss weights and (scratch only) architecture.
    """
    init = cfg["init"]
    preset = deepcopy(cfg["schedule"][init])

    mace = dict(preset)  # start from the init-specific template
    mace.update(
        {
            "model": "MACE",
            "name": run_id,
            "model_dir": str(run_dir / "models"),
            "log_dir": str(run_dir / "logs"),
            "checkpoints_dir": str(run_dir / "checkpoints"),
            "results_dir": str(run_dir / "results"),
            "train_file": str(train_file),
            "valid_file": str(val_file),
            "test_file": str(test_file),
            "energy_key": cfg["energy_key"],
            "forces_key": cfg["forces_key"],
            "E0s": str(cfg["e0_file"]),
            "device": cfg["device"],
            "default_dtype": cfg["default_dtype"],
            "seed": cfg["seed"],
            "energy_weight": cfg["loss"]["energy_weight"],
            "forces_weight": cfg["loss"]["forces_weight"],
        }
    )

    # Architecture applies to from-scratch models only. For foundation runs the
    # architecture is inherited from the foundation model, so we do NOT inject
    # r_max/num_channels/... (flagged to the user).
    if init == "scratch":
        # Resolve the NAMED architecture preset (L1x64, medium, ...) so the
        # run-id's {arch} token genuinely determines the network size, instead
        # of the name being cosmetic. num_interactions is now threaded too.
        arch = cfg["arch_presets"][cfg["architecture"]["name"]]
        mace.update(
            {
                "r_max": arch["r_max"],
                "num_channels": arch["num_channels"],
                "max_L": arch["max_L"],
                "correlation": arch["correlation"],
                "num_interactions": arch["num_interactions"],
            }
        )
    return mace


def save_yaml(config, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    return path


def train_mace(config_path, forces_p=2, distance_weighted=False):
    """Invoke MACE exactly as the pipeline did (section 7).

    forces_p selects the power of the forces-loss term: 2 (default) is the stock
    squared error -- a no-op that leaves MACE's WeightedEnergyForcesLoss untouched
    and byte-identical to the completed runs; 3/4 swap only square -> abs**p.
    """
    import logging

    import power_loss

    power_loss.install(forces_p)
    # Distance-weighted forces loss: per-atom weights exp(-d/lambda) are
    # carried in the per-atom REF_charges array (see analysis/make_weights.py).
    import distance_loss
    distance_loss.install(distance_weighted)

    from mace.cli.run_train import main as mace_run_train_main

    old_argv = sys.argv[:]
    try:
        logging.getLogger().handlers.clear()
        sys.argv = ["mace_run_train", "--config", str(config_path)]
        mace_run_train_main()
    finally:
        sys.argv = old_argv


# ==========================================================================
# Post-training bookkeeping
# ==========================================================================

def resolve_model_path(cfg, run_dir, run_id):
    """Pick which model file to evaluate.

    Matches the Stage-1 reproduction: when SWA is on (scratch) the SWA /
    stage-two checkpoint is the canonical model; otherwise (foundation) the
    plain exported model is used. (Flagged to the user.)
    """
    seed = cfg["seed"]
    swa = bool(cfg["schedule"][cfg["init"]].get("swa", False))
    stage_two = run_dir / "checkpoints" / f"{run_id}_run-{seed}_stagetwo.model"
    plain = run_dir / "models" / f"{run_id}.model"
    if swa and stage_two.exists():
        return stage_two
    return plain


def parse_gradient_updates(run_dir):
    """Return MACE's own 'Number of gradient updates: N' from the training log.

    MACE prints this once during optimizer setup (verified against the 2a smoke
    log: 'Number of gradient updates: 1091'). This is the authoritative count.

    CAVEAT: MACE computes it as the PLANNED total for max_num_epochs. It equals
    the number of updates actually run only when training is not cut short by
    early stopping. Under the deterministic schedule (early stopping effectively
    off) planned == actual, so this value is exact. Returns None if not found.
    """
    log_dir = run_dir / "logs"
    logs = list(log_dir.rglob("*.log")) if log_dir.exists() else []
    pattern = re.compile(r"Number of gradient updates:\s*(\d+)")
    value = None
    for log_path in logs:
        for m in pattern.finditer(log_path.read_text(errors="ignore")):
            value = int(m.group(1))  # keep the last occurrence
    return value


def parse_epochs_run(run_dir):
    """Actual epochs trained, from the highest 'Epoch N:' line in the log + 1.

    IMPORTANT: do NOT count checkpoint files — MACE keeps only the best-
    validation SWA checkpoints (not one per epoch), so the highest checkpoint
    index is the best-validation epoch, not the training length. The Wave-1
    logs showed this directly: training ran to 'Epoch 199 / Training complete'
    (200 epochs), but the top checkpoint was epoch-152_swa (best val).
    """
    log_dir = run_dir / "logs"
    logs = list(log_dir.rglob("*.log")) if log_dir.exists() else []
    pattern = re.compile(r"Epoch (\d+):")
    highest = None
    for log_path in logs:
        for m in pattern.finditer(log_path.read_text(errors="ignore")):
            e = int(m.group(1))
            highest = e if highest is None else max(highest, e)
    return (highest + 1) if highest is not None else None


def count_epochs_and_steps(cfg, run_dir, train_file):
    """Return (epochs_run, gradient_steps).

    epochs_run: actual epochs trained, parsed from the log (see parse_epochs_run).
    Falls back to the highest checkpoint index + 1 only if the log is missing
    (that fallback under-reports when MACE keeps only best-val checkpoints).

    gradient_steps: MACE's own 'Number of gradient updates' read from the log
    (see parse_gradient_updates). Falls back to MACE's accounting formula
    floor(epochs_run * n_train / batch) only if the log line is missing.
    """
    epochs_run = parse_epochs_run(run_dir)
    if epochs_run is None:
        checkpoints = list((run_dir / "checkpoints").glob("*.pt")) + list(
            (run_dir / "checkpoints").glob("*epoch*")
        )
        epochs = [
            int(m.group(1))
            for p in checkpoints
            if (m := re.search(r"epoch-(\d+)", p.name))
        ]
        epochs_run = (max(epochs) + 1) if epochs else None

    gradient_steps = parse_gradient_updates(run_dir)
    if gradient_steps is None and epochs_run is not None:
        n_train = sum(1 for _ in _iter_frames(train_file))
        batch = int(cfg["schedule"][cfg["init"]]["batch_size"])
        gradient_steps = (epochs_run * n_train) // batch  # MACE-style floor
    return epochs_run, gradient_steps


def _iter_frames(path):
    yield from _read_frames_with_retry(path)


# ==========================================================================
# Master CSV
# ==========================================================================

# Stable column order. Training-only fields are null for eval-only rows.
MASTER_COLUMNS = [
    "run_id", "status",
    "arch", "init", "n_train_sites", "subset_seed", "model_seed",
    "loss", "stratification", "foundation_model",
    "epochs_run", "gradient_steps", "batch_size", "max_num_epochs", "patience",
    "model_evaluated", "test_file", "eval_dir",
    "energy_MAE_meV_per_atom", "energy_RMSE_meV_per_atom",
    "force_MAE_eV_per_A", "force_RMSE_eV_per_A",
    "force_component_median_error_eV_per_A",
    "accuracy_within_25meV_per_atom", "accuracy_within_50meV_per_atom",
    "mean_relative_energy_MAE_eV", "ground_state_accuracy", "mean_spearman",
    "mean_energy_above_dft_min_MAE_eV",
]


def metrics_to_row(metrics):
    """Flatten the evaluate() metrics dict into the scalar CSV columns."""
    rel = metrics.get("relative_energy_summary", {})
    return {
        "energy_MAE_meV_per_atom": metrics["energy_MAE_meV_per_atom"],
        "energy_RMSE_meV_per_atom": metrics["energy_RMSE_meV_per_atom"],
        "force_MAE_eV_per_A": metrics["force_MAE_eV_per_A"],
        "force_RMSE_eV_per_A": metrics["force_RMSE_eV_per_A"],
        "force_component_median_error_eV_per_A": metrics[
            "force_component_median_error_eV_per_A"
        ],
        "accuracy_within_25meV_per_atom": metrics["accuracy_within_25meV_per_atom"],
        "accuracy_within_50meV_per_atom": metrics["accuracy_within_50meV_per_atom"],
        "mean_relative_energy_MAE_eV": rel.get("mean_relative_energy_MAE_eV"),
        "ground_state_accuracy": rel.get("ground_state_accuracy"),
        "mean_spearman": rel.get("mean_spearman"),
        "mean_energy_above_dft_min_MAE_eV": rel.get("mean_energy_above_dft_min_MAE_eV"),
    }


def append_master_row(csv_path, row):
    """Append one row, keyed by run_id. Re-running a run_id replaces its row."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([row])
    if csv_path.exists():
        existing = pd.read_csv(csv_path)
        existing = existing[existing["run_id"] != row["run_id"]]
        frame = pd.concat([existing, frame], ignore_index=True)
    # Keep a stable, documented column order (extra keys appended at the end).
    columns = MASTER_COLUMNS + [c for c in frame.columns if c not in MASTER_COLUMNS]
    frame = frame.reindex(columns=columns)
    frame.to_csv(csv_path, index=False)
    return csv_path


# ==========================================================================
# Orchestration
# ==========================================================================

def base_row(cfg, run_id, status):
    """Config-echo columns shared by trained and eval-only rows."""
    init = cfg["init"]
    preset = cfg["schedule"].get(init, {})
    return {
        "run_id": run_id,
        "status": status,
        "arch": cfg["architecture"]["name"],
        "init": init,
        "n_train_sites": cfg["n_train_sites"],
        "subset_seed": cfg["subset_seed"],
        "model_seed": cfg["seed"],
        "loss": cfg["loss"]["name"],
        "stratification": cfg["stratification"],
        "foundation_model": preset.get("foundation_model"),
        "batch_size": preset.get("batch_size"),
        "max_num_epochs": preset.get("max_num_epochs"),
        "patience": preset.get("patience"),
        "test_file": cfg["test_file"],
    }


def run_training_experiment(cfg, base_path, override_path, smoke=False, dry_run=False):
    cfg = resolve_paths(cfg)
    run_id = build_run_id(cfg)
    experiments_dir = Path(cfg["run_root"]) / "experiments"
    run_dir = experiments_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    master_csv = experiments_dir / "master_results.csv"

    # Smoke test: tiny cap so the whole pipeline runs in ~minutes. Also shrink
    # start_swa (if set) so both stages still fire, and keep patience >= cap so
    # the deterministic (no-early-stop) behaviour is what gets exercised.
    if smoke:
        preset = cfg["schedule"][cfg["init"]]
        preset["max_num_epochs"] = 2
        preset["patience"] = 1000
        if "start_swa" in preset:
            preset["start_swa"] = 1

    train_file, val_file, test_file = prepare_split(cfg)

    # Record the fully-merged config next to the run for provenance.
    save_yaml(cfg, run_dir / "resolved_config.yml")

    row = base_row(cfg, run_id, status="smoke" if smoke else "ok")

    if dry_run:
        # Local plumbing check only: skip MACE + MACECalculator, write a row
        # with blank metrics so the CSV schema can be verified without a GPU.
        row["status"] = "dry_run"
        row["model_evaluated"] = None
        row["eval_dir"] = None
        row["epochs_run"] = None
        row["gradient_steps"] = None
        append_master_row(master_csv, row)
        print(f"[dry-run] wrote row for {run_id} to {master_csv}")
        return row

    # Build a per-run E0 file whose element set matches this run's data (see
    # build_run_e0). Full-20 reproduces the original 12-element file exactly.
    e0_path, e0_zs = build_run_e0(cfg, train_file, val_file, test_file, run_dir)
    cfg["e0_file"] = e0_path
    print(f"Run E0 set ({len(e0_zs)} elements): {e0_zs}")

    # 1) Train.
    mace_config = build_mace_config(
        cfg, run_dir, train_file, val_file, test_file, run_id
    )
    config_path = save_yaml(mace_config, run_dir / "mace_config.yml")
    train_mace(config_path, forces_p=int(cfg["loss"].get("forces_p", 2)),
               distance_weighted=bool(cfg["loss"].get("distance_weighted", False)))

    # 2) Locate the model and record training effort.
    model_path = resolve_model_path(cfg, run_dir, run_id)
    epochs_run, gradient_steps = count_epochs_and_steps(cfg, run_dir, train_file)

    # 3) Evaluate with the Stage-1 evaluator (imported here to keep dry-runs light).
    from evaluate import evaluate

    eval_dir = run_dir / "evaluation"
    out = evaluate(
        model_path=model_path,
        test_file=test_file,
        output_dir=eval_dir,
        label=run_id,
        device=cfg["device"],
        default_dtype=cfg["default_dtype"],
    )

    # 4) Write the master row.
    row.update(
        {
            "model_evaluated": str(model_path),
            "eval_dir": str(eval_dir),
            "epochs_run": epochs_run,
            "gradient_steps": gradient_steps,
        }
    )
    row.update(metrics_to_row(out["metrics"]))
    append_master_row(master_csv, row)
    print(f"Wrote master row for {run_id} to {master_csv}")
    return row


def run_eval_only(cfg, model_path, label, run_id):
    """Evaluate an existing model (e.g. raw foundation, zero-shot)."""
    cfg = resolve_paths(cfg)
    run_id = run_id or f"{label}_evalonly"
    experiments_dir = Path(cfg["run_root"]) / "experiments"
    eval_dir = experiments_dir / run_id / "evaluation"
    master_csv = experiments_dir / "master_results.csv"

    from evaluate import evaluate

    out = evaluate(
        model_path=model_path,
        test_file=cfg["test_file"],
        output_dir=eval_dir,
        label=label,
        device=cfg["device"],
        default_dtype=cfg["default_dtype"],
    )

    # Training-only fields intentionally null for eval-only rows.
    row = {
        "run_id": run_id,
        "status": "eval_only",
        "arch": None, "init": None, "n_train_sites": None,
        "subset_seed": None, "model_seed": None, "loss": None,
        "stratification": None, "foundation_model": None,
        "epochs_run": None, "gradient_steps": None, "batch_size": None,
        "max_num_epochs": None, "patience": None,
        "model_evaluated": str(model_path),
        "test_file": cfg["test_file"], "eval_dir": str(eval_dir),
    }
    row.update(metrics_to_row(out["metrics"]))
    append_master_row(master_csv, row)
    print(f"Wrote eval-only master row for {run_id} to {master_csv}")
    return row


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="base_config.yml")
    p.add_argument("--override", default=None, help="Per-run override YAML.")
    p.add_argument("--smoke", action="store_true",
                   help="Cap training at 2 epochs (patience 2) for a fast end-to-end test.")
    p.add_argument("--dry-run", action="store_true",
                   help="Skip MACE; write a blank-metric row to verify plumbing locally.")
    # Eval-only mode.
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--model", default=None, help="Model path for --eval-only.")
    p.add_argument("--label", default="model", help="Label for --eval-only.")
    p.add_argument("--run-id", default=None, help="Explicit run-id for --eval-only.")
    return p.parse_args()


def main():
    args = _parse_args()
    cfg = load_config(args.base, args.override)

    if args.eval_only:
        if not args.model:
            sys.exit("--eval-only requires --model")
        run_eval_only(cfg, args.model, args.label, args.run_id)
        return

    run_training_experiment(
        cfg, args.base, args.override, smoke=args.smoke, dry_run=args.dry_run
    )


if __name__ == "__main__":
    main()
