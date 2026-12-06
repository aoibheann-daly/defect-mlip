"""Standalone evaluation for the Y-oxide MACE defect-MLIP pipeline.

Stage 1 of the refactor. This module takes a trained MACE model plus a test
`.extxyz` file and computes the full metric suite, saving BOTH aggregate
metrics and per-frame predictions to disk.

Design notes for whoever is reading this next:

* The core metric arithmetic (energy/force MAE+RMSE, the 50/90/95/99/100
  percentiles, the largest-force-error inspector, and the per-site
  relative-energy + Spearman analysis) is lifted VERBATIM from
  ``Y_oxide_MACE_full_pipeline.py`` sections 9-10. It is copied here rather
  than imported because the pipeline runs side effects at import time
  (Google Drive mount, GPU assertion, data decompression, training config).
  Keeping the formulas byte-identical is what lets the known-good headline
  numbers reproduce exactly. In a later stage the pipeline can be made to
  import these functions instead of duplicating them.

* Everything the pipeline did NOT already compute is grouped under
  "additional metrics" and clearly commented. These are additive; they do
  not alter any existing definition.

* The science (split logic, E0 handling, metric definitions) is unchanged.
  New metric *definitions* introduced here are documented inline so they can
  be reviewed.

CLI usage:

    python evaluate.py --model PATH/to.model --test PATH/to/test.extxyz \
        --output-dir PATH/to/eval_out --label "scratch stage two"
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import argparse
import json
import re

import numpy as np
import pandas as pd
from ase.io import read
from scipy.stats import spearmanr


# ---------------------------------------------------------------------------
# Defect identity helpers (verbatim from pipeline section 3).
#
# These parse the ASE `info["defect"]` label. We need them here because the
# regime split and the per-site relative-energy analysis both group frames by
# trajectory / physical vacancy site.
# ---------------------------------------------------------------------------

def trajectory_key(atoms):
    """One starting distortion and all of its relaxation steps."""
    return re.sub(r"_step\d+$", "", str(atoms.info["defect"]))


def physical_defect_key(atoms):
    """One physical oxygen-vacancy site, including every starting distortion."""
    key = trajectory_key(atoms)
    return re.sub(r"_(Bond_Distortion_.*|Unperturbed)$", "", key)


def step_number(atoms):
    """Relaxation step index; step0 is the initial (large-distortion) geometry."""
    match = re.search(r"_step(\d+)$", str(atoms.info["defect"]))
    return int(match.group(1)) if match else -1


# ---------------------------------------------------------------------------
# Prediction (based on pipeline `predict_frames`, section 9).
#
# The concatenated F_pred / F_ref arrays are built in exactly the same order
# as the pipeline (frames in file order, atoms in atom order) so that the
# aggregate force metrics reproduce to the last digit. We additionally keep
# the per-frame force arrays so that the regime split and the per-frame dump
# can be computed without a second pass. Keeping the per-frame lists does not
# change the concatenated arrays.
# ---------------------------------------------------------------------------

def predict_frames(frames, calculator):
    energy_pred, energy_ref, atom_counts = [], [], []
    force_pred, force_ref = [], []

    for ref in frames:
        energy_ref.append(float(ref.info["REF_energy"]))
        force_ref.append(np.asarray(ref.arrays["REF_forces"]))
        atom_counts.append(len(ref))

        pred = ref.copy()
        pred.calc = calculator
        energy_pred.append(float(pred.get_potential_energy()))
        force_pred.append(np.asarray(pred.get_forces()))

    return {
        "E_pred": np.asarray(energy_pred),
        "E_ref": np.asarray(energy_ref),
        "N": np.asarray(atom_counts),
        "F_pred": np.concatenate(force_pred),
        "F_ref": np.concatenate(force_ref),
        # Additional: kept for regime split / per-frame dump only.
        "F_pred_per_frame": force_pred,
        "F_ref_per_frame": force_ref,
    }


# ---------------------------------------------------------------------------
# Worst-N force errors (generalises pipeline `inspect_largest_force_error`).
#
# The pipeline reported only the single largest force-component error. The
# n=1 result here is identical to the pipeline's; n>1 walks down the sorted
# list of |component error| values. Each entry is mapped back to its frame,
# atom and Cartesian component using the same cumulative-length search.
# ---------------------------------------------------------------------------

def worst_force_errors(frames, result, n=3):
    absolute_error = np.abs(result["F_pred"] - result["F_ref"])
    frame_ends = np.cumsum([len(atoms) for atoms in frames])

    # Indices of the n largest component errors, largest first.
    flat = absolute_error.ravel()
    top_flat = np.argsort(flat)[::-1][:n]

    entries = []
    for flat_index in top_flat:
        global_atom, component = np.unravel_index(int(flat_index), absolute_error.shape)
        frame_index = int(np.searchsorted(frame_ends, global_atom, side="right"))
        frame_start = 0 if frame_index == 0 else int(frame_ends[frame_index - 1])
        local_atom = int(global_atom - frame_start)
        atoms = frames[frame_index]
        entries.append(
            {
                "defect": atoms.info["defect"],
                "frame_index": frame_index,
                "atom_index": local_atom,
                "element": atoms[local_atom].symbol,
                "component": "xyz"[component],
                "absolute_component_error_eV_per_A": float(
                    absolute_error[global_atom, component]
                ),
                "DFT_force_vector_eV_per_A": result["F_ref"][global_atom].tolist(),
                "MACE_force_vector_eV_per_A": result["F_pred"][global_atom].tolist(),
            }
        )
    return entries


# ---------------------------------------------------------------------------
# Core + additional aggregate metrics.
#
# The four headline quantities and the two percentile arrays are computed with
# the EXACT arithmetic of pipeline `evaluate_model`. Everything after the
# "ADDITIONAL METRICS" banner is new and documented per-metric.
# ---------------------------------------------------------------------------

def compute_metrics(frames, result, label):
    # --- Verbatim pipeline arithmetic (section 9) -------------------------
    energy_error = (result["E_pred"] - result["E_ref"]) / result["N"]  # eV/atom
    force_error = result["F_pred"] - result["F_ref"]                    # eV/A

    metrics = {
        "model": label,
        "energy_MAE_meV_per_atom": float(1e3 * np.mean(np.abs(energy_error))),
        "energy_RMSE_meV_per_atom": float(1e3 * np.sqrt(np.mean(energy_error**2))),
        "force_MAE_eV_per_A": float(np.mean(np.abs(force_error))),
        "force_RMSE_eV_per_A": float(np.sqrt(np.mean(force_error**2))),
    }

    energy_percentiles = np.percentile(1e3 * np.abs(energy_error), [50, 90, 95, 99, 100])
    force_percentiles = np.percentile(np.abs(force_error).ravel(), [50, 90, 95, 99, 100])
    metrics["energy_error_percentiles_50_90_95_99_100"] = energy_percentiles.tolist()
    metrics["force_error_percentiles_50_90_95_99_100"] = force_percentiles.tolist()

    # --- ADDITIONAL METRICS (new in the refactor) ------------------------

    # Median force-component error = 50th percentile of |force component error|.
    # This is the same statistic as force_percentiles[0], surfaced explicitly.
    metrics["force_component_median_error_eV_per_A"] = float(force_percentiles[0])

    # Tolerance accuracy: fraction of test FRAMES whose per-atom energy error
    # is within 25 / 50 meV/atom (same units as the headline energy MAE).
    abs_energy_meV = 1e3 * np.abs(energy_error)
    metrics["accuracy_within_25meV_per_atom"] = float(np.mean(abs_energy_meV <= 25.0))
    metrics["accuracy_within_50meV_per_atom"] = float(np.mean(abs_energy_meV <= 50.0))

    # Worst-3 energy frames (top-3 by |energy error|, meV/atom).
    energy_order = np.argsort(np.abs(energy_error))[::-1][:3]
    metrics["worst3_energy_errors"] = [
        {
            "defect": frames[i].info["defect"],
            "absolute_energy_error_meV_per_atom": float(1e3 * abs(energy_error[i])),
        }
        for i in energy_order
    ]

    # Worst-3 force components.
    metrics["worst3_force_errors"] = worst_force_errors(frames, result, n=3)
    # Preserve the pipeline's original single-entry field for continuity.
    metrics["largest_force_error"] = metrics["worst3_force_errors"][0]

    # Regime split: step0 (initial large-distortion geometry, where the huge
    # >50 eV/A force errors live) vs. all relaxed steps. Same MAE/RMSE
    # definitions, restricted to each subset of frames.
    metrics["regime_split"] = _regime_split(frames, result)

    return metrics


def _regime_split(frames, result):
    """Energy/force MAE+RMSE split into step0 frames vs. the rest."""
    is_step0 = np.array([step_number(a) == 0 for a in frames], dtype=bool)

    energy_error = (result["E_pred"] - result["E_ref"]) / result["N"]

    def subset(mask):
        if not mask.any():
            return None
        e = energy_error[mask]
        # Concatenate per-frame forces for exactly the selected frames.
        f_pred = np.concatenate([result["F_pred_per_frame"][i] for i in np.where(mask)[0]])
        f_ref = np.concatenate([result["F_ref_per_frame"][i] for i in np.where(mask)[0]])
        fe = f_pred - f_ref
        return {
            "n_frames": int(mask.sum()),
            "energy_MAE_meV_per_atom": float(1e3 * np.mean(np.abs(e))),
            "energy_RMSE_meV_per_atom": float(1e3 * np.sqrt(np.mean(e**2))),
            "force_MAE_eV_per_A": float(np.mean(np.abs(fe))),
            "force_RMSE_eV_per_A": float(np.sqrt(np.mean(fe**2))),
        }

    return {
        "step0_large_distortion": subset(is_step0),
        "relaxed_steps": subset(~is_step0),
    }


# ---------------------------------------------------------------------------
# Per-site relative energies (verbatim logic from pipeline section 10) plus
# the new "energy above DFT minimum" diagnostic.
# ---------------------------------------------------------------------------

def compute_relative_energies(frames, calculator, label):
    # Group frames into trajectories, take the final relaxed frame of each,
    # then group those finals by physical vacancy site. (Pipeline section 10.)
    by_trajectory = defaultdict(list)
    for atoms in frames:
        by_trajectory[trajectory_key(atoms)].append(atoms)

    final_frames = [
        max(trajectory_frames, key=step_number)
        for trajectory_frames in by_trajectory.values()
    ]

    finals_by_site = defaultdict(list)
    for atoms in final_frames:
        finals_by_site[physical_defect_key(atoms)].append(atoms)

    rows = []
    per_frame_above_min = []  # additional per-frame diagnostic
    for site, configs in sorted(finals_by_site.items()):
        dft = np.asarray([atoms.info["REF_energy"] for atoms in configs], dtype=float)
        predicted = []
        for atoms in configs:
            pred = atoms.copy()
            pred.calc = calculator
            predicted.append(pred.get_potential_energy())
        predicted = np.asarray(predicted)

        # --- Verbatim: each series referenced to its OWN minimum ----------
        dft_relative = dft - dft.min()
        predicted_relative = predicted - predicted.min()
        rho = (
            float(spearmanr(dft_relative, predicted_relative).correlation)
            if len(configs) > 2
            else None
        )

        # --- ADDITIONAL: energy above DFT minimum -------------------------
        # Both series referenced to the config DFT calls the ground state.
        # DFT-above-min is >= 0 by construction; predicted-above-min can be
        # negative when the model thinks another config is lower (i.e. it
        # misplaces the ground state). MAE measures how well the model keeps
        # metastable configs above the *true* ground state.
        dft_min_idx = int(np.argmin(dft))
        dft_above = dft - dft[dft_min_idx]
        pred_above = predicted - predicted[dft_min_idx]
        energy_above_dft_min_MAE = float(np.mean(np.abs(pred_above - dft_above)))

        rows.append(
            {
                "model": label,
                "physical_defect": site,
                "number_of_distortions": len(configs),
                "relative_energy_MAE_eV": float(
                    np.mean(np.abs(predicted_relative - dft_relative))
                ),
                "ground_state_correct": bool(
                    np.argmin(predicted_relative) == np.argmin(dft_relative)
                ),
                "spearman": rho,
                "energy_above_dft_min_MAE_eV": energy_above_dft_min_MAE,
            }
        )

        for atoms, d_above, p_above in zip(configs, dft_above, pred_above):
            per_frame_above_min.append(
                {
                    "physical_defect": site,
                    "defect": atoms.info["defect"],
                    "dft_energy_above_dft_min_eV": float(d_above),
                    "predicted_energy_above_dft_min_eV": float(p_above),
                }
            )

    table = pd.DataFrame(rows)
    summary = {
        "model": label,
        "mean_relative_energy_MAE_eV": float(table["relative_energy_MAE_eV"].mean()),
        "ground_state_accuracy": float(table["ground_state_correct"].mean()),
        "mean_spearman": float(table["spearman"].dropna().mean()),
        # Additional aggregate for the new diagnostic.
        "mean_energy_above_dft_min_MAE_eV": float(
            table["energy_above_dft_min_MAE_eV"].mean()
        ),
    }
    return summary, table, pd.DataFrame(per_frame_above_min)


# ---------------------------------------------------------------------------
# Per-frame predictions dump (new: pipeline only saved aggregates + outliers).
# ---------------------------------------------------------------------------

def per_frame_table(frames, result):
    energy_error = (result["E_pred"] - result["E_ref"]) / result["N"]
    rows = []
    for i, atoms in enumerate(frames):
        fe = result["F_pred_per_frame"][i] - result["F_ref_per_frame"][i]
        rows.append(
            {
                "frame_index": i,
                "defect": atoms.info["defect"],
                "trajectory": trajectory_key(atoms),
                "physical_defect": physical_defect_key(atoms),
                "step": step_number(atoms),
                "is_step0": step_number(atoms) == 0,
                "n_atoms": int(result["N"][i]),
                "E_ref_eV": float(result["E_ref"][i]),
                "E_pred_eV": float(result["E_pred"][i]),
                "energy_error_meV_per_atom": float(1e3 * energy_error[i]),
                "abs_energy_error_meV_per_atom": float(1e3 * abs(energy_error[i])),
                "frame_force_MAE_eV_per_A": float(np.mean(np.abs(fe))),
                "frame_force_max_error_eV_per_A": float(np.max(np.abs(fe))),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Orchestrator + CLI.
# ---------------------------------------------------------------------------

def evaluate(model_path, test_file, output_dir, label, device="cuda",
             default_dtype="float32"):
    """Run the full evaluation and write all artifacts. Returns a dict."""
    # Lazy import so the pure helpers above can be imported without a GPU/MACE.
    from mace.calculators import MACECalculator

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = read(str(test_file), index=":", format="extxyz")
    calculator = MACECalculator(
        model_paths=str(model_path), device=device, default_dtype=default_dtype
    )

    result = predict_frames(frames, calculator)
    metrics = compute_metrics(frames, result, label)
    rel_summary, rel_table, above_min_table = compute_relative_energies(
        frames, calculator, label
    )
    frame_table = per_frame_table(frames, result)

    # Fold relative-energy summary into the metrics blob so a single file holds
    # the whole aggregate picture (including mean Spearman).
    metrics["relative_energy_summary"] = rel_summary

    # --- Write artifacts --------------------------------------------------
    with open(output_dir / "metrics.json", "w") as handle:
        json.dump(metrics, handle, indent=2)
    frame_table.to_csv(output_dir / "per_frame_predictions.csv", index=False)
    rel_table.to_csv(output_dir / "relative_energy_by_defect.csv", index=False)
    above_min_table.to_csv(output_dir / "energy_above_dft_min_by_frame.csv", index=False)

    return {
        "metrics": metrics,
        "relative_summary": rel_summary,
        "relative_table": rel_table,
        "frame_table": frame_table,
    }


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="Path to the .model file")
    p.add_argument("--test", required=True, help="Path to the test .extxyz file")
    p.add_argument("--output-dir", required=True, help="Directory for evaluation output")
    p.add_argument("--label", default="model", help="Human-readable model label")
    p.add_argument("--device", default="cuda")
    p.add_argument("--default-dtype", default="float32")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    out = evaluate(
        model_path=args.model,
        test_file=args.test,
        output_dir=args.output_dir,
        label=args.label,
        device=args.device,
        default_dtype=args.default_dtype,
    )
    print(json.dumps(out["metrics"], indent=2))
