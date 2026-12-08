"""Experiment 2, Part 2: defect-vs-bulk error cancellation.

For scratch-stage-two and fine-tune models, on the test set:
  * take the final relaxed frame of each distortion trajectory (same "final
    frame per trajectory" logic as the relative-energy metric),
  * pair each composition to its pristine bulk cell,
  * compute the absolute-energy error on the defect cell, and the error in
    ΔE = E(defect) - E(bulk) vs DFT,
  * report per composition and overall: defect abs-energy MAE, ΔE MAE, ratio.

Energy sources (the two files store DFT energies differently):
  * defect DFT truth   -> info['REF_energy']         (preprocessed test file)
  * defect MACE        -> MACECalculator
  * bulk DFT truth     -> bulk.get_potential_energy()  (standard energy= header)
  * bulk MACE          -> MACECalculator on the bulk cell

Units: TOTAL-cell energies in eV (not per-atom); ΔE is a whole-cell quantity.
The ratio (ΔE MAE / abs MAE) is dimensionless. A ratio << 1 means MACE's errors
cancel strongly between defect and bulk.

Run:
    python experiment2/experiment2_part2.py --test test.extxyz --bulk Bulk_Supercells.extxyz \
        --scratch <stagetwo.model> --finetune <finetune.model>
"""

from __future__ import annotations

from collections import Counter, defaultdict
import argparse
import json

import numpy as np
from ase.io import read

import sys
from pathlib import Path

# Run as `python experiment2/experiment2_part2.py`: put the repo root on
# sys.path so evaluate.py can be imported. pairing_check resolves from this
# script's own directory, which Python already puts on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Identity helpers from evaluate.py; pairing helpers from pairing_check.py.
from evaluate import trajectory_key, physical_defect_key, step_number
from pairing_check import composition_key_from_site, non_o_counts

O = 8


def final_frames_by_composition(test_file):
    """Final relaxed frame of each trajectory, grouped by composition."""
    frames = read(test_file, index=":", format="extxyz")
    by_traj = defaultdict(list)
    for atoms in frames:
        by_traj[trajectory_key(atoms)].append(atoms)
    finals = [max(v, key=step_number) for v in by_traj.values()]

    by_comp = defaultdict(list)
    for atoms in finals:
        by_comp[composition_key_from_site(physical_defect_key(atoms))].append(atoms)
    return by_comp


def pair_bulks(bulk_file, by_comp, lattice_tol=1e-3):
    """Map composition -> {atoms, status}, using pairing_check.py's rule."""
    bulks = read(bulk_file, index=":", format="extxyz")
    bulk_counts = [Counter(b.get_atomic_numbers()) for b in bulks]

    bulk_map = {}
    for comp, finals in by_comp.items():
        rep = finals[0]
        dcounts = Counter(rep.get_atomic_numbers())
        target_non_o = non_o_counts(dcounts)
        cands = [i for i, bc in enumerate(bulk_counts) if non_o_counts(bc) == target_non_o]
        if not cands:
            bulk_map[comp] = {"atoms": None, "status": "NO_BULK_MATCH"}
            continue
        if len(cands) > 1:
            bulk_map[comp] = {"atoms": None, "status": "AMBIGUOUS"}
            continue
        b = bulks[cands[0]]
        o_diff = bulk_counts[cands[0]].get(O, 0) - dcounts.get(O, 0)
        cell_ok = np.abs(np.array(b.cell) - np.array(rep.cell)).max() < lattice_tol
        if o_diff != 1 or not cell_ok:
            bulk_map[comp] = {"atoms": None,
                              "status": f"MISMATCH(o_diff={o_diff},lattice_ok={cell_ok})"}
        else:
            bulk_map[comp] = {"atoms": b, "status": "OK"}
    return bulk_map


def evaluate_model(model_path, label, by_comp, bulk_map, device="cuda"):
    from mace.calculators import MACECalculator

    calc = MACECalculator(model_paths=str(model_path), device=device,
                          default_dtype="float32")

    per_comp = {}
    pooled_abs, pooled_dE = [], []
    for comp, finals in by_comp.items():
        bulk = bulk_map[comp]["atoms"]
        if bulk is None:
            per_comp[comp] = {"status": bulk_map[comp]["status"]}
            continue

        dft_bulk = float(bulk.get_potential_energy())          # energy= header
        b = bulk.copy(); b.calc = calc
        mace_bulk = float(b.get_potential_energy())
        bulk_abs_err = abs(mace_bulk - dft_bulk)

        abs_errs, dE_errs = [], []
        for atoms in finals:
            ref_def = float(atoms.info["REF_energy"])
            d = atoms.copy(); d.calc = calc
            mace_def = float(d.get_potential_energy())

            abs_err = abs(mace_def - ref_def)
            dft_dE = ref_def - dft_bulk
            mace_dE = mace_def - mace_bulk
            dE_err = abs(mace_dE - dft_dE)

            abs_errs.append(abs_err); dE_errs.append(dE_err)
            pooled_abs.append(abs_err); pooled_dE.append(dE_err)

        abs_mae, dE_mae = float(np.mean(abs_errs)), float(np.mean(dE_errs))
        per_comp[comp] = {
            "status": "OK", "n": len(finals),
            "defect_abs_MAE_eV": abs_mae,
            "bulk_abs_err_eV": bulk_abs_err,
            "dE_MAE_eV": dE_mae,
            "ratio_dE_over_abs": (dE_mae / abs_mae) if abs_mae else None,
        }

    overall = {
        "n": len(pooled_abs),
        "defect_abs_MAE_eV": float(np.mean(pooled_abs)) if pooled_abs else None,
        "dE_MAE_eV": float(np.mean(pooled_dE)) if pooled_dE else None,
    }
    if overall["defect_abs_MAE_eV"]:
        overall["ratio_dE_over_abs"] = overall["dE_MAE_eV"] / overall["defect_abs_MAE_eV"]
    return {"model": label, "per_composition": per_comp, "overall": overall}


def print_report(result):
    print(f"\n================ {result['model']} ================")
    hdr = (f"{'composition':<16}{'n':>4}{'defect absMAE':>15}{'bulk absErr':>13}"
           f"{'dE MAE':>10}{'ratio':>8}")
    print(hdr); print("-" * len(hdr))
    for comp, r in result["per_composition"].items():
        if r["status"] != "OK":
            print(f"{comp:<16}  FLAG: {r['status']}")
            continue
        print(f"{comp:<16}{r['n']:>4}{r['defect_abs_MAE_eV']:>15.4f}"
              f"{r['bulk_abs_err_eV']:>13.4f}{r['dE_MAE_eV']:>10.4f}"
              f"{r['ratio_dE_over_abs']:>8.2f}")
    o = result["overall"]
    print("-" * len(hdr))
    if o.get("defect_abs_MAE_eV") is not None:
        print(f"{'OVERALL':<16}{o['n']:>4}{o['defect_abs_MAE_eV']:>15.4f}"
              f"{'':>13}{o['dE_MAE_eV']:>10.4f}{o['ratio_dE_over_abs']:>8.2f}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test", required=True)
    p.add_argument("--bulk", required=True)
    p.add_argument("--scratch", required=True, help="scratch stage-two .model")
    p.add_argument("--finetune", required=True, help="fine-tune .model")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    by_comp = final_frames_by_composition(args.test)
    bulk_map = pair_bulks(args.bulk, by_comp)

    # Report any pairing flags up front.
    flags = {c: v["status"] for c, v in bulk_map.items() if v["status"] != "OK"}
    if flags:
        print("PAIRING FLAGS:", json.dumps(flags, indent=2))

    results = []
    for label, model in [("scratch stage two", args.scratch),
                         ("foundation fine-tune", args.finetune)]:
        res = evaluate_model(model, label, by_comp, bulk_map, args.device)
        print_report(res)
        results.append(res)

    if args.out:
        with open(args.out, "w") as h:
            json.dump({"results": results,
                       "pairing_flags": flags}, h, indent=2)
        print("\nWrote", args.out)


if __name__ == "__main__":
    main()
