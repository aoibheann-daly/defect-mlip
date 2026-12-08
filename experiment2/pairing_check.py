"""Experiment 2, Part 1: verify defect <-> pristine-bulk supercell pairing.

NO energies here. This only checks that each test-set defect supercell can be
matched to a pristine bulk supercell before we ever compute a formation energy.

Pairing rule (flagged to the user):
  * match a defect to the bulk with IDENTICAL counts of every non-oxygen element
    (same composition AND same supercell size);
  * require bulk_O - defect_O == 1 (exactly one missing O), all else equal;
  * require the lattice (cell matrix) to match within a tolerance.

If a composition has no bulk, an ambiguous bulk, the wrong atom-count
difference, or a mismatched lattice, that is reported as a FINDING. The script
does not work around it.

DFT settings are generally not stored in .extxyz; the script reports the
info-keys present in each file so you can see what is/ isn't verifiable here.

Run:
    python experiment2/pairing_check.py --test /path/test.extxyz --bulk /path/Bulk_Supercells.extxyz
"""

from __future__ import annotations

from collections import Counter, OrderedDict
import argparse
import json
import re

import numpy as np
from ase.data import chemical_symbols
from ase.io import read

O = 8  # atomic number of oxygen


# --- identity helpers (mirror pipeline section 3 / evaluate.py) -------------
def trajectory_key(atoms):
    return re.sub(r"_step\d+$", "", str(atoms.info["defect"]))


def physical_defect_key(atoms):
    key = trajectory_key(atoms)
    return re.sub(r"_(Bond_Distortion_.*|Unperturbed)$", "", key)


def composition_key_from_site(site_key):
    return site_key.split("_Va_", 1)[0]


def non_o_counts(counts):
    return {z: n for z, n in counts.items() if z != O}


def cellpar_str(atoms):
    a, b, c, al, be, ga = atoms.cell.cellpar()
    return f"a,b,c=({a:.3f},{b:.3f},{c:.3f}) ang=({al:.2f},{be:.2f},{ga:.2f})"


def check(test_file, bulk_file, lattice_tol=1e-3):
    bulks = read(bulk_file, index=":", format="extxyz")
    bulk_counts = [Counter(b.get_atomic_numbers()) for b in bulks]
    bulk_info_keys = set().union(*(set(b.info) for b in bulks)) if bulks else set()

    test = read(test_file, index=":", format="extxyz")
    # Representative defect frame per composition (all frames of a composition
    # share the same supercell/cell and element counts).
    reps, frame_counts = OrderedDict(), Counter()
    for atoms in test:
        comp = composition_key_from_site(physical_defect_key(atoms))
        frame_counts[comp] += 1
        reps.setdefault(comp, atoms)

    test_info_keys = set().union(*(set(a.info) for a in test)) if test else set()

    rows = []
    for comp, defect in reps.items():
        dcounts = Counter(defect.get_atomic_numbers())
        target_non_o = non_o_counts(dcounts)
        candidates = [
            i for i, bc in enumerate(bulk_counts) if non_o_counts(bc) == target_non_o
        ]

        row = {"composition": comp, "test_frames": frame_counts[comp],
               "defect_formula": defect.get_chemical_formula()}

        if not candidates:
            row.update(status="NO_BULK_MATCH", detail="no bulk with matching non-O element counts")
            rows.append(row)
            continue
        if len(candidates) > 1:
            row.update(status="AMBIGUOUS",
                       detail=f"{len(candidates)} bulk cells match non-O counts")
            rows.append(row)
            continue

        b = bulks[candidates[0]]
        bcounts = bulk_counts[candidates[0]]
        o_diff = bcounts.get(O, 0) - dcounts.get(O, 0)
        atom_diff = sum(bcounts.values()) - sum(dcounts.values())
        cell_max_diff = float(np.abs(np.array(b.cell) - np.array(defect.cell)).max())
        lattice_ok = cell_max_diff < lattice_tol

        ok = (o_diff == 1) and (atom_diff == 1) and lattice_ok
        row.update(
            status="OK" if ok else "MISMATCH",
            bulk_formula=b.get_chemical_formula(),
            oxygen_diff=o_diff,
            atom_count_diff=atom_diff,
            lattice_max_cell_diff_ang=round(cell_max_diff, 6),
            lattice_ok=lattice_ok,
            defect_cell=cellpar_str(defect),
            bulk_cell=cellpar_str(b),
        )
        rows.append(row)

    report = {
        "n_bulk_cells": len(bulks),
        "n_test_compositions": len(reps),
        "bulk_info_keys": sorted(bulk_info_keys),
        "test_info_keys": sorted(test_info_keys),
        "dft_settings_note": (
            "DFT settings (functional/k-points/cutoff) are not among the "
            "info-keys above => not verifiable from these files. Pairing assumes "
            "identical settings by dataset construction (FLAG)."
        ),
        "rows": rows,
        "all_ok": all(r["status"] == "OK" for r in rows),
    }
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test", required=True, help="test.extxyz (defect supercells)")
    p.add_argument("--bulk", required=True, help="Bulk_Supercells.extxyz")
    p.add_argument("--out", default=None, help="optional path to write the JSON report")
    args = p.parse_args()

    report = check(args.test, args.bulk)

    print(f"Bulk cells: {report['n_bulk_cells']} | test compositions: {report['n_test_compositions']}\n")
    header = f"{'composition':<16}{'status':<14}{'O diff':>7}{'atom diff':>10}{'lattice diff (A)':>18}"
    print(header)
    print("-" * len(header))
    for r in report["rows"]:
        print(f"{r['composition']:<16}{r['status']:<14}"
              f"{r.get('oxygen_diff', '-'):>7}{r.get('atom_count_diff', '-'):>10}"
              f"{r.get('lattice_max_cell_diff_ang', '-'):>18}")
    print()
    for r in report["rows"]:
        if r["status"] != "OK":
            print(f"FINDING [{r['composition']}]: {r['status']} — {r.get('detail', '')}")
            if "defect_cell" in r:
                print(f"    defect {r['defect_cell']}")
                print(f"    bulk   {r['bulk_cell']}")
    print("\nDFT settings:", report["dft_settings_note"])
    print("bulk info-keys:", report["bulk_info_keys"])
    print("test info-keys:", report["test_info_keys"])
    print("\nALL PAIRS OK ✅" if report["all_ok"] else "\nPAIRING PROBLEMS FOUND ❌ — see findings above")

    if args.out:
        with open(args.out, "w") as handle:
            json.dump(report, handle, indent=2)
        print("Wrote", args.out)


if __name__ == "__main__":
    main()
