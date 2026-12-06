"""Resolve the vacancy site for each defect label.

Two passes:
  1. Per frame, find the unmatched pristine O site (optimal assignment,
     minimum-image distances).
  2. Per defect LABEL, take the majority answer and use it for every frame
     with that label.

Why per-label rather than per-frame: the vacancy is defined by which atom
doped deleted, which is ground truth recorded in the label. Extreme bond
distortions (e.g. +50%) displace neighbours far enough that per-frame
geometric assignment can pick an adjacent O site instead -- 2.7 A away in
NaYSiO4, which would smear exactly the near-defect bins this analysis exists
to measure.
"""
import collections, json
import numpy as np
from ase.io import read
from ase.geometry import get_distances
from scipy.optimize import linear_sum_assignment

TEST = "site_split_v1/data/test.extxyz"
BULK = "raw/Bulk_Supercells.extxyz"

def oxygen_positions(atoms):
    return atoms.positions[atoms.numbers == 8]

def unmatched_site(frame, pris):
    dO, pO = oxygen_positions(frame), oxygen_positions(pris)
    _, D = get_distances(pO, dO, cell=frame.cell, pbc=True)
    row, _ = linear_sum_assignment(D)
    un = [i for i in range(len(pO)) if i not in set(row)]
    return un[0] if len(un) == 1 else None

def main():
    test = read(TEST, index=":")
    bulk = {a.info["defect"].replace("_Bulk", ""): a for a in read(BULK, index=":")}

    votes = collections.defaultdict(collections.Counter)
    for a in test:
        label = a.info["defect"].split("_0_")[0]
        comp = label.split("_Va_")[0]
        s = unmatched_site(a, bulk[comp])
        if s is not None:
            votes[label][s] += 1

    sites = {}
    print("label -> resolved pristine O index (votes)")
    for label, c in sorted(votes.items()):
        site, n = c.most_common(1)[0]
        total = sum(c.values())
        sites[label] = int(site)
        note = "" if len(c) == 1 else f"   [overruled {dict(c)}]"
        print(f"  {label:28s} -> {site:3d}  ({n}/{total}){note}")

    # store the vacancy position (pristine fractional coords, so it is
    # cell-independent) for each label
    out = {}
    for label, site in sites.items():
        comp = label.split("_Va_")[0]
        pris = bulk[comp]
        pos = oxygen_positions(pris)[site]
        frac = np.linalg.solve(pris.cell[:].T, pos)
        out[label] = {"pristine_O_index": site,
                      "cart": pos.tolist(),
                      "frac": frac.tolist(),
                      "composition": comp}
    with open("vacancy_sites.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote vacancy_sites.json ({len(out)} labels)")

if __name__ == "__main__":
    main()
