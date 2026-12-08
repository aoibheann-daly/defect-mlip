"""Per-atom distance to the vacancy, computed PER FRAME.

The vacancy is located per frame by optimal assignment of the pristine O
sublattice onto the defective one; the unmatched pristine site is the vacancy.
Per-frame (not per-label) because the vacancy can MIGRATE during relaxation:
in NaYSiO4 +50% bond-distortion frames the vacancy ends up on an adjacent O
site 2.7 A away, confirmed by the original site being occupied (an O sits
0.08 A from it, carrying ~zero force) while the migrated site has its nearest
neighbour at a normal 1.49 A Si-O bond distance.

Distances use the minimum-image convention (triclinic cells, periodic).
Frames where the vacancy cannot be assigned uniquely are skipped and counted.

Usage (run from the project directory, which holds raw/Bulk_Supercells.extxyz):
    python analysis/atom_distances_any.py FRAMES.extxyz OUT.csv[.gz]
"""
import sys
import numpy as np, pandas as pd
from ase.io import read
from ase.geometry import get_distances
from scipy.optimize import linear_sum_assignment

test = read(sys.argv[1], index=":")
bulk = {a.info["defect"].replace("_Bulk",""): a
        for a in read("raw/Bulk_Supercells.extxyz", index=":")}

rows, failures = [], []
for fi, a in enumerate(test):
    comp = a.info["defect"].split("_Va_")[0]
    pris = bulk[comp]
    dO, pO = a.positions[a.numbers==8], pris.positions[pris.numbers==8]
    _, D = get_distances(pO, dO, cell=a.cell, pbc=True)
    row, _ = linear_sum_assignment(D)
    un = [i for i in range(len(pO)) if i not in set(row)]
    if len(un) != 1:
        failures.append(a.info["defect"]); continue
    frac = np.linalg.solve(pris.cell[:].T, pO[un[0]])
    vac = frac @ a.cell[:]
    _, d = get_distances(vac[None,:], a.positions, cell=a.cell, pbc=True)
    d, f = d[0], a.arrays["REF_forces"]
    for ai in range(len(a)):
        rows.append((a.info["defect"], fi, ai, int(a.numbers[ai]),
                     d[ai], np.linalg.norm(f[ai])))

df = pd.DataFrame(rows, columns=["defect","frame_idx","atom_idx","Z",
                                 "dist_to_vac","ref_force_mag"])
df.to_csv(sys.argv[2], index=False)
print(f"{len(df):,} atom-rows from {df.frame_idx.nunique()} frames  (failures: {len(failures)})")
print("distance range: %.2f to %.2f A" % (df.dist_to_vac.min(), df.dist_to_vac.max()))
print("\natoms under 1.5 A: %d (%.3f%%)" % ((df.dist_to_vac<1.5).sum(),
                                            100*(df.dist_to_vac<1.5).mean()))
print("\nref force magnitude vs distance (decile mean and median):")
df["dec"] = pd.qcut(df.dist_to_vac, 10, labels=False)
print(df.groupby("dec").agg(dist=("dist_to_vac","mean"),
                            force_mean=("ref_force_mag","mean"),
                            force_median=("ref_force_mag","median"),
                            n=("ref_force_mag","size")).round(3).to_string())
