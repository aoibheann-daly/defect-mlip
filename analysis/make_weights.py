"""Write per-atom distance weights into a copy of the training file.

w = exp(-d/lambda) with d = distance to vacancy, normalised to mean 1 per
frame so the total force-loss weight is redistributed rather than reduced
(otherwise the comparison with baseline is confounded by an effective
learning-rate change).

Weights are carried in the per-atom REF_charges array: MACE 0.3.16's
forces_weight is per-configuration only, but `charges` is per-atom
(AtomicData asserts charges.shape == (num_nodes,)) and our data has none.

The vacancy is located per frame exactly as in atom_distances_any.py, but here
an ambiguous assignment is a hard error rather than a skipped frame.

Usage (run from the project directory, which holds raw/Bulk_Supercells.extxyz):
    python analysis/make_weights.py SRC_train.extxyz DST_train.extxyz
"""
import sys
import numpy as np
from ase.io import read, write
from ase.geometry import get_distances
from scipy.optimize import linear_sum_assignment

LAM = 3.0
src, dst = sys.argv[1], sys.argv[2]

frames = read(src, index=":")
bulk = {a.info["defect"].replace("_Bulk",""): a
        for a in read("raw/Bulk_Supercells.extxyz", index=":")}

out, stats = [], []
for a in frames:
    comp = a.info["defect"].split("_Va_")[0]
    pris = bulk[comp]
    dO, pO = a.positions[a.numbers==8], pris.positions[pris.numbers==8]
    _, D = get_distances(pO, dO, cell=a.cell, pbc=True)
    row, _ = linear_sum_assignment(D)
    un = [i for i in range(len(pO)) if i not in set(row)]
    assert len(un) == 1, f"vacancy ambiguous in {a.info['defect']}"
    frac = np.linalg.solve(pris.cell[:].T, pO[un[0]])
    _, d = get_distances((frac @ a.cell[:])[None,:], a.positions, cell=a.cell, pbc=True)
    w = np.exp(-d[0]/LAM)
    w = w / w.mean()                      # mean 1 per frame
    a.arrays["REF_charges"] = w
    stats.append((w.min(), w.max()))
    out.append(a)

write(dst, out, format="extxyz")
s = np.array(stats)
print(f"wrote {dst}: {len(out)} frames, lambda={LAM} A")
print(f"weight range per frame: min {s[:,0].min():.3f}-{s[:,0].max():.3f}, "
      f"max {s[:,1].min():.3f}-{s[:,1].max():.3f}")
