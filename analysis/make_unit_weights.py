"""Write unit per-atom weights (1.0) into val/test so the distance-weighted
runs validate on the SAME unweighted metric as every other arm. Keeps
checkpoint selection and cross-arm comparison on a common yardstick.

Usage: python analysis/make_unit_weights.py SRC.extxyz DST.extxyz"""
import sys, numpy as np
from ase.io import read, write
src, dst = sys.argv[1], sys.argv[2]
fr = read(src, index=":")
for a in fr:
    a.arrays["REF_charges"] = np.ones(len(a))
write(dst, fr, format="extxyz")
print(f"wrote {dst}: {len(fr)} frames, unit weights")
