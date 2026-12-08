"""Re-evaluate a MACE model on the test set, saving PER-ATOM force errors.

The existing per_frame_predictions.csv averages over atoms, so the
distance-resolved analysis needs a fresh pass. Output is joined downstream
on (defect, atom_idx) -- never on row index, since test.extxyz was reordered
relative to the prediction CSVs at some point.

Usage (needs a GPU; see slurm/slurm_eval.sh):
    python analysis/eval_per_atom_any.py MODEL OUT.csv FRAMES.extxyz
"""
import sys, numpy as np, pandas as pd
from ase.io import read
from mace.calculators import MACECalculator

model_path, out_csv = sys.argv[1], sys.argv[2]
frames = read(sys.argv[3], index=":")
calc = MACECalculator(model_paths=model_path, device="cuda", default_dtype="float32")

rows = []
for fi, a in enumerate(frames):
    a.calc = calc
    pred = a.get_forces()
    ref = a.arrays["REF_forces"]
    err = np.linalg.norm(pred - ref, axis=1)       # per-atom error magnitude
    mag = np.linalg.norm(ref, axis=1)
    for ai in range(len(a)):
        rows.append((a.info["defect"], ai, err[ai], mag[ai]))
    if fi % 100 == 0:
        print(f"  {fi}/{len(frames)}", flush=True)

pd.DataFrame(rows, columns=["defect","atom_idx","force_err","ref_force_mag"]) \
  .to_csv(out_csv, index=False)
print("wrote", out_csv)
