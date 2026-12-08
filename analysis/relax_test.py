"""Relax ShakeNBreak starting structures with the MLIP and compare to DFT.

Start geometries come from the RAW file (true step0 distortions; the processed
splits are subsampled and their step0 is sometimes already relaxed). DFT
references come from the processed test file, which carries REF_energy and the
converged final frame. Labels and atom ordering match exactly between the two.

Both input paths are hard-coded relative to the project directory (raw/ and
site_split_v1/data/test.extxyz), so run it from there (see slurm/slurm_relax.sh):
    python analysis/relax_test.py MODEL DEFECT_PREFIX OUT.csv
"""
import sys
import numpy as np, pandas as pd
from ase.io import read
from ase.optimize import FIRE
from ase.geometry import get_distances
from mace.calculators import MACECalculator

model, defect, out = sys.argv[1], sys.argv[2], sys.argv[3]
FMAX, STEPS = 0.05, 300

raw = {a.info["defect"]: a for a in
       read("raw/Y_oxides_processed_data_all_frames_32_defects_2024_05_15_15_39.extxyz", index=":")
       if a.info.get("defect","").startswith(defect)}
proc = [a for a in read("site_split_v1/data/test.extxyz", index=":")
        if a.info["defect"].startswith(defect)]
final = {}
for a in proc:
    base, s = a.info["defect"].rsplit("_step",1)
    if base not in final or int(s) > final[base][0]:
        final[base] = (int(s), a)

calc = MACECalculator(model_paths=model, device="cuda", default_dtype="float32")
rows = []
for base, (laststep, dft) in sorted(final.items()):
    start = raw.get(f"{base}_step0")
    if start is None: continue
    at = start.copy(); at.calc = calc
    e_start = at.get_potential_energy()
    opt = FIRE(at, logfile=None)
    opt.run(fmax=FMAX, steps=STEPS)
    e_mlip = at.get_potential_energy()
    fmax_end = np.abs(at.get_forces()).max()
    # geometry comparison: per-atom min-image displacement vs the DFT endpoint
    _, dmat = get_distances(at.positions, dft.positions, cell=at.cell, pbc=True)
    disp = np.diag(dmat)
    rows.append(dict(trajectory=base.replace(defect+"_",""),
                     E_mlip=e_mlip, E_dft=dft.info["REF_energy"],
                     steps=opt.get_number_of_steps(), fmax=fmax_end,
                     rmsd=np.sqrt((disp**2).mean()), max_disp=disp.max()))
    print(f"  {rows[-1]['trajectory'][:30]:32s} {opt.get_number_of_steps():4d} steps  "
          f"rmsd {rows[-1]['rmsd']:.3f} A", flush=True)

df = pd.DataFrame(rows)
df["E_mlip_rel"] = df.E_mlip - df.E_mlip.min()
df["E_dft_rel"]  = df.E_dft  - df.E_dft.min()
df.to_csv(out, index=False)
print("\n", df.round(4).to_string(index=False))
print(f"\nMLIP ground state: {df.loc[df.E_mlip.idxmin(),'trajectory']}")
print(f"DFT  ground state: {df.loc[df.E_dft.idxmin(),'trajectory']}")
print(f"Spearman of rankings: {df.E_mlip_rel.corr(df.E_dft_rel, method='spearman'):.3f}")
