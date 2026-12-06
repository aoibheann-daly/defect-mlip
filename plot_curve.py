"""Plot the learning curve(s) from the master results CSV.

CPU-only, no GPU/MACE needed. Reads master_results.csv and draws energy-MAE and
force-MAE vs number of training sites, one series per init (scratch/foundation),
showing individual seeds (faint) and the seed mean +/- std.

Usage:
    python plot_curve.py --master /path/to/master_results.csv --out learning_curve.png
"""

from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SIZES = [4, 8, 12, 16, 20]
COLORS = {"scratch": "#1f77b4", "foundation": "#d62728"}


def plot(master, out):
    df = pd.read_csv(master)
    df = df[df["n_train_sites"].isin(SIZES) & df["model_seed"].isin([1, 2, 3])]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, col, ylabel, logy in [
        (axes[0], "energy_MAE_meV_per_atom", "Energy MAE (meV/atom)", True),
        (axes[1], "force_MAE_eV_per_A", "Force MAE (eV/Å)", True),
    ]:
        for init, sub in df.groupby("init"):
            piv = sub.pivot_table(index="n_train_sites", columns="model_seed", values=col)
            xs = piv.index.values
            seed_cols = [c for c in (1, 2, 3) if c in piv.columns]
            mean = piv[seed_cols].mean(axis=1).values
            std = piv[seed_cols].std(axis=1).values
            color = COLORS.get(init, None)
            # faint per-seed points
            for c in seed_cols:
                ax.scatter(xs, piv[c].values, s=18, alpha=0.35, color=color)
            # mean line + std band
            ax.plot(xs, mean, "-o", color=color, label=f"{init}")
            ax.fill_between(xs, mean - std, mean + std, alpha=0.15, color=color)
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("Training sites")
        ax.set_ylabel(ylabel)
        ax.set_xticks(SIZES)
        ax.axvline(12, ls="--", color="grey", lw=1, alpha=0.7)
        ax.grid(True, which="both", alpha=0.25)
        ax.legend()
    axes[0].set_title("Energy — held-out test sites")
    axes[1].set_title("Forces — held-out test sites")
    fig.suptitle("Y-oxide MACE learning curve (dashed line = full composition coverage)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--master", required=True)
    p.add_argument("--out", default="learning_curve.png")
    p.parse_args()
    args = p.parse_args()
    plot(args.master, args.out)
