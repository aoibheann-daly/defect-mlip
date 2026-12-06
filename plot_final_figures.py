"""Final learning-curve figures (CPU only, no training/GPU).

Reads master_results.csv + per_composition_breakdown.csv from the experiments
dir and writes fig1/fig2/fig3 as .png (300 dpi) + .pdf into figures/.
Filter for all panels: status=='ok' AND run_id not ending in '2s'.
"""
from __future__ import annotations
import os, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, NullLocator

plt.rcParams.update({"font.size": 12, "axes.labelsize": 12, "legend.fontsize": 10,
                     "xtick.labelsize": 11, "ytick.labelsize": 11})

SIZES = [4, 8, 12, 16, 20]
INIT_COLOR = {"scratch": "#0072B2", "foundation": "#D55E00"}     # Wong, CB-safe
FAMILY_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]


def _logx(ax):
    ax.set_xscale("log")
    ax.set_xticks(SIZES)
    ax.xaxis.set_major_formatter(FixedFormatter([str(s) for s in SIZES]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(min(SIZES) * 0.9, max(SIZES) * 1.1)


def _stats(df, value):
    """mean/min/max/n per (init, n_train_sites) across seeds."""
    g = df.groupby(["init", "n_train_sites"])[value]
    return g.agg(["mean", "min", "max", "count"]).reset_index()


def _curve_panel(df, value, ylabel, out_base, exp):
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    st = _stats(df, value)
    for init in ("scratch", "foundation"):
        s = st[st.init == init].sort_values("n_train_sites")
        c = INIT_COLOR[init]
        ax.fill_between(s.n_train_sites, s["min"], s["max"], color=c, alpha=0.15, linewidth=0)
        ax.plot(s.n_train_sites, s["mean"], "-o", color=c, label=init, zorder=3)
        pts = df[df.init == init]
        ax.scatter(pts.n_train_sites, pts[value], color=c, s=16, alpha=0.35, zorder=2)
        # annotate any point with fewer than 3 seeds
        for _, r in s.iterrows():
            if r["count"] < 3:
                ax.annotate(f"n={int(r['count'])}", (r.n_train_sites, r["mean"]),
                            textcoords="offset points", xytext=(6, 6),
                            fontsize=9, color=c)
    ax.set_yscale("log")
    _logx(ax)
    ax.set_xlabel("training sites")
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    paths = []
    for ext in ("png", "pdf"):
        p = os.path.join(exp, "figures", f"{out_base}.{ext}")
        fig.savefig(p, dpi=300)
        paths.append(p)
    plt.close(fig)
    return paths, st


def _per_composition_panel(bd, out_base, exp):
    families = sorted(bd.family.unique())
    cmap = {fam: FAMILY_COLORS[i % len(FAMILY_COLORS)] for i, fam in enumerate(families)}
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharex=True, sharey=True)
    for ax, init in zip(axes, ("scratch", "foundation")):
        sub = bd[bd.init == init]
        for fam in families:
            g = (sub[sub.family == fam]
                 .groupby("n_train_sites")["energy_MAE_meV_per_atom"].mean()
                 .reindex(SIZES))
            ax.plot(g.index, g.values, "-o", color=cmap[fam], label=fam, markersize=4)
        ax.set_yscale("log")
        _logx(ax)
        ax.set_xlabel("training sites")
        ax.grid(True, which="both", alpha=0.25)
        ax.text(0.03, 0.03, init, transform=ax.transAxes, fontsize=11, va="bottom")
    axes[0].set_ylabel("energy MAE (meV/atom)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6,
               bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    paths = []
    for ext in ("png", "pdf"):
        p = os.path.join(exp, "figures", f"{out_base}.{ext}")
        fig.savefig(p, dpi=300, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths


def main(exp):
    os.makedirs(os.path.join(exp, "figures"), exist_ok=True)
    master = pd.read_csv(os.path.join(exp, "master_results.csv"))
    m = master[(master.status == "ok") & (~master.run_id.astype(str).str.endswith("2s"))].copy()
    m = m[m.n_train_sites.isin(SIZES)]

    p1, st_e = _curve_panel(m, "energy_MAE_meV_per_atom", "energy MAE (meV/atom)", "fig1_energy_curve", exp)
    p2, st_f = _curve_panel(m, "force_MAE_eV_per_A", "force MAE (eV/Å)", "fig2_force_curve", exp)

    bd = pd.read_csv(os.path.join(exp, "per_composition_breakdown.csv"))
    bd = bd[~bd.run_id.astype(str).str.endswith("2s")]
    p3 = _per_composition_panel(bd, "fig3_per_composition", exp)

    print("wrote:")
    for p in p1 + p2 + p3:
        print("  ", p)
    print("\n=== PANEL 1 energy_MAE_meV_per_atom (mean/min/max/n) ===")
    print(st_e.round(3).to_string(index=False))
    print("\n=== PANEL 2 force_MAE_eV_per_A (mean/min/max/n) ===")
    print(st_f.round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="/content/drive/MyDrive/Y_oxide_MACE/site_split_v1/experiments")
    main(ap.parse_args().exp)
