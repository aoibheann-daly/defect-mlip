"""Redraw slides 5 and 7, overwriting the versions from make_deck_figs.py.

Slide 5 labels the train/test ratio at the nearest and farthest shells with
hand-placed text; slide 7 adds the "GBP 134: energy error converged" label.
Reads only results/ and writes to figures/out/. Run from the repo root, after
make_deck_figs.py.
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 16, "axes.spines.top": False, "axes.spines.right": False})
BINS = [0, 2, 3, 4, 5, 6, 8, 12]
LABELS = ["0–2", "2–3", "3–4", "4–5", "5–6", "6–8", "8–12"]
TEAL, NAVY, GREY = "#2a9d8f", "#264653", "#9aa5a8"
x = np.arange(len(LABELS))

def med(err_csv, dist_csv):
    e = pd.read_csv(err_csv).merge(pd.read_csv(dist_csv, usecols=["defect", "atom_idx", "dist_to_vac"]), on=["defect", "atom_idx"])
    e["shell"] = pd.cut(e.dist_to_vac, BINS, labels=LABELS, right=False)
    return e.groupby("shell", observed=False).force_err.median()

# ---- Slide 5 ----
train = med("results/per_atom/train12_baseline_seed1.csv", "results/atom_distances_train12.csv.gz")
test = med("results/per_atom/baseline_seed1.csv", "results/atom_distances.csv.gz")
sizes = [4, 8, 12, 16, 20]
curve = pd.DataFrame({n: med(f"results/per_atom/curve_scratch_{n}sites.csv", "results/atom_distances.csv.gz") for n in sizes})
fig, (a, b) = plt.subplots(2, 1, figsize=(7, 10))
a.plot(x, train.values, "o-", color=TEAL, lw=2.5, label="Training set")
a.plot(x, test.values, "o-", color=NAVY, lw=2.5, label="Test set (unseen defects)")
for i in [0, len(LABELS) - 1]:
    a.vlines(x[i], train.iloc[i], test.iloc[i], color=GREY, lw=2, ls=":")
a.text(x[0] + 0.12, np.sqrt(train.iloc[0] * test.iloc[0]), f"{test.iloc[0] / train.iloc[0]:.1f}×",
       fontsize=16, fontweight="bold", va="center")
a.set_ylim(bottom=0.012)
a.text(x[-1] + 0.2, 0.0138, f"{test.iloc[-1] / train.iloc[-1]:.2f}×",
       fontsize=16, fontweight="bold", ha="right", va="center")
a.set_yscale("log"); a.set_xticks(x, LABELS); a.set_xlabel("Distance from vacancy (Å)")
a.set_ylabel("Median force error (eV/Å)"); a.legend(frameon=False)
norm = curve.div(curve[4], axis=0)
cols = plt.cm.viridis(np.linspace(0, 0.9, len(LABELS)))
for i, sh in enumerate(LABELS):
    b.plot(sizes, norm.loc[sh].values, "o-", color=cols[i], lw=2, label=f"{sh} Å")
b.set_yscale("log"); b.set_xticks(sizes); b.set_xlabel("Training sites (scratch, seed 1)")
b.set_ylabel("Error relative to 4 sites"); b.legend(frameon=False, fontsize=12, ncol=2)
fig.tight_layout(); fig.savefig("figures/out/slide5_generalisation_gap.png", dpi=200)

# ---- Slide 7 ----
m = pd.read_csv("results/campaign_master_results.csv")
m = m[m.status == "ok"].copy()
# cost = training trajectories in the subset x ~GBP 0.80 per relaxation
# (~80 CPU-h x GBP 0.01/CPU-h); trajectory counts come from the training data on CSD3.
m["cost"] = m.n_train_sites.map({4: 45, 8: 90, 12: 134, 16: 178, 20: 223})
fig, (a, b) = plt.subplots(2, 1, figsize=(7, 10), sharex=True)
for init, lab, c in [("scratch", "From scratch", NAVY), ("foundation", "Fine-tuned", TEAL)]:
    g = m[m.init == init].groupby("cost")
    for ax, col in [(a, "energy_MAE_meV_per_atom"), (b, "ground_state_accuracy")]:
        mu, lo, hi = g[col].mean(), g[col].min(), g[col].max()
        ax.errorbar(mu.index, mu, yerr=[mu - lo, hi - mu], fmt="o-", color=c, lw=2.5, capsize=4, label=lab)
a.set_yscale("log"); a.axvline(134, ls="--", color=GREY)
a.text(138, 30, "£134:\nenergy error\nconverged", fontsize=13, color="#6b7477", va="center")
a.set_ylabel("Energy MAE (meV/atom)"); a.legend(frameon=False)
b.set_ylim(0, 1); b.set_ylabel("Exact ground-state accuracy"); b.set_xlabel("DFT cost of training data (£)")
fig.tight_layout(); fig.savefig("figures/out/slide7_cost_vs_accuracy.png", dpi=200)
print("Redrawn slides 5 and 7 in figures/out/")
