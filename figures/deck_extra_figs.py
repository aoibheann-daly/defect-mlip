"""Deck figures for slide 3 (learning curve) and slide 6 (loss variants by
distance shell). Reads only results/ and writes to figures/out/. Run from the
repo root.

Slide 6 plots, per shell, the median per-atom force error of each loss variant
divided by the baseline's for the same seed, then averaged over seeds 1-3.
"""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 16, "axes.spines.top": False, "axes.spines.right": False})
TEAL, NAVY = "#2a9d8f", "#264653"

# ---- Slide 3: learning curve ----
m = pd.read_csv("results/campaign_master_results.csv")
m = m[m.status == "ok"]
fig, (a, b) = plt.subplots(2, 1, figsize=(7, 10), sharex=True)
for init, lab, c in [("scratch", "From scratch", NAVY), ("foundation", "Fine-tuned", TEAL)]:
    g = m[m.init == init].groupby("n_train_sites")
    for ax, col in [(a, "force_MAE_eV_per_A"), (b, "energy_MAE_meV_per_atom")]:
        mu, lo, hi = g[col].mean(), g[col].min(), g[col].max()
        # Points are the seed mean; error bars span the min-max over seeds.
        ax.errorbar(mu.index, mu, yerr=[mu - lo, hi - mu], fmt="o-", color=c, lw=2.5, capsize=4, label=lab)
a.set_yscale("log"); a.set_ylabel("Force MAE (eV/Å)"); a.legend(frameon=False)
b.set_yscale("log"); b.set_ylabel("Energy MAE (meV/atom)"); b.set_xlabel("Training sites")
b.set_xticks([4, 8, 12, 16, 20])
fig.tight_layout(); fig.savefig("figures/out/slide3_learning_curve.png", dpi=200)

# ---- Slide 6: loss variants by distance shell ----
BINS = [0, 2, 3, 4, 5, 6, 8, 12]
LABELS = ["0–2", "2–3", "3–4", "4–5", "5–6", "6–8", "8–12"]
d = pd.read_csv("results/atom_distances.csv.gz", usecols=["defect", "atom_idx", "dist_to_vac"])
def shell_med(k, s):
    e = pd.read_csv(f"results/per_atom/{k}_seed{s}.csv").merge(d, on=["defect", "atom_idx"])
    e["shell"] = pd.cut(e.dist_to_vac, BINS, labels=LABELS, right=False)
    return e.groupby("shell", observed=False).force_err.median()
r = pd.DataFrame({k: pd.concat([shell_med(k, s) / shell_med("baseline", s) for s in [1, 2, 3]], axis=1).mean(axis=1)
                  for k in ["efp3", "efp4", "efdw"]})
print("Slide 6 check - median error relative to baseline:")
print(r.round(2).to_string())
fig, ax = plt.subplots(figsize=(8, 6))
for k, lab, c in [("efp3", "Power loss, p = 3", "#8ab17d"), ("efp4", "Power loss, p = 4", NAVY),
                  ("efdw", "Distance-weighted loss", "#e76f51")]:
    ax.plot(LABELS, r[k].values, "o-", lw=2.5, color=c, label=lab)
ax.axhline(1, ls="--", color="#9aa5a8")
ax.text(len(LABELS) - 1, 1.03, "baseline", ha="right", color="#9aa5a8", fontsize=13)
ax.set_xlabel("Distance from vacancy (Å)"); ax.set_ylabel("Median force error / baseline")
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig("figures/out/slide6_loss_by_shell.png", dpi=200)
print("Saved both figures in figures/out/")
