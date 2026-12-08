"""Deck figures for slides 4, 5, 7 and 8, plus the numbers quoted on them.

Reads only results/ and writes PNGs to figures/out/. Run from the repo root,
before fix_figs.py, which redraws slides 5 and 7 over the versions saved here.

Per-atom error CSVs are joined to distances on (defect, atom_idx), never on row
order (see docs/DETAILS.md).
"""
import re, glob, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figures/out", exist_ok=True)
plt.rcParams.update({"font.size": 16, "axes.spines.top": False, "axes.spines.right": False})
BINS = [0, 2, 3, 4, 5, 6, 8, 12]
LABELS = ["0–2", "2–3", "3–4", "4–5", "5–6", "6–8", "8–12"]
TEAL, NAVY, GREY = "#2a9d8f", "#264653", "#9aa5a8"
x = np.arange(len(LABELS))

def load(err_csv, dist_csv):
    e = pd.read_csv(err_csv)
    d = pd.read_csv(dist_csv, usecols=["defect", "atom_idx", "dist_to_vac"])
    m = e.merge(d, on=["defect", "atom_idx"], how="inner")
    if len(m) != len(e):
        print(f"WARNING {err_csv}: {len(e)} rows but {len(m)} matched distances")
    m["shell"] = pd.cut(m.dist_to_vac, BINS, labels=LABELS, right=False)
    m["traj"] = m.defect.str.replace(r"_step\d+$", "", regex=True)
    m["step"] = m.defect.str.extract(r"_step(\d+)$")[0].astype(int)
    s = m[["traj", "step"]].drop_duplicates()
    s["from_end"] = s.groupby("traj").step.rank(ascending=False, method="first")
    m = m.merge(s, on=["traj", "step"])
    # Stage per frame: step0 = initial distortion; the last 3 steps of each
    # trajectory = relaxed; everything in between = mid.
    m["stage"] = np.where(m.step == 0, "initial", np.where(m.from_end <= 3, "relaxed", "mid"))
    return m

def med(m, col="force_err"):
    return m.groupby("shell", observed=False)[col].median()

# ---------- SLIDE 4 ----------
print("\n=== SLIDE 4: median force error by shell, 12-site fine-tuned baseline (test) ===")
tests = {s: load(f"results/per_atom/baseline_seed{s}.csv", "results/atom_distances.csv.gz") for s in [1, 2, 3]}
print("All stages pooled:")
print(pd.DataFrame({f"seed{s}": med(m) for s, m in tests.items()}).round(3).to_string())
r = tests[1][tests[1].stage == "relaxed"]
print("Relaxed frames, seed 1:")
print(pd.DataFrame({"error": med(r), "DFT_force": med(r, "ref_force_mag")}).round(4).to_string())
for st in ["initial", "mid", "relaxed"]:
    v = med(tests[1][tests[1].stage == st])
    print(f"near/far, {st}: 0-2 vs 8-12 = {v['0–2']/v['8–12']:.1f}x | 2-3 vs 8-12 = {v['2–3']/v['8–12']:.1f}x")

fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(x, med(r).values, "o-", color=NAVY, lw=2.5, label="Median force error")
ax.plot(x, med(r, "ref_force_mag").values, "s--", color=TEAL, lw=2.5, label="Median DFT force")
ax.set_yscale("log"); ax.set_xticks(x, LABELS)
ax.set_xlabel("Distance from vacancy (Å)"); ax.set_ylabel("Force (eV/Å)")
ax.set_title("Relaxed frames"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig("figures/out/slide4_error_vs_distance.png", dpi=200)

# ---------- SLIDE 5 ----------
print("\n=== SLIDE 5: train vs test, 12-site fine-tuned baseline, seed 1 ===")
tr = load("results/per_atom/train12_baseline_seed1.csv", "results/atom_distances_train12.csv.gz")
tt = pd.DataFrame({"train": med(tr), "test": med(tests[1])})
tt["test/train"] = tt.test / tt.train
print(tt.round(3).to_string())
print(f"Within 3 Å: train {(tr.dist_to_vac < 3).sum()} atom-frames ({100*(tr.dist_to_vac < 3).mean():.2f}%), "
      f"test {100*(tests[1].dist_to_vac < 3).mean():.2f}%")

print("\n=== SLIDE 5: scratch learning curve (seed 1), median error by shell ===")
sizes = [4, 8, 12, 16, 20]
curve = pd.DataFrame({n: med(load(f"results/per_atom/curve_scratch_{n}sites.csv", "results/atom_distances.csv.gz")) for n in sizes})
print(curve.round(3).to_string())
print("Improvement 4 -> 16 sites:")
print((curve[4] / curve[16]).round(2).to_string())

fig, (a, b) = plt.subplots(2, 1, figsize=(7, 10))
a.plot(x, tt.train.values, "o-", color=TEAL, lw=2.5, label="Training set")
a.plot(x, tt.test.values, "o-", color=NAVY, lw=2.5, label="Test set (unseen defects)")
for i in [0, len(LABELS) - 1]:
    a.annotate(f"{tt['test/train'].iloc[i]:.3g}×", (x[i], tt.test.iloc[i]), textcoords="offset points",
               xytext=(0, 10), ha="center", fontsize=16, fontweight="bold")
a.set_yscale("log"); a.set_xticks(x, LABELS); a.set_xlabel("Distance from vacancy (Å)")
a.set_ylabel("Median force error (eV/Å)"); a.legend(frameon=False)
norm = curve.div(curve[4], axis=0)
cols = plt.cm.viridis(np.linspace(0, 0.9, len(LABELS)))
for i, sh in enumerate(LABELS):
    b.plot(sizes, norm.loc[sh].values, "o-", color=cols[i], lw=2, label=f"{sh} Å")
b.set_yscale("log"); b.set_xticks(sizes); b.set_xlabel("Training sites (scratch, seed 1)")
b.set_ylabel("Error relative to 4 sites"); b.legend(frameon=False, fontsize=12, ncol=2)
fig.tight_layout(); fig.savefig("figures/out/slide5_generalisation_gap.png", dpi=200)

# ---------- SLIDE 7 ----------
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
a.set_ylabel("Energy MAE (meV/atom)"); a.legend(frameon=False)
b.set_ylim(0, 1); b.set_ylabel("Exact ground-state accuracy"); b.set_xlabel("DFT cost of training data (£)")
fig.tight_layout(); fig.savefig("figures/out/slide7_cost_vs_accuracy.png", dpi=200)

# ---------- SLIDE 8 ----------
rows = []
for f in sorted(glob.glob("results/relax/relax_*.csv")):
    rr = pd.read_csv(f)
    # Keep relaxations that converged (relax_test.py caps FIRE at 300 steps) and
    # end within 5 eV of the DFT minimum; skip defects with fewer than 3 left.
    # "chance" = fraction of those within 10 meV of the DFT ground state.
    c = rr[(rr.E_dft_rel <= 5.0) & (rr.steps < 300)]
    if len(c) < 3:
        continue
    pick = c.loc[c.E_mlip.idxmin()]
    rows.append((os.path.basename(f)[6:-4].split("_")[0], (c.E_dft_rel < 0.010).mean(), pick.E_dft_rel * 1000))
d8 = pd.DataFrame(rows, columns=["defect", "chance", "pick_meV"]).sort_values("chance", ascending=False).reset_index(drop=True)
print("\n=== SLIDE 8 ===")
print(d8.round(2).to_string(index=False))
fig, ax = plt.subplots(figsize=(8, 6))
xs = np.arange(len(d8))
ax.bar(xs, d8.chance, color=GREY, label="Chance a random pick lands within 10 meV")
ok = d8.pick_meV < 10
ax.scatter(xs[ok], d8.chance[ok] + 0.05, marker="*", s=300, color=TEAL, zorder=3, label="MLIP pick within 10 meV")
for i in xs:
    ax.text(i, d8.chance[i] + 0.11, f"+{d8.pick_meV[i]:.1f} meV", ha="center", fontsize=12)
ax.set_xticks(xs, [re.sub(r"(\d+)", r"$_{\1}$", n) for n in d8.defect])
ax.set_ylim(0, 1.2); ax.set_ylabel("Probability")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=12)
fig.tight_layout(); fig.savefig("figures/out/slide8_ground_state.png", dpi=200)

print("\nFigures saved in figures/out/")
