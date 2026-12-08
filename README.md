# Y-oxide MACE defect study

## Overview

This project asks how data-efficient MACE interatomic potentials are for
oxygen-vacancy defects in Y-oxides: how many DFT-relaxed defect sites a model
needs before its energies and forces become reliable. It compares MACE models
trained from scratch with the MACE-MP medium foundation model fine-tuned on the
same data. It also looks at where force error comes from, by resolving it per
atom against distance to the vacancy and testing loss variants that target it.

There are three main experiments: the learning curve (campaign), the
higher-power force loss (phase 2) and the distance-weighted loss (phase 3).
`experiment2/` is a separate side study (defect vs bulk error cancellation)
with no files in `results/`.

Runs on the CSD3 ampere partition (A100 GPUs) with MACE 0.3.16, in a conda env
called `mace`.

## Key findings

- **Fine-tuning wins with little data; scratch catches up on energy, not
  forces.** With 4 training sites, fine-tuned MACE-MP medium has about half the
  energy MAE of a scratch model (167 vs 321 meV/atom) and under half the force
  MAE (0.12 vs 0.33 eV/Å). Scratch matches or beats fine-tuning on energy from
  8 sites, and both reach about 5 meV/atom at 12 sites. Fine-tuning keeps a
  lower force MAE at every size (0.040 vs 0.051 eV/Å at 20 sites).
- **Force error is largest near the vacancy, and it is mainly a generalisation
  gap.** For the 12-site fine-tuned model (seed 1), median test force error
  within 3 Å of the vacancy is 2.8–4.4x its training-set error, against 1.18x
  in the bulk (8–12 Å).
- **Reweighting the loss does not close the near-defect gap.** The p=3 and p=4
  power losses make force MAE worse (0.054 and 0.067 vs 0.047 eV/Å), and
  distance weighting leaves it unchanged (0.047 eV/Å), with no improvement
  near the vacancy.
- **Implication:** the near-defect region needs more diverse training
  coverage rather than a different loss.

## What's here

- Pipeline scripts: `run_experiment.py`, `subsample.py`, `evaluate.py`, the
  loss variants (`power_loss.py`, `distance_loss.py`)
- Job scripts: `slurm/` (SLURM jobs, batch helpers, `transfer_to_csd3.sh`)
- Analysis scripts: `analysis/` (per-atom errors, distances, relaxation test, loss weights)
- Side study, defect vs bulk error cancellation: `experiment2/` (not one of
  the three main experiments; no results files)
- Configs: `base_config.yml` and per-run `overrides/`
- Results: `results/` (master results of the three main experiments, all runs'
  configs, per-defect results, per-atom errors, distances, relaxation test)
- Figures: `figures/out/`, built by the scripts in `figures/`
- Superseded scripts and Colab notebooks: in the baseline commit 94ce10d

## Environment

Python 3.11.16. `pip install -r requirements.txt` installs the key packages,
pinned; the full CSD3 environment is in `environment/pip-freeze.txt`.

## Data availability

The DFT dataset (PBEsol, Y-oxide oxygen-vacancy relaxation trajectories) is not
included; it belongs to the Kavanagh group. The results CSVs here are derived
from it and include some DFT reference values; sharing them is subject to the
Kavanagh group's approval.

Full details on running, reproducing and known gotchas: [docs/DETAILS.md](docs/DETAILS.md)
