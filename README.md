# Y-oxide MACE defect study

## Overview

This project asks how data-efficient MACE interatomic potentials are for
oxygen-vacancy defects in Y-oxides: how many DFT-relaxed defect sites a model
needs before its energies and forces become reliable. It compares MACE models
trained from scratch with the MACE-MP medium foundation model fine-tuned on the
same data. It also looks at where force error comes from, by resolving it per
atom against distance to the vacancy and testing loss variants that target it.

Runs on the CSD3 ampere partition (A100 GPUs) with MACE 0.3.16, in a conda env
called `mace`.

## What's here

- Pipeline scripts: `run_experiment.py`, `subsample.py`, `evaluate.py`, the
  loss variants (`power_loss.py`, `distance_loss.py`)
- Job scripts: `slurm/` (SLURM jobs, batch helpers, `transfer_to_csd3.sh`)
- Analysis scripts: `analysis/` (per-atom errors, distances, relaxation test, loss weights)
- Experiment 2 (defect vs bulk error cancellation): `experiment2/`
- Configs: `base_config.yml` and per-run `overrides/`
- Results: `results/` (master results of the three experiments, all runs'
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
