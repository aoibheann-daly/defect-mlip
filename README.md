# Y-oxide MACE defect study

## Overview

How much DFT data does a MACE model need before it can be trusted on
oxygen-vacancy defects in Y-oxides? This project tries to answer that by
training models on a growing number of relaxed defect sites and watching how
their energy and force errors change. Each size is trained two ways: from
scratch, and by fine-tuning the MACE-MP medium foundation model on the same
data.

I also wanted to know where the remaining force error comes from. To find out,
I broke it down atom by atom against distance from the vacancy, then tried two
loss functions designed to target it.

That gives three main experiments:

1. **Learning curve** (files labeled "campaign"): scratch vs fine-tuned, 4 to 20
   training sites.
2. **Higher-power force loss** (files labeled phase 2): p=3 and p=4 force terms instead of
   the usual squared error.
3. **Distance-weighted loss** (files labeled phase 3): forces near the vacancy count more.

`experiment2/` is something else: a small side study on whether errors cancel
between a defect cell and its bulk cell. It has no files in `results/`.

Everything ran on the CSD3 ampere partition (A100 GPUs) with MACE 0.3.16, in a
conda env called `mace`.

## Key findings

- **Fine-tuning helps most when data is scarce.** With only 4 training sites,
  the fine-tuned model has about half the energy error of a scratch model (167
  vs 321 meV/atom) and well under half the force error (0.12 vs 0.33 eV/Å).
  Scratch catches up on energy quickly: it has the lower energy error at 8, 16
  and 20 sites, and at 12 sites both are about 5 meV/atom. On forces, though,
  fine-tuning stays ahead at every size (0.040 vs 0.051 eV/Å at 20 sites).
- **Most of the force error sits right next to the vacancy, and it looks like
  a generalisation problem.** For the 12-site fine-tuned model (seed 1),
  within 3 Å of the vacancy the median test force error is 2.8–4.4x the
  training error. Far from the defect (8–12 Å) the two are much closer
  (1.18x).
- **Changing the loss doesn't fix it.** The p=3 and p=4 losses actually make
  force error worse (0.054 and 0.067 vs 0.047 eV/Å). Distance weighting leaves
  it where it was (0.047 eV/Å) and doesn't help near the vacancy either.
- **What this suggests:** the region around the defect needs more varied
  training data, not a cleverer loss.

## What's in the repo

- **Pipeline:** `run_experiment.py`, `subsample.py`, `evaluate.py`, plus the
  two loss variants, `power_loss.py` and `distance_loss.py`
- **`slurm/`:** SLURM job scripts, batch helpers and `transfer_to_csd3.sh`
- **`analysis/`:** per-atom errors, distances to the vacancy, the relaxation
  test and the loss weights
- **`experiment2/`:** the defect vs bulk side study
- **Configs:** `base_config.yml`, with one small file per run in `overrides/`
- **`results/`:** master results for the three main experiments, the full
  config of every run, per-defect results, per-atom errors, distances and the
  relaxation test
- **Figures:** the scripts are in `figures/` and the images in `figures/out/`

Older scripts and the original Colab notebooks aren't here any more, but you
can find them in the baseline commit 94ce10d.

## Environment

Python 3.11.16. `pip install -r requirements.txt` installs the main packages at
the exact versions used. The full CSD3 environment is in
`environment/pip-freeze.txt`.

## Data availability

The derived values in results/ are shared with the Kavanagh group's approval.
The raw DFT dataset is not included.

For how to run and reproduce everything, plus a list of known gotchas, see [docs/DETAILS.md](docs/DETAILS.md).

## License

MIT (see LICENSE)

## Acknowledgements

Work carried out under the supervision of Dr Seán Kavanagh, Yusuf Hamied
Department of Chemistry, University of Cambridge.
