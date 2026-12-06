# Y-oxide MACE defect study

MACE interatomic potentials for oxygen-vacancy supercells, studying data
efficiency and where force error comes from. Runs on CSD3 (ampere partition,
A100), MACE 0.3.16, conda env `mace` at `~/rds/hpc-work/sw/miniconda3`.

Every command below assumes:

    cd ~/rds/hpc-work/mace-project
    source ~/rds/hpc-work/sw/miniconda3/etc/profile.d/conda.sh
    conda activate mace

## Pipeline (the real thing)

| File | Role |
| --- | --- |
| `run_experiment.py` | entry point: resolves config, builds subset, calls MACE, evaluates |
| `base_config.yml` | all fixed defaults; a run is base + one override file |
| `config_generator.py` | writes the 30 campaign override files |
| `subsample.py` | builds the N-site training subsets (atomic write) |
| `evaluate.py` | per-frame predictions, relative energies, ground-state metrics |
| `overrides/` | `campaign/` (30 runs), `phase2/` (p-sweep), `phase3/` (distance-weighted) |

Paths come from `MACE_RUN_ROOT` and `MACE_RAW_DATA` (see `portable_paths.patch`),
so the same code runs on Colab and CSD3.

## Loss variants

| File | Role |
| --- | --- |
| `power_loss.py` | p=3 / p=4 forces term, monkeypatched, p=2 is a no-op |
| `distance_loss.py` | per-atom exp(-d/3) weighting, reads weights from `ref.charges` |
| `make_weights.py` | writes those weights into a copy of the training file |
| `make_unit_weights.py` | unit weights for val/test so all arms validate alike |

## Analysis

| File | Role |
| --- | --- |
| `atom_distances.py` | per-atom distance to vacancy (test set) |
| `atom_distances_any.py` | same, takes input/output paths as arguments |
| `eval_per_atom.py` | per-atom force errors for one model |
| `eval_per_atom_any.py` | same, takes the frames file as a third argument |
| `relax_test.py` | MLIP relaxation vs DFT: geometry RMSD and energy ranking |
| `convert_ckpt.py` | rebuilds a training-state `.pt` into a loadable model (GPU only) |
| `vacancy_sites.py` | per-label vacancy resolution (superseded by per-frame) |

## Job scripts

`slurm_mace.sh` (campaign array), `slurm_phase2.sh` (p-sweep),
`slurm_phase3.sh` (distance-weighted), `slurm_eval.sh` / `slurm_eval3.sh`
(per-atom evaluation), `slurm_relax.sh` (relaxation test),
`slurm_mace_smoke.sh` (2-epoch smoke test).

Batch helpers: `eval_all.sh`, `eval_curve.sh`, `eval_dw.sh`, `relax_all.sh`.

## Reproduce each experiment

    # 30-run learning-curve campaign
    sbatch --array=0-29 slurm_mace.sh overrides/campaign

    # higher-power loss sweep (9 runs)
    sbatch --array=0-8 slurm_phase2.sh overrides/phase2

    # distance-weighted loss (3 runs)
    python make_weights.py site_split_v1/data_stepwise_12sites_seed42/train.extxyz \
                           site_split_v1/data_stepwise_12sites_seed42/train_dw.extxyz
    sbatch --array=0-2 slurm_phase3.sh overrides/phase3

    # per-atom distances and errors
    python atom_distances.py
    bash eval_all.sh

    # MLIP relaxation test
    bash relax_all.sh

## Results

| Path | Contents |
| --- | --- |
| `site_split_v1/experiments/master_results.csv` | 30 campaign runs |
| `phase2_p_sweep/experiments/master_results.csv` | p=2/3/4, 3 seeds |
| `phase3_distance_weighted/experiments/master_results.csv` | distance-weighted, 3 seeds |
| `per_atom/*.csv` | per-atom force errors per model |
| `atom_distances*.csv.gz` | per-atom distance to vacancy |
| `relax_*.csv` | relaxation test, one file per defect |
| `fig_*.png` | figures |

## Gotchas

- Join prediction CSVs on `(defect, atom_idx)`, never row index: `test.extxyz`
  was reordered relative to them at some point.
- The vacancy is assigned per frame, not per label: it can migrate during
  relaxation (NaYSiO4 +50% moves it 2.7 A to an adjacent O site).
- Scratch runs evaluate `checkpoints/*_stagetwo.model` (SWA); fine-tunes
  evaluate `models/<run_id>.model` (single stage).
- The raw extxyz has geometries only, no energies or forces. Processed splits
  carry both but are subsampled to 10 frames per trajectory, and some
  trajectories' step0 is already relaxed.
- Concurrent array jobs sharing a training size and subset seed write the same
  subset file; `subsample.py` now writes atomically.

## Not pipeline

`first email/`, `*.ipynb`, `experiment2_part2.py`, `pairing_check.py`,
`regression_check.py`, `plot_curve.py`, `plot_final_figures.py`,
`run_experiment.py.orig`, `site_split_v1_smoke/` are earlier Colab-era work
or one-offs, kept for reference.
