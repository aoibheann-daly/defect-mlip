# Y-oxide MACE defect study

MACE interatomic potentials for oxygen-vacancy supercells, studying data
efficiency and where force error comes from. Runs on the CSD3 ampere partition
(A100 GPUs) with MACE 0.3.16, in a conda env called `mace`.

## Repository layout

| Path | Contents |
| --- | --- |
| top-level `*.py`, `*.sh` | pipeline, loss variants, analysis and job scripts (tables below) |
| `base_config.yml` | fixed defaults for every run |
| `overrides/` | per-run overrides: `campaign/`, `phase2/`, `phase3/`, plus the Stage 2a examples `scratch_full.yml` and `energy_full.yml` |
| `site_split_v1/experiments/` | learning-curve campaign results |
| `phase2_p_sweep/experiments/` | higher-power loss results |
| `phase3_distance_weighted/experiments/` | distance-weighted loss results |
| `per_atom/` | per-atom force errors, one CSV per model |
| `atom_distances*.csv.gz`, `relax_*.csv` | per-atom distance to vacancy; relaxation test |
| `vacancy_sites.json` | per-label vacancy sites, written by `archive/vacancy_sites.py` |
| `figures_out/` | slide figures (see Regenerating figures) |
| `environment/` | full `pip freeze` of the CSD3 env |
| `requirements.txt` | key packages, pinned |
| `archive/` | superseded scripts, Colab notebooks (`archive/notebooks/`) and figures of unknown origin |

Each `experiments/<run_id>/` holds `mace_config.yml`, `resolved_config.yml` and
`evaluation/*.csv`. Models, checkpoints and logs are not included.

## Environment

Python 3.11.16.

    pip install -r requirements.txt

pins the key packages at the versions used on CSD3. The full list is in
`environment/pip-freeze.txt`, which also works with `pip install -r`.

## Running

Runs go through the `slurm_*.sh` scripts. They export `MACE_RUN_ROOT` and
`MACE_RAW_DATA`, which `resolve_paths()` in `run_experiment.py` uses in place of
the Colab (`/content/...`) defaults in `base_config.yml`. (That change came from
`portable_paths.patch`, which is already applied and kept as a record.)
Running `run_experiment.py` directly, e.g. in an interactive session, needs both
exported, or it falls back to the Colab paths and fails:

    export MACE_RUN_ROOT="$PROJECT_ROOT/mace-project/site_split_v1"
    export MACE_RAW_DATA="$PROJECT_ROOT/mace-project/raw/Y_oxides_processed_data_all_frames_32_defects_2024_05_15_15_39.extxyz"

Before submitting:

- `#SBATCH -A` in each `slurm_*.sh` is the CSD3 project account: change it to
  your own.
- The scripts expect the project at `$PROJECT_ROOT/mace-project` and conda at
  `$PROJECT_ROOT/sw/miniconda3`. `PROJECT_ROOT` defaults to `$HOME/rds/hpc-work`;
  export it to use another location.
- `mkdir -p logs` first: SBATCH won't create it.
- `transfer_to_csd3.sh` copies code and data up with rsync. Set
  `REMOTE=<crsid>@login.hpc.cam.ac.uk`; it is a dry run unless `DRYRUN=0`.

Interactive commands below assume:

    cd "$PROJECT_ROOT/mace-project"
    source "$PROJECT_ROOT/sw/miniconda3/etc/profile.d/conda.sh"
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
| `archive/vacancy_sites.py` | per-label vacancy resolution (superseded by per-frame) |

## Job scripts

`slurm_mace.sh` (campaign array), `slurm_phase2.sh` (p-sweep),
`slurm_phase3.sh` (distance-weighted), `slurm_eval.sh` / `slurm_eval3.sh`
(per-atom evaluation), `slurm_relax.sh` (relaxation test). The 2-epoch smoke
test is now `archive/slurm_mace_smoke.sh`.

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
    # NOTE: the steps that stage the weighted training file and run
    # make_unit_weights.py into phase3_distance_weighted/ are not fully
    # recorded here; see make_weights.py and make_unit_weights.py.

    # per-atom distances and errors
    python atom_distances.py
    bash eval_all.sh

    # MLIP relaxation test
    bash relax_all.sh

## Regenerating figures

All three scripts read only files in this repo (`master_results.csv`,
`per_atom/*.csv`, `atom_distances*.csv.gz`, `relax_*.csv`) and write to
`figures_out/`. Run them in this order:

    python make_deck_figs.py     # slides 4, 5, 7, 8
    python fix_figs.py           # slides 5 and 7 again, overwriting make_deck_figs.py's versions
    python deck_extra_figs.py    # slides 3 and 6

## Results

| Path | Contents |
| --- | --- |
| `site_split_v1/experiments/master_results.csv` | 30 campaign runs |
| `phase2_p_sweep/experiments/master_results.csv` | p=2/3/4, 3 seeds |
| `phase3_distance_weighted/experiments/master_results.csv` | distance-weighted, 3 seeds |
| `per_atom/*.csv` | per-atom force errors per model |
| `atom_distances*.csv.gz` | per-atom distance to vacancy |
| `relax_*.csv` | relaxation test, one file per defect |
| `figures_out/*.png` | slide figures |
| `archive/fig_*.png` | earlier figures; no script here produces them |

## Data availability

The DFT dataset (PBEsol, Y-oxide oxygen-vacancy relaxation trajectories) is not
included; it belongs to the Kavanagh group. That covers `raw/` (the all-frames
extxyz and `Bulk_Supercells.extxyz`) and the processed splits under each run
root (`data/`, `data_stepwise_*/`, `mace_E0s.json`, `split_summary.json`). The
pipeline and the per-atom/relaxation scripts need these to run. The results
CSVs in this repo are derived from the dataset and include some DFT reference
values (`E_ref_eV`, `ref_force_mag`); sharing them is subject to the Kavanagh
group's approval.

Saved run configs and master_results.csv keep the original CSD3 absolute paths
as a record of what ran.

## Gotchas

- Join prediction CSVs on `(defect, atom_idx)`, never row index: `test.extxyz`
  was reordered relative to them at some point.
- The vacancy is assigned per frame, not per label: it can migrate during
  relaxation (in NaYSiO4 +50% frames it moves to an adjacent O site).
- Scratch runs evaluate `checkpoints/*_stagetwo.model` (SWA); fine-tunes
  evaluate `models/<run_id>.model` (single stage).
- The raw extxyz has geometries only, no energies or forces. Processed splits
  carry both but are subsampled to 10 frames per trajectory, and some
  trajectories' step0 is already relaxed.
- Concurrent array jobs sharing a training size and subset seed write the same
  subset file; `subsample.py` now writes atomically.

## Not pipeline

`archive/` (the Colab notebooks, `plot_curve.py`, `plot_final_figures.py`,
`vacancy_sites.py`, `eval_ckpt.sh`, `slurm_mace_smoke.sh` and the `fig_*.png`
figures) and the top-level `experiment2_part2.py`, `pairing_check.py` and
`regression_check.py` are earlier Colab-era work or one-offs, kept for
reference.
