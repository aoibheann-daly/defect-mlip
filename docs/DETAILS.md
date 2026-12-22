# Y-oxide MACE defect study: details

Back to the [README](../README.md).

## Repository layout

| Path | Contents |
| --- | --- |
| top-level `*.py` | pipeline and loss variants (tables below) |
| `slurm/` | SLURM job scripts, batch helpers and `transfer_to_csd3.sh` |
| `analysis/` | per-atom analysis, relaxation test and loss-weight scripts |
| `experiment2/` | Experiment 2: defect/bulk pairing check and defect-vs-bulk error cancellation |
| `figures/` | figure scripts; output in `figures/out/` |
| `base_config.yml` | fixed defaults for every run |
| `overrides/` | per-run overrides: `campaign/`, `phase2/`, `phase3/`, plus the early single-run examples `scratch_full.yml` and `energy_full.yml` |
| `results/campaign_master_results.csv` | learning-curve campaign, 30 runs |
| `results/phase2_master_results.csv` | higher-power loss, p=2/3/4, 3 seeds |
| `results/phase3_master_results.csv` | distance-weighted loss, 3 seeds |
| `results/per_atom/` | per-atom force errors, one CSV per model |
| `results/atom_distances*.csv.gz` | per-atom distance to vacancy |
| `results/relax/relax_*.csv` | relaxation test, one file per defect |
| `results/resolved_configs.yml` | the fully merged config of all 42 runs, one YAML document per run |
| `results/relative_energy_by_defect_all.csv` | per-defect relative-energy results of all 42 runs, with `experiment` and `run_id` columns (see note below) |
| `figures/out/` | slide figures (see Regenerating figures) |
| `environment/` | full `pip freeze` of the CSD3 env |
| `requirements.txt` | key packages, pinned |

There are 42 runs but only 39 unique `run_id`s: the three phase 2 p=2
(`_ef`) runs reuse the campaign names `medium_foundation_12_42_{1,2,3}_ef`. They
are separate training runs under `phase2_p_sweep/`, so identify a run by
(`experiment`, `run_id`), not `run_id` alone.

`run_experiment.py` writes a folder per run under `experiments/<run_id>/`
(`mace_config.yml`, `resolved_config.yml`, `evaluation/*.csv`). Those folders are
not in this repo: each run's `resolved_config.yml` and
`relative_energy_by_defect.csv` are combined in `results/`, and its headline
metrics are in the master results. Models, checkpoints and logs are not
included.

`run_experiment.py` still writes `<run_root>/experiments/master_results.csv` on
the cluster (`site_split_v1`, `phase2_p_sweep`, `phase3_distance_weighted`).
The `results/*_master_results.csv` files are snapshots of those, copied by hand.

Colab-era notebooks, regression_check.py and other superseded files are
preserved in the baseline commit 94ce10d.

## Running

Runs go through the `slurm/slurm_*.sh` scripts. They export `MACE_RUN_ROOT` and
`MACE_RAW_DATA`, which `resolve_paths()` in `run_experiment.py` uses in place of
the Colab (`/content/...`) defaults in `base_config.yml`.
Running `run_experiment.py` directly, e.g. in an interactive session, needs both
exported, or it falls back to the Colab paths and fails:

    export MACE_RUN_ROOT="$PROJECT_ROOT/mace-project/site_split_v1"
    export MACE_RAW_DATA="$PROJECT_ROOT/mace-project/raw/Y_oxides_processed_data_all_frames_32_defects_2024_05_15_15_39.extxyz"

Before submitting:

- `#SBATCH -A` in each `slurm/slurm_*.sh` is the CSD3 project account: change it to
  your own.
- The scripts expect the project at `$PROJECT_ROOT/mace-project` and conda at
  `$PROJECT_ROOT/sw/miniconda3`. `PROJECT_ROOT` defaults to `$HOME/rds/hpc-work`;
  export it to use another location.
- `mkdir -p logs` first: SBATCH won't create it.
- `slurm/transfer_to_csd3.sh` copies code and data up with rsync. Set
  `REMOTE=<crsid>@login.hpc.cam.ac.uk`; it is a dry run unless `DRYRUN=0`.

On CSD3 the repo is checked out as `$PROJECT_ROOT/mace-project`, so the repo
root and the project directory are the same place. Run every script from there
(e.g. `sbatch slurm/slurm_mace.sh ...`, `python figures/make_deck_figs.py`).
Interactive commands below assume:

    cd "$PROJECT_ROOT/mace-project"
    source "$PROJECT_ROOT/sw/miniconda3/etc/profile.d/conda.sh"
    conda activate mace

## Reproduce each experiment

    # 30-run learning-curve campaign
    sbatch --array=0-29 slurm/slurm_mace.sh overrides/campaign

    # higher-power loss sweep (9 runs)
    sbatch --array=0-8 slurm/slurm_phase2.sh overrides/phase2

    # distance-weighted loss (3 runs)
    sbatch --array=0-2 slurm/slurm_phase3.sh overrides/phase3
    # NOTE: the steps that stage the weighted training file and run
    # make_unit_weights.py into phase3_distance_weighted/ are not fully
    # recorded here; see analysis/make_weights.py and analysis/make_unit_weights.py.

    # per-atom distances and errors
    python analysis/atom_distances_any.py site_split_v1/data/test.extxyz results/atom_distances.csv.gz
    bash slurm/eval_all.sh

    # MLIP relaxation test
    bash slurm/relax_all.sh
    # NOTE: relax_all.sh covers 5 defects; results/relax/relax_Cs3YO3.csv is not produced
    # by it, and how it was run is not recorded here.

## Pipeline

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
| `analysis/make_weights.py` | writes those weights into a copy of the training file |
| `analysis/make_unit_weights.py` | unit weights for val/test so all arms validate alike |

## Analysis

| File | Role |
| --- | --- |
| `analysis/atom_distances_any.py` | per-atom distance to vacancy; takes the frames file and output path as arguments |
| `analysis/eval_per_atom_any.py` | per-atom force errors for one model; takes model, output path and frames file |
| `analysis/relax_test.py` | MLIP relaxation vs DFT: geometry RMSD and energy ranking |

## Job scripts

All in `slurm/`: `slurm_mace.sh` (campaign array), `slurm_phase2.sh` (p-sweep),
`slurm_phase3.sh` (distance-weighted), `slurm_eval.sh` (per-atom evaluation;
an optional third argument sets the frames file, default
`site_split_v1/data/test.extxyz`), `slurm_relax.sh` (relaxation test).

Batch helpers, also in `slurm/`: `eval_all.sh`, `eval_curve.sh`, `eval_dw.sh`, `relax_all.sh`.

## Regenerating figures

All three scripts read only files in `results/` (`campaign_master_results.csv`,
`per_atom/*.csv`, `atom_distances*.csv.gz`, `relax/relax_*.csv`) and write to
`figures/out/`. Run them from the repo root in this order:

    python figures/make_deck_figs.py     # slides 4, 5, 7, 8
    python figures/fix_figs.py           # slides 5 and 7 again, overwriting make_deck_figs.py's versions
    python figures/deck_extra_figs.py    # slides 3 and 6

## Results produced outside the committed scripts

These files in `results/` were made with one-off commands that are not recorded
here:

- `per_atom/baseline_seed1.csv` (`slurm/eval_all.sh` covers seeds 2 and 3 only)
- `per_atom/train12_baseline_seed1.csv` and `atom_distances_train12.csv.gz`
  (likely `slurm/slurm_eval.sh` and `analysis/atom_distances_any.py` run on the
  12-site training file, via `slurm_eval.sh`'s optional frames argument)
- `relax/relax_Cs3YO3.csv` (`slurm/relax_all.sh` covers the other five defects)

## Data availability

The DFT dataset (PBEsol, Y-oxide oxygen-vacancy relaxation trajectories) is not
included; it belongs to the Kavanagh group. That covers `raw/` (the all-frames
extxyz and `Bulk_Supercells.extxyz`) and the processed splits under each run
root (`data/`, `data_stepwise_*/`, `mace_E0s.json`, `split_summary.json`). The
pipeline and the per-atom/relaxation scripts need these to run. The results
CSVs in this repo are derived from the dataset and include some DFT reference
values (`ref_force_mag` in `results/per_atom/` and `results/atom_distances*.csv.gz`,
`E_dft` in `results/relax/`); the derived values in `results/` are shared with the
Kavanagh group's approval. The raw DFT dataset is not included.

`results/resolved_configs.yml` and the master results keep the original CSD3
absolute paths as a record of what ran.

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

`experiment2/experiment2_part2.py` and `experiment2/pairing_check.py` are
earlier Colab-era one-offs. Run them from the repo root (e.g.
`python experiment2/experiment2_part2.py ...`); `experiment2_part2.py` puts the
repo root on `sys.path` so it can import `evaluate.py`. They are
kept for reference. Older superseded files are in the baseline commit 94ce10d.
