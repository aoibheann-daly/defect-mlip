"""Generate the learning-curve campaign override files.

Grid: sizes {4,8,12,16,20} x init {scratch, foundation} x seed {1,2,3}
= 30 runs, all with stepwise stratification and the default `ef` loss.
The loss-variant overrides (overrides/phase2, overrides/phase3) are not
generated here.

Writes one override YAML per run into overrides/campaign/ and prints the run-ids.
Does NOT launch anything. Run each afterwards with:

    python run_experiment.py --override overrides/campaign/<run_id>.yml
"""

from __future__ import annotations

from pathlib import Path
import argparse

import yaml

from run_experiment import load_config, build_run_id

SIZES = [4, 8, 12, 16, 20]
INITS = ["scratch", "foundation"]
SEEDS = [1, 2, 3]
STRATIFICATION = "stepwise"
LOSS_NAME = "ef"

# Architecture label used in the run-id. For foundation the architecture is
# inherited from the pretrained model, so the label names the foundation model
# ("medium") rather than a from-scratch arch; for scratch it names our arch.
ARCH_LABEL = {"scratch": "L1x64", "foundation": "medium"}


def make_override(size, init, seed):
    return {
        "init": init,
        "seed": seed,
        "n_train_sites": size,
        "stratification": STRATIFICATION,
        "architecture": {"name": ARCH_LABEL[init]},
        "loss": {"name": LOSS_NAME},
    }


def generate(base_path, out_dir, write_files=True):
    out_dir = Path(out_dir)
    if write_files:
        out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for size in SIZES:
        for init in INITS:
            for seed in SEEDS:
                override = make_override(size, init, seed)
                # Compute the run-id exactly as run_experiment would, by merging.
                cfg = load_config(base_path, None)
                from run_experiment import deep_merge
                cfg = deep_merge(cfg, override)
                run_id = build_run_id(cfg)
                if write_files:
                    with open(out_dir / f"{run_id}.yml", "w") as handle:
                        yaml.safe_dump(override, handle, sort_keys=False)
                rows.append((size, init, seed, run_id))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="base_config.yml")
    p.add_argument("--out-dir", default="overrides/campaign")
    p.add_argument("--dry", action="store_true", help="Print run-ids without writing files.")
    args = p.parse_args()

    rows = generate(args.base, args.out_dir, write_files=not args.dry)

    print(f"{len(rows)} runs "
          f"({len(SIZES)} sizes x {len(INITS)} inits x {len(SEEDS)} seeds), "
          f"stratification={STRATIFICATION}\n")
    for init in INITS:
        print(f"--- {init} ---")
        for size in SIZES:
            ids = [r[3] for r in rows if r[1] == init and r[0] == size]
            print(f"  size {size:>2}: " + "  ".join(ids))
    if not args.dry:
        print(f"\nWrote {len(rows)} override files to {args.out_dir}/")


if __name__ == "__main__":
    main()
