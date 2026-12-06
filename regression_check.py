"""Regression check for the Stage 1 evaluation refactor.

Runs `evaluate.py` on the existing scratch and fine-tune models and confirms
the four headline test-set numbers still reproduce. This is the guard rail
that lets us keep refactoring without silently drifting the science.

IMPORTANT reproduction detail discovered while reading cam1.ipynb:

  The headline scratch numbers (energy MAE 3.636) come from the SWA /
  stage-two checkpoint (`SCRATCH_STAGE2_MODEL`, notebook label
  "scratch stage two"), NOT the plain stage-one `SCRATCH_MODEL`, which gives
  ~15.7 meV/atom. This check therefore points at the stage-two model.

This must run where the trained models and test.extxyz actually live
(the Colab / Drive runtime). Paths below mirror the constants in
`Y_oxide_MACE_full_pipeline.py`; override with --run-root if your layout
differs.
"""

from pathlib import Path
import argparse
import sys

from evaluate import evaluate


# Known-good headline numbers on the held-out test set (from the user, and
# confirmed against cam1.ipynb cells 11 and 9). Values are compared at the
# precision they were reported to.
EXPECTED = {
    "scratch stage two": {
        "energy_MAE_meV_per_atom": 3.636,
        "energy_RMSE_meV_per_atom": 7.564,
        "force_MAE_eV_per_A": 0.0524,
        "force_RMSE_eV_per_A": 0.2260,
    },
    "foundation fine-tune": {
        "energy_MAE_meV_per_atom": 6.271,
        "energy_RMSE_meV_per_atom": 8.225,
        "force_MAE_eV_per_A": 0.0402,
        "force_RMSE_eV_per_A": 0.1386,
    },
}

# Per-metric absolute tolerances, matching the reported precision:
# energies given to 3 decimals (meV/atom) -> 5e-4; forces to 4 decimals -> 5e-5.
TOLERANCE = {
    "energy_MAE_meV_per_atom": 5e-4,
    "energy_RMSE_meV_per_atom": 5e-4,
    "force_MAE_eV_per_A": 5e-5,
    "force_RMSE_eV_per_A": 5e-5,
}


def default_paths(run_root: Path):
    """Reconstruct model/test paths using the pipeline's naming (sections 5/8/11)."""
    data_dir = run_root / "data"
    scratch_dir = run_root / "scratch_seed_123"
    finetune_dir = run_root / "finetune_medium_seed_123"
    scratch_name = "Y_site_scratch_seed123"
    finetune_name = "Y_site_finetune_medium_seed123"
    model_seed = 123
    return {
        "test_file": data_dir / "test.extxyz",
        "scratch stage two": scratch_dir
        / "checkpoints"
        / f"{scratch_name}_run-{model_seed}_stagetwo.model",
        "foundation fine-tune": finetune_dir / "models" / f"{finetune_name}.model",
    }


def check_one(label, model_path, test_file, output_dir, device):
    print(f"\n=== {label} ===")
    print("model:", model_path)
    out = evaluate(
        model_path=model_path,
        test_file=test_file,
        output_dir=output_dir,
        label=label,
        device=device,
    )
    metrics = out["metrics"]

    ok = True
    for key, expected in EXPECTED[label].items():
        got = metrics[key]
        tol = TOLERANCE[key]
        passed = abs(got - expected) <= tol
        ok = ok and passed
        flag = "PASS" if passed else "FAIL"
        print(f"  [{flag}] {key}: got {got:.6f}  expected {expected}  (tol {tol})")
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run-root",
        default="/content/drive/MyDrive/Y_oxide_MACE/site_split_v1",
        help="RUN_ROOT from the pipeline (holds data/, scratch_seed_123/, ...).",
    )
    p.add_argument(
        "--output-root",
        default=None,
        help="Where to write regression eval output (default: <run-root>/regression_check).",
    )
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    run_root = Path(args.run_root)
    output_root = Path(args.output_root) if args.output_root else run_root / "regression_check"
    paths = default_paths(run_root)

    missing = [
        str(pth)
        for pth in (paths["test_file"], paths["scratch stage two"], paths["foundation fine-tune"])
        if not Path(pth).exists()
    ]
    if missing:
        print("Cannot run regression check; these files are missing:")
        for m in missing:
            print("  ", m)
        print("\nRun this in the environment where the trained models live, "
              "or pass --run-root.")
        sys.exit(2)

    all_ok = True
    for label in ("scratch stage two", "foundation fine-tune"):
        all_ok &= check_one(
            label,
            paths[label],
            paths["test_file"],
            output_root / label.replace(" ", "_"),
            args.device,
        )

    print("\n" + ("ALL HEADLINE NUMBERS REPRODUCE ✅" if all_ok
                  else "REGRESSION DETECTED — numbers drifted ❌"))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
