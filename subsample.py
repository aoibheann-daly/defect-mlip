"""Training-frame subsampling strategies for the Y-oxide MACE study (Stage 2b).

Two strategies, both operating on the FULL relaxation trajectories of the
TRAINING sites only:

  * stepwise : the pipeline's original selection — up to `frames_per_trajectory`
               (10) evenly spaced frames per trajectory (pipeline section 4).
  * energy   : keep a frame only if its (total) energy differs by >= a threshold
               (default 1 meV) from EVERY frame already kept in that trajectory.

CRITICAL INVARIANT (enforced in run_experiment.prepare_split, not here):
the validation and test files are NEVER produced by this module. Only training
frames are re-selected; val/test stay the reference files byte-for-byte. This
module therefore only ever sees the training sites.

The defect-identity helpers and the REF_* attachment are reused verbatim from
the pipeline / evaluate.py so the science (keys, E0 handling) is unchanged.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import os
import random
import uuid

import numpy as np
from ase.io import iread, write

# Reuse the canonical identity helpers (never redefined here).
from evaluate import trajectory_key, physical_defect_key, step_number


def composition_key_from_site(site_key):
    """Host composition of a vacancy site (pipeline section 3)."""
    return site_key.split("_Va_", 1)[0]


def build_nested_subsets(train_sites, subset_seed, sizes=(4, 8, 12, 16, 20)):
    """Return (ordering, subsets) for strictly nested, composition-stratified subsets.

    Strategy: build ONE deterministic ordering of the training sites by
    round-robin across compositions (one site per composition per pass), so any
    prefix is spread across as many compositions as possible. The subsets are
    prefixes of that ordering -> 4 sites is literally the first 4, 8 the first
    8, etc., which makes nesting automatic and strict (4 ⊂ 8 ⊂ 12 ⊂ 16 ⊂ 20).

    `subset_seed` seeds the composition order and within-composition order. It
    is the split seed, SEPARATE from the model seed, so changing a model's init
    never changes which sites it trains on.
    """
    by_comp = defaultdict(list)
    for site in sorted(train_sites):          # sorted -> deterministic base order
        by_comp[composition_key_from_site(site)].append(site)

    rng = random.Random(subset_seed)
    comps = sorted(by_comp)
    rng.shuffle(comps)
    for c in comps:
        rng.shuffle(by_comp[c])

    # Round-robin: take one site from each composition per pass.
    pools = {c: list(by_comp[c]) for c in comps}
    ordering = []
    while len(ordering) < len(train_sites):
        for c in comps:
            if pools[c]:
                ordering.append(pools[c].pop(0))

    subsets = {size: sorted(ordering[:size]) for size in sizes}

    # Enforce strict nesting explicitly (prefixes guarantee it; assert anyway).
    prev = set()
    for size in sorted(sizes):
        cur = set(subsets[size])
        assert prev <= cur, f"nesting broken at size {size}"
        prev = cur
    return ordering, subsets


def attach_ref(atoms):
    """Move DFT energy/forces into REF_* keys, exactly as pipeline section 4."""
    ref_energy = float(atoms.get_potential_energy())
    ref_forces = np.asarray(atoms.get_forces(), dtype=float)
    atoms.calc = None
    atoms.info["REF_energy"] = ref_energy
    atoms.arrays["REF_forces"] = ref_forces
    return atoms


def select_stepwise(traj_frames, frames_per_trajectory):
    """Up to N evenly spaced frames (pipeline section 4 index scheme).

    traj_frames must already be ordered along the trajectory (by step).
    """
    n = len(traj_frames)
    indices = np.unique(
        np.linspace(0, n - 1, min(frames_per_trajectory, n), dtype=int)
    ).tolist()
    return [traj_frames[i] for i in indices]


def select_energy(traj_frames, threshold_eV):
    """Keep a frame iff its energy is >= threshold_eV from EVERY kept frame.

    Walks the trajectory in order, always keeps the first frame (step0), then
    keeps a later frame only when it is energetically distinct from all frames
    already kept. `threshold_eV` is a TOTAL-energy difference (not per-atom).
    """
    kept, kept_energies = [], []
    for atoms in traj_frames:
        energy = float(atoms.info["REF_energy"])
        if not kept_energies or min(abs(energy - e) for e in kept_energies) >= threshold_eV:
            kept.append(atoms)
            kept_energies.append(energy)
    return kept


def build_training_frames(raw_data_file, train_sites, strategy, frames_per_trajectory,
                          energy_threshold_eV):
    """Select training frames from the raw all-frames file for `train_sites` only.

    Reads the raw trajectories, keeps only frames whose physical vacancy site is
    in `train_sites`, groups them by trajectory, and applies the chosen strategy.
    """
    train_sites = set(train_sites)
    by_trajectory = defaultdict(list)
    for atoms in iread(str(raw_data_file), index=":", format="extxyz"):
        if physical_defect_key(atoms) not in train_sites:
            continue
        by_trajectory[trajectory_key(atoms)].append(attach_ref(atoms))

    selected = []
    for _, traj_frames in sorted(by_trajectory.items()):
        traj_frames.sort(key=step_number)  # order along the relaxation
        if strategy == "stepwise":
            selected.extend(select_stepwise(traj_frames, frames_per_trajectory))
        elif strategy == "energy":
            selected.extend(select_energy(traj_frames, energy_threshold_eV))
        else:
            raise ValueError(f"Unknown stratification strategy: {strategy!r}")
    return selected


def write_training_file(frames, out_path):
    """Atomically write the subset training file.

    Concurrent SLURM array jobs that share (n_train_sites, subset_seed) target
    the SAME path, so a plain streaming write let one job read the file while
    another was still writing it (ASE saw a block of null bytes -> XYZError).
    Instead we write to a unique temp file in the SAME directory (same
    filesystem, so the rename is atomic on POSIX) and os.replace() it into
    place: a reader sees either the old complete file or the new complete file,
    never a partial one.

    Frame CONTENTS are unchanged -- same frames, same ASE writer, so the output
    is byte-identical to before and the 28 completed runs stay valid. The temp
    suffix carries a uuid as well as the pid because array tasks run on
    different nodes, where pids alone can collide.
    """
    out_path = Path(out_path)
    tmp_path = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        write(str(tmp_path), frames, format="extxyz")
        os.replace(tmp_path, out_path)  # atomic on POSIX
    finally:
        # Only needed if write() raised before the replace; after a successful
        # replace the temp file no longer exists.
        if tmp_path.exists():
            tmp_path.unlink()
    return out_path
