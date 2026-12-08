"""Distance-weighted forces loss for the Y-oxide MACE study.

Each atom's squared force error is multiplied by a per-atom weight
w = exp(-d/lambda), d = distance to the vacancy, normalised to mean 1 per
frame. Weights are precomputed into the training file's per-atom REF_charges
array (see analysis/make_weights.py) because MACE 0.3.16's forces_weight is
per-configuration only, whereas `charges` is per-atom and unused here.

Mirrors mean_squared_error_forces exactly, adding only the per-atom factor,
so the baseline and weighted paths are structurally identical.

The forces term is always squared. Installed by monkeypatch, as in
power_loss.py; run_experiment.train_mace installs this second, so it replaces
any power_loss patch. Verified against MACE 0.3.16.
"""

from __future__ import annotations


def _make_distance_loss_cls():
    import torch
    from mace.modules.loss import (
        WeightedEnergyForcesLoss,
        weighted_mean_squared_error_energy,
        reduce_loss,
    )

    class WeightedEnergyForcesDistanceLoss(WeightedEnergyForcesLoss):
        def forward(self, ref, pred, ddp=None):
            loss_energy = weighted_mean_squared_error_energy(ref, pred, ddp)
            n = ref.ptr[1:] - ref.ptr[:-1]
            configs_weight = torch.repeat_interleave(ref.weight, n).unsqueeze(-1)
            configs_forces_weight = torch.repeat_interleave(ref.forces_weight, n).unsqueeze(-1)
            atom_w = ref.charges.unsqueeze(-1)       # per-atom distance weight
            raw_loss = (
                configs_weight
                * configs_forces_weight
                * atom_w
                * torch.square(ref["forces"] - pred["forces"])
            )
            loss_forces = reduce_loss(raw_loss, ddp)
            return self.energy_weight * loss_energy + self.forces_weight * loss_forces

    return WeightedEnergyForcesDistanceLoss


def install(enabled):
    """Swap in the distance-weighted loss. enabled=False is a no-op."""
    if not enabled:
        return
    import mace.modules
    import mace.modules.loss as _loss

    cls = _make_distance_loss_cls()
    _loss.WeightedEnergyForcesLoss = cls
    mace.modules.WeightedEnergyForcesLoss = cls
