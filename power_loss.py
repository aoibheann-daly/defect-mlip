"""Higher-power forces-loss variant for the Y-oxide MACE study.

The stock MACE forces loss uses the squared error (p=2). This module adds p=3
and p=4 options for the FORCES term only; the energy term stays squared.

p=2 delegates to the stock WeightedEnergyForcesLoss, so it is byte-identical to
the 30 completed runs. p in {3,4} reuses the exact stock machinery and changes
ONLY `torch.square(Δ)` -> `torch.abs(Δ)**p`, with the same
configs_weight * configs_forces_weight weighting and the same reduce_loss
reduction, so the two paths are structurally identical.

It is installed by monkeypatching the class reference that MACE's get_loss_fn
instantiates (mace.modules.WeightedEnergyForcesLoss), so no MACE fork or edit is
needed. All mace imports are lazy so importing this module never requires mace
(keeps run_experiment.py --dry-run light).

Verified against MACE 0.3.16.
"""

from __future__ import annotations


def _make_power_loss_cls(p):
    import torch
    from mace.modules.loss import (
        WeightedEnergyForcesLoss,
        weighted_mean_squared_error_energy,
        reduce_loss,
    )

    class WeightedEnergyForcesPLoss(WeightedEnergyForcesLoss):
        """WeightedEnergyForcesLoss with a |Δ|**p forces term (p from closure)."""

        def forward(self, ref, pred, ddp=None):
            if p == 2:  # exact stock path -> byte-identical to the completed runs
                return super().forward(ref, pred, ddp)
            loss_energy = weighted_mean_squared_error_energy(ref, pred, ddp)
            # Mirror mean_squared_error_forces exactly, square -> abs**p.
            configs_weight = torch.repeat_interleave(
                ref.weight, ref.ptr[1:] - ref.ptr[:-1]
            ).unsqueeze(-1)
            configs_forces_weight = torch.repeat_interleave(
                ref.forces_weight, ref.ptr[1:] - ref.ptr[:-1]
            ).unsqueeze(-1)
            raw_loss = (
                configs_weight
                * configs_forces_weight
                * torch.abs(ref["forces"] - pred["forces"]) ** p
            )
            loss_forces = reduce_loss(raw_loss, ddp)
            return self.energy_weight * loss_energy + self.forces_weight * loss_forces

    return WeightedEnergyForcesPLoss


def install(p):
    """Point MACE's WeightedEnergyForcesLoss at the p-power subclass.

    p == 2 is a no-op: the stock class is left untouched, so p=2 runs stay
    byte-identical. p in {3,4} swaps ONLY the forces power.
    """
    p = int(p)
    assert p in (2, 3, 4), f"forces_p must be 2, 3 or 4, got {p}"
    if p == 2:
        return
    import mace.modules
    import mace.modules.loss as _loss

    cls = _make_power_loss_cls(p)
    _loss.WeightedEnergyForcesLoss = cls  # symbol get_loss_fn resolves
    mace.modules.WeightedEnergyForcesLoss = cls  # the `modules.WeightedEnergyForcesLoss` alias
