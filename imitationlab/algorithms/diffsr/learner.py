"""Policy learning through a DiffSR dynamics model."""

from __future__ import annotations

from torch import Tensor, nn

from imitationlab.algorithms.diffsr.dynamics import DiffSRDynamics
from imitationlab.algorithms.diffsr.training import build_dynamics, dynamics_loss
from imitationlab.algorithms.supermimic.learner import SuperMimic


class DiffSR(SuperMimic):
    """Fit diffusion spectral features and use their mean readout for BPTT."""

    def _construct_dynamics(self) -> nn.Module:
        if self.config.mbrl.dynamics_model != "diffsr":
            return super()._construct_dynamics()
        return build_dynamics(self.task, self.config.mbrl)

    def _extra_dynamics_loss(
        self,
        loss: Tensor,
        win: dict[str, Tensor],
        k: int,
        metrics: dict[str, list],
    ) -> Tensor:
        mbrl = self.config.mbrl
        if mbrl.dynamics_model != "diffsr":
            return super()._extra_dynamics_loss(loss, win, k, metrics)
        assert isinstance(self.dynamics, DiffSRDynamics)
        return dynamics_loss(loss, win, k, self.dynamics, self.task, mbrl, metrics)
