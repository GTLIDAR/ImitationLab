"""SuperMimic policy updates through imagined model rollouts."""

from __future__ import annotations

from torch import Tensor

from imitationlab.algorithms.common.world_model.learner import WorldModelLearner
from imitationlab.algorithms.supermimic.rollout import ImaginedRollouts


class SuperMimic(ImaginedRollouts, WorldModelLearner):
    """Optimize the actor through imagined trajectories with a value bootstrap."""

    def _actor_rollout(self) -> dict[str, Tensor]:
        wm = self.config.wm
        if wm.actor_source != "imagined":
            return super()._actor_rollout()
        return self._imagine(
            wm.imagine_batch, grad=True, start_perturb=wm.imag_start_perturb
        )

    def _critic_imagined_rollout(self) -> dict[str, Tensor]:
        return self._imagine(self.config.wm.imagine_batch, grad=False)
