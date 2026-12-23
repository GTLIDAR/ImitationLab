"""SuperMimic policy updates through imagined model rollouts."""

from __future__ import annotations

from torch import Tensor

from imitationlab.algorithms.common.model_based.learner import ModelBasedLearner
from imitationlab.algorithms.supermimic.rollout import ImaginedRollouts


class SuperMimic(ImaginedRollouts, ModelBasedLearner):
    """Optimize the actor through imagined trajectories with a value bootstrap."""

    def _actor_rollout(self) -> dict[str, Tensor]:
        mbrl = self.config.mbrl
        if mbrl.actor_source != "imagined":
            return super()._actor_rollout()
        return self._imagine(
            mbrl.imagine_batch, grad=True, start_perturb=mbrl.imag_start_perturb
        )

    def _critic_imagined_rollout(self) -> dict[str, Tensor]:
        return self._imagine(self.config.mbrl.imagine_batch, grad=False)
