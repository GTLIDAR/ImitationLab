"""Stochastic value gradients on recorded simulator windows."""

from __future__ import annotations

from typing import Any

from torch import Tensor

from imitationlab.algorithms.supermimic.learner import SuperMimic
from imitationlab.algorithms.svg.rebar import CorrectionAverage
from imitationlab.algorithms.svg.rollout import RealWindowUpdates


class SVG(RealWindowUpdates, SuperMimic):
    """Use inferred action noise and model residuals to replay actor updates."""

    def _build_rebar(self, mbrl: Any) -> Any:
        if mbrl.actor_estimator == "rebar":
            return CorrectionAverage(mbrl.rebar_ema_rate, mbrl.rebar_norm_cap)
        return None

    def _actor_rollout(self) -> dict[str, Tensor]:
        mbrl = self.config.mbrl
        if mbrl.actor_source != "real":
            return super()._actor_rollout()
        return self._real_rollout(mbrl.imagine_batch, grad=True)

    def _critic_real_rollout(self) -> dict[str, Tensor]:
        return self._real_rollout(self.config.mbrl.imagine_batch, grad=False)
