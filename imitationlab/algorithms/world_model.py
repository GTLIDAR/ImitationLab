"""Unified world-model BPTT learner composing SuperMimic, SVG, and DiffSR."""

from __future__ import annotations

from imitationlab.algorithms.diffsr.learner import DiffSR
from imitationlab.algorithms.svg.learner import SVG


class WMBPTT(DiffSR, SVG):
    """Historical unified world-model BPTT learner.

    Composes :class:`DiffSR` (which inherits :class:`SuperMimic`) and
    :class:`SVG` so legacy ``--algo WMBPTT`` configurations can select any
    combination of ``actor_source``, ``critic_source``, ``actor_estimator``,
    and ``dynamics_model`` while keeping ``imitationlab.algorithms.common``
    free of concrete learner dependencies.
    """
