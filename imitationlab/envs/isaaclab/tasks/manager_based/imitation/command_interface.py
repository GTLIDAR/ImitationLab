# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The declared reference interface of the imitation task.

The reference channel names the bodies and joints that rewards, terminations,
metrics and expert sampling are measured against, and the reference selection
that evaluation tools may set. ``imitation-g1-v1`` has one explicit command,
built by the environment itself. A latent command comes from the frozen encoder
named by ``env.skill_encoder_path``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import _MISSING_TYPE, MISSING

from isaaclab.utils.configclass import configclass
from isaaclab_tasks.utils import PresetCfg

from ._resolve import coerce_declared_types

_REFERENCE_SCHEDULES = frozenset({"random", "sequential", "round_robin", "custom"})
_START_MODES = frozenset({"auto", "fixed", "random", "uniform", "adaptive"})
_ADAPTIVE_SIGNALS = frozenset({"failure", "return"})


@configclass
class ReferenceSelectionCfg:
    """Which motion and which start frame each environment resets onto.

    The environment never decides this. ``schedule="custom"`` with ``custom_fn``
    is how an evaluation driver, a per-goal collector, or a paper protocol pins
    the trajectory rank per environment; combine it with ``start_mode="fixed"``
    to pin the frame as well.
    """

    schedule: str = "random"
    """Trajectory selection: random | sequential | round_robin | custom."""

    custom_fn: Callable | None = None
    """``(env_ids, num_trajectories) -> ranks`` for ``schedule="custom"``."""

    start_mode: str = "auto"
    """Start-frame policy: auto | fixed | random | uniform | adaptive.

    ``uniform`` starts anywhere in the selected trajectory, uniformly over its
    own ``[0, length - 1]``; ``random`` uses the fixed step range below.

    ``auto`` resolves to ``random`` when ``random_step_max > random_step_min``
    and to ``fixed`` otherwise.
    """

    start_frame: int = 0
    """Fixed start frame (``start_mode="fixed"``)."""

    random_step_min: int = 0
    random_step_max: int = 200
    """Inclusive start-frame range for ``start_mode="random"``."""

    full_trajectory: bool = False
    """SONIC joint rank+frame sampling from the adaptive failure distribution.

    When set, the adaptive sampler picks the trajectory AND the frame, so
    ``schedule`` no longer applies. A configured explicit random-trajectory
    branch may wrap this sampler without changing its failure bookkeeping.
    """

    adaptive_weight_fn: Callable | None = None
    """``(ranks, steps) -> weights`` replacing the SONIC failure weighting."""

    adaptive_bin_size: int = 50
    adaptive_sequence_length_agnostic: bool = True
    adaptive_init_num_failures: float = 1.0
    adaptive_uniform_ratio: float = 0.1
    # SONIC-style adaptive-reset CURRICULUM. With `adaptive_uniform_ratio_final`
    # set, the uniform fraction ramps LINEARLY from `adaptive_uniform_ratio` to
    # the final value over `adaptive_ratio_ramp_frames` environment frames, then
    # holds. Uniform is 1 - adaptive, so 0.8 -> 0.2 grows the failure-weighted
    # share 20% -> 80%: sample broadly early, concentrate on the trajectories
    # the tracker keeps failing late. None disables the ramp (static ratio).
    adaptive_uniform_ratio_final: float | None = None
    adaptive_ratio_ramp_frames: int = 0
    adaptive_pre_failure_window: int = 200
    adaptive_failure_rate_max_over_mean: float = 50.0

    random_trajectory_sampling_ratio: float = 0.0
    """Explicit random-trajectory branch probability for full-trajectory sampling."""

    random_trajectory_start_fraction: float = 0.5
    """Leading trajectory fraction available to the explicit random branch."""

    rng_seed: int | None = None
    """Dedicated reference/reset RNG seed; ``None`` inherits the environment seed."""

    adaptive_signal: str = "failure"
    """What the full-trajectory sampler scores bins by: failure | return.

    ``failure`` is SONIC's failure-count sampler (the ``adaptive_*`` fields).
    ``return`` is SuperMimic's return-based sampler
    (the ``return_*`` fields); it needs
    ``full_trajectory=True`` and shares only ``adaptive_bin_size``.
    """

    return_uniform_ratio: float = 0.5
    return_softmax_ratio: float = 0.4
    return_memory_ratio: float = 0.1
    return_temperature: float = 25.0
    return_discount: float = 0.99
    return_ema: float = 0.2

    def resolve(self) -> None:
        """Normalize and validate in place. Idempotent."""
        self.schedule = str(self.schedule).strip().lower().replace("-", "_")
        if self.schedule not in _REFERENCE_SCHEDULES:
            raise ValueError(
                f"Unsupported reference schedule {self.schedule!r}; expected one "
                f"of {sorted(_REFERENCE_SCHEDULES)}."
            )
        if self.schedule == "custom" and self.custom_fn is None:
            raise ValueError(
                "schedule='custom' requires custom_fn(env_ids, num_trajectories)."
            )
        if self.custom_fn is not None and not callable(self.custom_fn):
            raise ValueError("custom_fn must be callable.")
        self.start_mode = str(self.start_mode).strip().lower()
        if self.start_mode not in _START_MODES:
            raise ValueError(
                f"Unsupported start_mode {self.start_mode!r}; expected one of "
                f"{sorted(_START_MODES)}."
            )
        if int(self.start_frame) < 0:
            raise ValueError("start_frame must be >= 0.")
        if int(self.random_step_min) < 0:
            raise ValueError("random_step_min must be >= 0.")
        if int(self.random_step_max) < int(self.random_step_min):
            raise ValueError("random_step_max must be >= random_step_min.")
        if self.adaptive_weight_fn is not None:
            if not callable(self.adaptive_weight_fn):
                raise ValueError("adaptive_weight_fn must be callable.")
            if self.full_trajectory:
                raise ValueError(
                    "adaptive_weight_fn is incompatible with full_trajectory "
                    "(SONIC joint rank+frame sampling owns both)."
                )
        if int(self.adaptive_bin_size) <= 0:
            raise ValueError("adaptive_bin_size must be positive.")
        if float(self.adaptive_init_num_failures) <= 0.0:
            raise ValueError("adaptive_init_num_failures must be positive.")
        if not 0.0 <= float(self.adaptive_uniform_ratio) <= 1.0:
            raise ValueError("adaptive_uniform_ratio must be in [0, 1].")
        if self.adaptive_uniform_ratio_final is not None:
            if not 0.0 <= float(self.adaptive_uniform_ratio_final) <= 1.0:
                raise ValueError("adaptive_uniform_ratio_final must be in [0, 1].")
            if int(self.adaptive_ratio_ramp_frames) <= 0:
                raise ValueError(
                    "adaptive_uniform_ratio_final needs a positive "
                    "adaptive_ratio_ramp_frames."
                )
        if int(self.adaptive_pre_failure_window) < 0:
            raise ValueError("adaptive_pre_failure_window must be >= 0.")
        if float(self.adaptive_failure_rate_max_over_mean) <= 0.0:
            raise ValueError("adaptive_failure_rate_max_over_mean must be positive.")
        if not 0.0 <= float(self.random_trajectory_sampling_ratio) <= 1.0:
            raise ValueError("random_trajectory_sampling_ratio must be in [0, 1].")
        if not 0.0 < float(self.random_trajectory_start_fraction) <= 1.0:
            raise ValueError("random_trajectory_start_fraction must be in (0, 1].")
        if (
            self.adaptive_uniform_ratio_final is not None
            and float(self.random_trajectory_sampling_ratio) > 0.0
        ):
            raise ValueError(
                "adaptive_uniform_ratio_final (the reset-curriculum ramp) is set "
                "while random_trajectory_sampling_ratio > 0: the ramp would only "
                "rescale the adaptive branch INSIDE the random-trajectory "
                "wrapper (effective failure share "
                f"{float(self.random_trajectory_sampling_ratio):.0%} smaller "
                "than the ramp endpoints suggest), which makes the ramp nearly "
                "a no-op. Ramp on selection=sonic "
                "(random_trajectory_sampling_ratio=0), or drop the ramp."
            )
        if float(self.random_trajectory_sampling_ratio) > 0.0 and not bool(
            self.full_trajectory
        ):
            raise ValueError(
                "random_trajectory_sampling_ratio requires full_trajectory=true."
            )
        self.adaptive_signal = str(self.adaptive_signal).strip().lower()
        if self.adaptive_signal not in _ADAPTIVE_SIGNALS:
            raise ValueError(
                f"Unsupported adaptive_signal {self.adaptive_signal!r}; expected "
                f"one of {sorted(_ADAPTIVE_SIGNALS)}."
            )
        if self.adaptive_signal == "return" and (
            not bool(self.full_trajectory)
            or float(self.random_trajectory_sampling_ratio) > 0.0
            or self.adaptive_uniform_ratio_final is not None
        ):
            raise ValueError(
                "adaptive_signal='return' samples rank and frame jointly: it "
                "needs full_trajectory=true and no random-trajectory branch or "
                "failure-sampler ratio ramp."
            )

    def resolved_start_mode(self) -> str:
        """The concrete start mode, with ``auto`` decided."""
        if self.start_mode != "auto":
            return self.start_mode
        return (
            "random"
            if int(self.random_step_max) > int(self.random_step_min)
            else "fixed"
        )


@configclass
class ReferenceChannelCfg:
    """What the environment measures the robot against."""

    anchor_body_name: str = "pelvis"
    """Body whose frame anchor-relative reference quantities are expressed in."""

    joint_names: list[str] | None = None
    """Pinned joint order of the joint-space reference (None = live order)."""

    mpjpe_body_names: list[str] = MISSING
    """Bodies of the root-relative MPJPE tracking metric (required)."""

    ee_body_names: list[str] = []
    """End-effector bodies of the expert macro state."""

    keypoint_body_names: list[str] = []
    """Keypoint bodies of the expert macro state."""

    selection: ReferenceSelectionCfg = ReferenceSelectionCfg()

    transition_metric_window_steps: int = 200
    """EWMA time constant in control steps for transition health metrics."""

    def resolve(self) -> None:
        """Normalize and validate in place. Idempotent."""
        self.selection.resolve()
        if int(self.transition_metric_window_steps) < 1:
            raise ValueError("transition_metric_window_steps must be >= 1.")
        if isinstance(self.mpjpe_body_names, _MISSING_TYPE):
            raise ValueError("ReferenceChannelCfg.mpjpe_body_names is required.")


# ``configclass`` deep-copies defaults, so an unset required field holds a fresh
# ``_MISSING_TYPE`` instance, not the ``MISSING`` singleton.
def _resolved_preset(value):
    """Collapse a still-unresolved :class:`PresetCfg` to its default alternative.

    A config built directly, in a test or an evaluation driver, never passes
    through Isaac Lab's preset resolution.
    """
    while isinstance(value, PresetCfg):
        value = value.default
    return value


@configclass
class ReferenceSelectionPreset(PresetCfg):
    """Reset-start sampling profiles, selectable at launch.

    ``default`` is this repo's reset distribution; the 2026-07-27 screen
    attributed ~5.6x episode length at 4096 environments to it rather than to
    SONIC's rewards or actuators. ``sonic`` is the release sampler it was
    measured against, and ``frame0`` is the fixed-start protocol the low-level
    qualification gate runs. ``random80_adaptive20`` is the repo experiment
    sampler: uniform trajectory plus a uniformly random first-half frame on
    80% of resets, and the learned SONIC failure sampler on the remaining 20%.
    ``uniform_any`` is uniform trajectory plus uniform start frame over the
    whole trajectory, with no adaptive component. ``supermimic`` is
    SuperMimic's return-based sampler (low-return bins drawn more often).
    """

    default: ReferenceSelectionCfg = ReferenceSelectionCfg(
        schedule="random",
        start_mode="auto",
        random_step_min=0,
        random_step_max=200,
        full_trajectory=False,
        adaptive_failure_rate_max_over_mean=50.0,
    )
    sonic: ReferenceSelectionCfg = ReferenceSelectionCfg(
        schedule="random",
        start_mode="auto",
        random_step_min=0,
        random_step_max=0,
        full_trajectory=True,
        adaptive_failure_rate_max_over_mean=200.0,
    )
    random80_adaptive20: ReferenceSelectionCfg = ReferenceSelectionCfg(
        schedule="random",
        start_mode="auto",
        random_step_min=0,
        random_step_max=0,
        full_trajectory=True,
        adaptive_uniform_ratio=0.0,
        adaptive_failure_rate_max_over_mean=200.0,
        random_trajectory_sampling_ratio=0.8,
        random_trajectory_start_fraction=0.5,
    )
    frame0: ReferenceSelectionCfg = ReferenceSelectionCfg(
        schedule="random",
        start_mode="fixed",
        start_frame=0,
    )
    # Uniform trajectory, uniform start frame anywhere in that trajectory, no
    # failure-adaptive sampling at all (user directive 2026-09-15 for the
    # 40-clip LAFAN1 set, where the SONIC sampler is not wanted yet).
    uniform_any: ReferenceSelectionCfg = ReferenceSelectionCfg(
        schedule="random",
        start_mode="uniform",
        full_trajectory=False,
    )
    # SuperMimic's return-based reset sampling (arXiv 2610.28480, App. D.1):
    # 1 s bins, 50% uniform / 40% softmax(-25 G_b) / 10% past softmax weight.
    supermimic: ReferenceSelectionCfg = ReferenceSelectionCfg(
        schedule="random",
        start_mode="auto",
        random_step_min=0,
        random_step_max=0,
        full_trajectory=True,
        adaptive_bin_size=50,
        adaptive_signal="return",
    )


@configclass
class CommandInterfaceCfg:
    """The declared reference channel of an imitation environment."""

    reference: ReferenceChannelCfg = MISSING

    def resolve(self) -> None:
        """Normalize and validate the whole interface. Idempotent."""
        coerce_declared_types(self)
        if isinstance(self.reference, _MISSING_TYPE):
            raise ValueError("CommandInterfaceCfg.reference is required.")
        self.reference.selection = _resolved_preset(self.reference.selection)
        self.reference.resolve()


__all__ = [
    "CommandInterfaceCfg",
    "ReferenceChannelCfg",
    "ReferenceSelectionCfg",
    "ReferenceSelectionPreset",
]
