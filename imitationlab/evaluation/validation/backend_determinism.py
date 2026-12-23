# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Randomization profiles of an evaluation config.

A comparison between two runs is only controlled when both keep the same
randomization. :func:`apply_randomization_profile` edits an env config's event
terms accordingly; the evaluator maps the same profiles onto the G1 switches.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "RANDOMIZATION_PROFILES",
    "apply_randomization_profile",
]

RANDOMIZATION_PROFILES = ("none", "startup", "reset", "no_push", "all")
"""Randomization kept by :func:`apply_randomization_profile`.

``none`` is the only setting under which two backends are comparable; the
others exist to attribute a gap to a specific randomization family.
``no_push`` keeps startup and reset randomization while removing only the
interval push.
"""

# Startup-mode domain randomization (asset properties). Every one of these
# draws from the global RNG, so leaving one on desynchronizes the two runs even
# when its physical effect is small.
_STARTUP_EVENT_NAMES = (
    "physics_material",
    "add_joint_default_pos",
    "base_com",
    "randomize_rigid_body_mass",
)

_POSE_KEYS = ("x", "y", "z", "roll", "pitch", "yaw")


def apply_randomization_profile(env_cfg: Any, profile: str) -> dict[str, bool]:
    """Keep only the randomization families named by ``profile``.

    Returns which families survived, for the probe's record.

    Raises:
        ValueError: unknown profile name.
    """
    if profile not in RANDOMIZATION_PROFILES:
        raise ValueError(
            f"Unknown randomization profile {profile!r}; expected one of "
            f"{list(RANDOMIZATION_PROFILES)}."
        )
    events = getattr(env_cfg, "events", None)
    if events is None:
        return {"startup": False, "reset": False, "push": False}

    keep_startup = profile in ("startup", "no_push", "all")
    keep_reset = profile in ("reset", "no_push", "all")
    keep_push = profile == "all"

    if not keep_startup:
        for name in _STARTUP_EVENT_NAMES:
            if hasattr(events, name):
                setattr(events, name, None)
    if not keep_push and hasattr(events, "push_robot"):
        events.push_robot = None
    if not keep_reset:
        # The reset event also *places* the robot on the reference, so it is
        # zeroed rather than removed: dropping it would leave the robot at its
        # spawn pose and make the probe measure nothing.
        reset_term = getattr(events, "reset_reference_state", None)
        if reset_term is not None:
            reset_term.params["pose_range"] = {key: (0.0, 0.0) for key in _POSE_KEYS}
            reset_term.params["velocity_range"] = {
                key: (0.0, 0.0) for key in _POSE_KEYS
            }
            reset_term.params["joint_position_range"] = (0.0, 0.0)

    return {"startup": keep_startup, "reset": keep_reset, "push": keep_push}
