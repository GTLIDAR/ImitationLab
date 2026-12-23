# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Randomization profiles of an evaluation config.

Plain stand-ins replace the Isaac Lab configs, so these run in the default
(Isaac-free) Pixi environment.
"""

from __future__ import annotations

import pytest

from imitationlab.evaluation.validation.backend_determinism import (
    apply_randomization_profile,
)


class _EventTerm:
    def __init__(self, **params):
        self.params = dict(params)


class _Events:
    def __init__(self):
        self.physics_material = _EventTerm()
        self.add_joint_default_pos = _EventTerm(pos_distribution_params=(-0.01, 0.01))
        self.base_com = _EventTerm()
        self.randomize_rigid_body_mass = _EventTerm()
        self.push_robot = _EventTerm()
        self.reset_reference_state = _EventTerm(
            pose_range={"x": (-0.05, 0.05), "yaw": (-0.2, 0.2)},
            velocity_range={"x": (-0.5, 0.5)},
            joint_position_range=(-0.1, 0.1),
        )


class _TaskCfg:
    def __init__(self):
        self.events = _Events()


def test_profile_none_removes_every_randomization_source():
    cfg = _TaskCfg()
    kept = apply_randomization_profile(cfg, "none")
    assert kept == {"startup": False, "reset": False, "push": False}
    events = cfg.events
    assert events.physics_material is None
    assert events.add_joint_default_pos is None
    assert events.base_com is None
    assert events.randomize_rigid_body_mass is None
    assert events.push_robot is None
    # The reset event survives -- it is what places the robot on the reference --
    # but with every perturbation range collapsed to zero.
    reset = events.reset_reference_state
    assert set(reset.params["pose_range"].values()) == {(0.0, 0.0)}
    assert set(reset.params["velocity_range"].values()) == {(0.0, 0.0)}
    assert reset.params["joint_position_range"] == (0.0, 0.0)


def test_profile_startup_keeps_asset_randomization_but_drops_pushes():
    cfg = _TaskCfg()
    kept = apply_randomization_profile(cfg, "startup")
    assert kept == {"startup": True, "reset": False, "push": False}
    assert cfg.events.physics_material is not None
    assert cfg.events.push_robot is None
    assert cfg.events.reset_reference_state.params["joint_position_range"] == (0.0, 0.0)


def test_profile_no_push_keeps_startup_and_reset_randomization():
    cfg = _TaskCfg()
    kept = apply_randomization_profile(cfg, "no_push")
    assert kept == {"startup": True, "reset": True, "push": False}
    events = cfg.events
    assert events.physics_material is not None
    assert events.add_joint_default_pos is not None
    assert events.base_com is not None
    assert events.randomize_rigid_body_mass is not None
    assert events.push_robot is None
    assert events.reset_reference_state.params["pose_range"] == {
        "x": (-0.05, 0.05),
        "yaw": (-0.2, 0.2),
    }
    assert events.reset_reference_state.params["velocity_range"] == {"x": (-0.5, 0.5)}
    assert events.reset_reference_state.params["joint_position_range"] == (
        -0.1,
        0.1,
    )


def test_profile_all_changes_nothing():
    cfg = _TaskCfg()
    kept = apply_randomization_profile(cfg, "all")
    assert kept == {"startup": True, "reset": True, "push": True}
    assert cfg.events.push_robot is not None
    assert cfg.events.reset_reference_state.params["joint_position_range"] == (
        -0.1,
        0.1,
    )


def test_rejects_an_unknown_profile():
    with pytest.raises(ValueError, match="Unknown randomization profile"):
        apply_randomization_profile(_TaskCfg(), "sometimes")
