"""Protocol-based tracking metrics and root-trace capture (no simulator)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from imitationlab.envs.isaaclab.task_model.g1_kinematics import (
    G1_EE_BODY_NAMES,
    G1_TRACKED_BODY_NAMES,
)
from imitationlab.evaluation.closed_loop_metrics import (
    resolve_existing_body_names,
    tracking_metrics,
)
from imitationlab.evaluation.root_tracking_trace import RootTrackingTrace


def _bodies(offset: float):
    pos = torch.zeros(2, 14, 3)
    pos[..., 0] = offset
    quat = torch.zeros(2, 14, 4)
    quat[..., 0] = 1.0
    return pos, quat, torch.zeros(2, 14, 3), torch.zeros(2, 14, 3)


def _env():
    """Two envs: the robot is 0.1 m ahead of its reference along x."""
    reference = torch.zeros(2, 71)
    reference[:, 3] = 1.0
    state = reference.clone()
    state[:, 0] = 0.1
    state[:, 13:42] = 0.2
    library = SimpleNamespace(ref_state=lambda rank, frame: reference)
    return SimpleNamespace(
        g1_library=library,
        g1_cursor=lambda: (torch.tensor([0, 1]), torch.tensor([4, 5])),
        g1_state=lambda: state,
        g1_body_state_w=lambda: _bodies(0.1),
        g1_reference_body_state_w=lambda: _bodies(0.0),
        scene=SimpleNamespace(
            env_origins=torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
        ),
    )


def test_end_effectors_are_tracked_bodies() -> None:
    assert set(G1_EE_BODY_NAMES) <= set(G1_TRACKED_BODY_NAMES)
    assert resolve_existing_body_names(["pelvis", "head"]) == ["pelvis"]


def test_tracking_metrics_read_the_protocol_state() -> None:
    metrics, lin_vel, failure = tracking_metrics(
        _env(),
        tracked_body_names=list(G1_TRACKED_BODY_NAMES),
        ee_body_names=list(G1_EE_BODY_NAMES),
        tracking_success_root_height_threshold=0.25,
        tracking_success_root_ori_threshold=1.0,
    )
    two = torch.full((2,), 0.1)
    torch.testing.assert_close(metrics["root_pos_xyz_error_m"], two)
    torch.testing.assert_close(metrics["tracking_mpjpe_g_m"], two)
    torch.testing.assert_close(metrics["ee_pos_error_m"], two)
    torch.testing.assert_close(metrics["joint_pos_rmse_rad"], 2 * two)
    # Root-relative: both bodies and root moved by the same 0.1 m.
    assert metrics["tracking_mpjpe_m"].abs().max() < 1e-6
    assert metrics["root_ori_error_rad"].abs().max() < 1e-6
    assert lin_vel is not None and not failure.any()


def test_trace_capture_stores_env_local_xyzw_rows() -> None:
    trace = RootTrackingTrace(
        env_origins=torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]),
        trajectory_ranks=[0, 1],
        motion_names=["a", "b"],
        step_dt=0.02,
        provenance={},
    )
    trace.capture(
        _env(),
        active=torch.tensor([True, True]),
        tracked_body_names=list(G1_TRACKED_BODY_NAMES),
    )
    arrays = trace.arrays()
    row = arrays["rows"][0, 1]
    # Robot x, then its identity quaternion in XYZW, then the reference x.
    assert row[:8].tolist() == pytest.approx([0.1, 0, 0, 0, 0, 0, 1, 0], abs=1e-6)
    assert arrays["local_step"][0].tolist() == [4, 5]
