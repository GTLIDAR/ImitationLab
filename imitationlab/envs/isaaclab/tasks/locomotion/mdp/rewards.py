"""Tracking errors and the formula that turns an error into a reward.

One Warp kernel measures all errors, and MDP2 gives each one a name, such as
``mdp2.quantities.body_pos_error``. ``motion_tracking_env_cfg.py`` chooses the rewards,
their widths and weights. ``task_model.g1_math.G1MDP`` scores imagined states with the
same formulas.
"""

import warp as wp

from imitationlab.envs.isaaclab.mdp import paired_term
from imitationlab.envs.isaaclab.task_model.g1_math import (
    gaussian_tracking as _gaussian_tracking,
)

from ...common.warp import quat_wxyz_to_rotmat
from .frames import heading, rotation_error_sq
from .kinematics import (
    G1Reference,
    _quat,
    _reference_body,
    _vec3,
    _xyzw_rotmat,
    reference_row,
)

ERROR_NAMES = (
    "body_pos_error",  # m^2, mean over the tracked bodies, after re-anchoring
    "body_ori_error",  # rad^2, mean over the tracked bodies, after re-anchoring
    "body_lin_vel_error",  # (m/s)^2, mean over the tracked bodies
    "body_ang_vel_error",  # (rad/s)^2, mean over the tracked bodies
    "root_pos_error",  # m^2, in the world
    "root_ori_error",  # rad^2, in the world
    "action_change",  # squared change of the action since the last step
    "joint_limit_excess",  # rad beyond the soft limits, summed over the joints
)
"""Columns written by ``g1_tracking_errors_kernel``."""

METRIC_NAMES = ("mpjpe_l_mm", "mpjpe_g_mm", "anchor_pos_err_m", "anchor_ori_err_rad")
"""Columns of the tracking metrics, which are logged and never rewarded."""


@paired_term
class gaussian_tracking:
    """``exp(-error_sq / std^2)``: one at the reference, falling with the error."""

    @staticmethod
    def torch(error_sq, std, scale):
        return _gaussian_tracking(error_sq, std, scale)

    @staticmethod
    def warp(
        world: int, error_sq: wp.array(dtype=float), std: float, scale: float
    ) -> float:
        std = std * scale
        return wp.exp(-error_sq[world] / (std * std))


@wp.kernel
def g1_tracking_errors_kernel(
    state: wp.array2d(dtype=wp.float32),
    action: wp.array2d(dtype=wp.float32),
    rank: wp.array(dtype=wp.float32),
    frame: wp.array(dtype=wp.float32),
    ref: G1Reference,
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_link_lin_vel_w: wp.array2d(dtype=wp.vec3),
    body_link_ang_vel_w: wp.array2d(dtype=wp.vec3),
    env_origins: wp.array(dtype=wp.vec3),
    body_ids: wp.array(dtype=wp.int32),
    soft_lower: wp.array(dtype=wp.float32),
    soft_upper: wp.array(dtype=wp.float32),
    heading_velocity: wp.bool,
    previous_action: wp.array2d(dtype=wp.float32),
    errors: wp.array2d(dtype=wp.float32),
    metrics: wp.array2d(dtype=wp.float32),
):
    """Measure every tracking error in one pass over the bodies and joints.

    The reference is moved to the robot's horizontal position and heading before the
    body poses are compared. ``previous_action`` is the last action in the history, so
    this runs before the history advances.
    """
    w = wp.tid()
    s = state[w]
    row = reference_row(ref, int(rank[w]), int(frame[w]))
    r = ref.states[row]
    p = _vec3(s, 0)
    rotation = quat_wxyz_to_rotmat(_quat(s))
    ref_p = _vec3(r, 0)
    ref_rotation = quat_wxyz_to_rotmat(_quat(r))
    delta = heading(rotation * wp.transpose(ref_rotation))
    anchor = wp.vec3(p[0], p[1], ref_p[2])

    pos_error = wp.float32(0.0)
    ori_error = wp.float32(0.0)
    lin_error = wp.float32(0.0)
    ang_error = wp.float32(0.0)
    local_error = wp.float32(0.0)
    global_error = wp.float32(0.0)
    for b in range(body_ids.shape[0]):
        body = body_ids[b]
        pose = body_link_pose_w[w, body]
        bp = wp.transform_get_translation(pose) - env_origins[w]
        br = _xyzw_rotmat(wp.transform_get_rotation(pose))
        ref_bp, ref_br, target_lin, target_ang = _reference_body(ref, row, b)
        if heading_velocity:
            target_lin = delta * target_lin
            target_ang = delta * target_ang
        pos_error += wp.length_sq(anchor + delta * (ref_bp - ref_p) - bp)
        ori_error += rotation_error_sq(delta * ref_br, br)
        lin_error += wp.length_sq(target_lin - body_link_lin_vel_w[w, body])
        ang_error += wp.length_sq(target_ang - body_link_ang_vel_w[w, body])
        local_error += wp.length((bp - p) - (ref_bp - ref_p))
        global_error += wp.length(bp - ref_bp)

    count = float(body_ids.shape[0])
    action_rate = wp.float32(0.0)
    limit = wp.float32(0.0)
    for j in range(29):
        d = action[w, j] - previous_action[w, j]
        action_rate += d * d
        q = s[13 + j]
        limit += wp.max(q - soft_upper[j], 0.0) + wp.max(soft_lower[j] - q, 0.0)

    # The order is ERROR_NAMES.
    errors[w, 0] = pos_error / count
    errors[w, 1] = ori_error / count
    errors[w, 2] = lin_error / count
    errors[w, 3] = ang_error / count
    errors[w, 4] = wp.length_sq(ref_p - p)
    errors[w, 5] = rotation_error_sq(ref_rotation, rotation)
    errors[w, 6] = action_rate
    errors[w, 7] = limit

    # The order is METRIC_NAMES.
    metrics[w, 0] = local_error / count * 1000.0
    metrics[w, 1] = global_error / count * 1000.0
    metrics[w, 2] = wp.length(ref_p - p)
    metrics[w, 3] = wp.sqrt(rotation_error_sq(ref_rotation, rotation))
