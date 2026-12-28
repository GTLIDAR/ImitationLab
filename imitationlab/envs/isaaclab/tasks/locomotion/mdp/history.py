"""Proprioception and action history, and the masked reset that refills it.

Shift the three rings by channel, then append the new observation."""

from __future__ import annotations

import warp as wp

from imitationlab.envs.isaaclab.task_model.g1_math import RESET_NOISE_WIDTHS

from ...common.warp import (
    link_to_com_lin_vel,
    quat_exp,
    quat_mul,
    quat_wxyz_to_rotmat,
    rng_key,
    symmetric_f32,
    uniform_f32,
)
from .kinematics import (
    G1Reference,
    _copy,
    _put3,
    _put_rot6d,
    _quat,
    _vec3,
    reference_row,
)

# Counter-RNG streams. ``counter`` is the world's episode index for the reset
# streams, so reset draws do not depend on the step mode.
STREAM_POSITION = 11
STREAM_ROTATION = 12
STREAM_LINEAR_VELOCITY = 13
STREAM_ANGULAR_VELOCITY = 14
STREAM_JOINT = 15
STREAM_OFFSET = 16
STREAM_RESET_PROPRIO = 17
STREAM_STEP_PROPRIO = 18

_POSITION_WIDTH = wp.vec3(*RESET_NOISE_WIDTHS["position"])
_ROTATION_WIDTH = wp.vec3(*RESET_NOISE_WIDTHS["rotation"])
_LINEAR_WIDTH = wp.vec3(*RESET_NOISE_WIDTHS["linear_velocity"])
_ANGULAR_WIDTH = wp.vec3(*RESET_NOISE_WIDTHS["angular_velocity"])


# -- proprioception and history ------------------------------------------------


@wp.func
def _write_proprio(
    out: wp.array(dtype=wp.float32),
    state: wp.array(dtype=wp.float32),
    action: wp.array(dtype=wp.float32),
    context: wp.array(dtype=wp.float32),
    ref_rotation: wp.mat33,
    default_q: wp.array(dtype=wp.float32),
):
    """``G1MDP.proprio`` without noise: q, qd, omega, gravity, action, rot6d."""
    rotation = quat_wxyz_to_rotmat(_quat(state))
    inverse = wp.transpose(rotation)
    for j in range(29):
        out[j] = state[13 + j] - default_q[j] - context[1 + j]
        out[29 + j] = state[42 + j]
        out[64 + j] = action[j]
    _put3(out, 58, inverse * _vec3(state, 10))
    _put3(out, 61, wp.vec3(-rotation[2, 0], -rotation[2, 1], -rotation[2, 2]))
    _put_rot6d(out, 93, inverse * ref_rotation)


@wp.func
def _add_noise(
    out: wp.array(dtype=wp.float32), width: wp.array(dtype=wp.float32), key: wp.uint64
):
    for i in range(out.shape[0]):
        out[i] = out[i] + symmetric_f32(key, i) * width[i]


@wp.kernel
def shift_history(
    states: wp.array3d(dtype=wp.float32),
    actions: wp.array3d(dtype=wp.float32),
    proprio: wp.array3d(dtype=wp.float32),
):
    """One thread owns a column, so in-place time shifts never race."""
    w, j = wp.tid()
    for t in range(9):
        if j < 71:
            states[w, t, j] = states[w, t + 1, j]
        if j < 29:
            actions[w, t, j] = actions[w, t + 1, j]
        proprio[w, t, j] = proprio[w, t + 1, j]


@wp.kernel
def append_history(
    state: wp.array2d(dtype=wp.float32),
    action: wp.array2d(dtype=wp.float32),
    context: wp.array2d(dtype=wp.float32),
    rank: wp.array(dtype=wp.float32),
    frame: wp.array(dtype=wp.float32),
    ref: G1Reference,
    default_q: wp.array(dtype=wp.float32),
    noise_width: wp.array(dtype=wp.float32),
    obs_noise_enabled: wp.bool,
    seed: wp.uint64,
    noise_counter: wp.array(dtype=wp.int32),
    states: wp.array3d(dtype=wp.float32),
    actions: wp.array3d(dtype=wp.float32),
    proprio: wp.array3d(dtype=wp.float32),
):
    """Append one step to the three (W, 10, D) histories, oldest first.

    ``noise_counter`` must differ on every step of a world, such as MDP2's
    ``steps``.
    """
    w = wp.tid()
    _copy(state[w], states[w, 9])
    _copy(action[w], actions[w, 9])
    row = reference_row(ref, int(rank[w]), int(frame[w]))
    out = proprio[w, 9]
    _write_proprio(
        out,
        state[w],
        action[w],
        context[w],
        quat_wxyz_to_rotmat(_quat(ref.states[row])),
        default_q,
    )
    if obs_noise_enabled:
        _add_noise(
            out, noise_width, rng_key(seed, STREAM_STEP_PROPRIO, w, noise_counter[w])
        )


# -- reset ---------------------------------------------------------------------


@wp.kernel
def reset_joint_offsets(
    mask: wp.array(dtype=wp.bool),
    seed: wp.uint64,
    counter: wp.array(dtype=wp.int32),
    context: wp.array2d(dtype=wp.float32),
):
    w = wp.tid()
    if mask[w]:
        offset_key = rng_key(seed, STREAM_OFFSET, w, counter[w])
        for j in range(29):
            context[w, 1 + j] = -0.01 + 0.02 * uniform_f32(offset_key, j)


@wp.kernel
def g1_masked_reset_kernel(
    mask: wp.array(dtype=wp.bool),
    rank: wp.array(dtype=wp.float32),
    start_frame: wp.array(dtype=wp.float32),
    ref: G1Reference,
    default_q: wp.array(dtype=wp.float32),
    noise_width: wp.array(dtype=wp.float32),
    joint_lower: wp.array(dtype=wp.float32),
    joint_upper: wp.array(dtype=wp.float32),
    joint_ids: wp.array(dtype=wp.int32),
    env_origins: wp.array(dtype=wp.vec3),
    body_com_pos_b: wp.array2d(dtype=wp.vec3),
    reset_noise_enabled: wp.bool,
    obs_noise_enabled: wp.bool,
    guard_shoulders: wp.bool,
    seed: wp.uint64,
    reset_counter: wp.array(dtype=wp.int32),
    context: wp.array2d(dtype=wp.float32),
    root_link_pose_w: wp.array(dtype=wp.transformf),
    root_com_vel_w: wp.array(dtype=wp.spatial_vectorf),
    joint_pos: wp.array2d(dtype=wp.float32),
    joint_vel: wp.array2d(dtype=wp.float32),
    joint_pos_target: wp.array2d(dtype=wp.float32),
    states: wp.array3d(dtype=wp.float32),
    actions: wp.array3d(dtype=wp.float32),
    proprio: wp.array3d(dtype=wp.float32),
):
    """Start new episodes in the masked worlds; leave the others untouched.

    ``joint_lower``/``joint_upper`` are the hard limits in canonical order.
    ``reset_counter`` is the world's episode index: it keys the draws and then
    advances. The caller commits the written scene fields.
    """
    w = wp.tid()
    if not mask[w]:
        return
    episode = reset_counter[w]
    reset_counter[w] = episode + 1
    clip = int(rank[w])
    start = int(start_frame[w])
    state = states[w, 0]
    _copy(ref.states[reference_row(ref, clip, start)], state)

    if reset_noise_enabled:
        position = rng_key(seed, STREAM_POSITION, w, episode)
        rotation_key = rng_key(seed, STREAM_ROTATION, w, episode)
        linear = rng_key(seed, STREAM_LINEAR_VELOCITY, w, episode)
        angular = rng_key(seed, STREAM_ANGULAR_VELOCITY, w, episode)
        rotvec = wp.vec3(0.0, 0.0, 0.0)
        for i in range(3):
            state[i] = state[i] + symmetric_f32(position, i) * _POSITION_WIDTH[i]
            rotvec[i] = symmetric_f32(rotation_key, i) * _ROTATION_WIDTH[i]
            state[7 + i] = state[7 + i] + symmetric_f32(linear, i) * _LINEAR_WIDTH[i]
            state[10 + i] = (
                state[10 + i] + symmetric_f32(angular, i) * _ANGULAR_WIDTH[i]
            )
        turned = quat_mul(quat_exp(rotvec), _quat(state))
        for i in range(4):
            state[3 + i] = turned[i]
        joint_key = rng_key(seed, STREAM_JOINT, w, episode)
        for j in range(29):
            state[13 + j] = state[13 + j] + (-0.1 + 0.2 * uniform_f32(joint_key, j))
    for j in range(29):
        state[13 + j] = wp.clamp(state[13 + j], joint_lower[j], joint_upper[j])
    if guard_shoulders:
        # Canonical pitch 11/12 and roll 15/16. In some crawls the IK pose
        # places the upper arm inside the torso. Raised arms need more room.
        for side in range(2):
            sign = 1.0 - 2.0 * float(side)
            roll = 15 + side
            if sign * state[13 + roll] < -0.50:
                raised = wp.abs(state[13 + 11 + side]) > 2.35
                angle = sign * wp.where(raised, 0.42, 0.10)
                state[13 + roll] = wp.clamp(angle, joint_lower[roll], joint_upper[roll])
    quat = _quat(state)
    rotation = quat_wxyz_to_rotmat(quat)
    omega = _vec3(state, 10)
    linear_com = link_to_com_lin_vel(
        _vec3(state, 7), omega, rotation, body_com_pos_b[w, 0]
    )
    root_link_pose_w[w] = wp.transformf(
        _vec3(state, 0) + env_origins[w], wp.quatf(quat[1], quat[2], quat[3], quat[0])
    )
    root_com_vel_w[w] = wp.spatial_vectorf(
        linear_com[0], linear_com[1], linear_com[2], omega[0], omega[1], omega[2]
    )
    for j in range(joint_ids.shape[0]):
        solver = joint_ids[j]
        joint_pos[w, solver] = state[13 + j]
        joint_vel[w, solver] = state[42 + j]
        joint_pos_target[w, solver] = state[13 + j]

    for j in range(29):
        actions[w, 0, j] = 0.0
    out = proprio[w, 0]
    _write_proprio(
        out,
        state,
        actions[w, 0],
        context[w],
        quat_wxyz_to_rotmat(_quat(ref.states[reference_row(ref, clip, start)])),
        default_q,
    )
    if obs_noise_enabled:
        _add_noise(out, noise_width, rng_key(seed, STREAM_RESET_PROPRIO, w, episode))
    for t in range(1, 10):
        _copy(state, states[w, t])
        _copy(actions[w, 0], actions[w, t])
        _copy(out, proprio[w, t])


@wp.kernel
def commit_separated_legs(
    moved: wp.array(dtype=wp.bool),
    joint_ids: wp.array(dtype=wp.int32),
    default_q: wp.array(dtype=wp.float32),
    noise_width: wp.array(dtype=wp.float32),
    obs_noise_enabled: wp.bool,
    seed: wp.uint64,
    reset_counter: wp.array(dtype=wp.int32),
    context: wp.array2d(dtype=wp.float32),
    joint_pos: wp.array2d(dtype=wp.float32),
    joint_pos_target: wp.array2d(dtype=wp.float32),
    states: wp.array3d(dtype=wp.float32),
    proprio: wp.array3d(dtype=wp.float32),
):
    """Commit corrected joint positions, reusing the original reset noise draw."""
    w = wp.tid()
    if not moved[w]:
        return
    key = rng_key(seed, STREAM_RESET_PROPRIO, w, reset_counter[w] - 1)
    for j in range(29):
        q = states[w, 0, 13 + j]
        joint_pos[w, joint_ids[j]] = q
        joint_pos_target[w, joint_ids[j]] = q
        obs = q - default_q[j] - context[w, 1 + j]
        if obs_noise_enabled:
            obs += symmetric_f32(key, j) * noise_width[j]
        for t in range(10):
            states[w, t, 13 + j] = q
            proprio[w, t, j] = obs
