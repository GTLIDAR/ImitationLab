"""Warp implementation of the ``imitation-g1-v1`` task terms.

Every formula follows ``task_model.g1_math`` (``G1MDP``, ``G1ReferenceLibrary``).
Canonical joint order is ``G1_ISAACLAB_JOINT_NAMES``; ``joint_ids`` maps it to
the solver's order and ``body_ids`` maps ``G1_TRACKED_BODY_NAMES`` likewise.
Positions in states are relative to the environment origin. ``rank`` and
``frame`` are ``float32`` arrays holding exact integers.

The ``wp.func`` hooks ``g1_action_target`` and ``g1_tracking_failed`` follow the
MDP2 per-world calling convention. The kernels are launched by the caller.
"""

from __future__ import annotations

import torch
import warp as wp

from imitationlab.envs.isaaclab.task_model.g1_math import (
    CONTEXT_DIM,
    CONTROL_DT,
    GOAL_FRAME_DIM,
    PROPRIO_DIM,
    RESET_NOISE_WIDTHS,
    REWARD_WEIGHTS,
    STATE_DIM,
    TABLE_CHUNK,
)
from imitationlab.envs.isaaclab.tasks.mdp2.common import (
    com_to_link_lin_vel,
    link_to_com_lin_vel,
    quat_exp,
    quat_mul,
    quat_wxyz_to_rotmat,
    rng_key,
    rotmat_to_rot6d,
    symmetric_f32,
    uniform_f32,
)

NUM_JOINTS = 29
NUM_BODIES = 14
HISTORY = 10
GOAL_FRAMES = 10
PROPRIO_HISTORY_DIM = HISTORY * PROPRIO_DIM  # 990
GOAL_DIM = GOAL_FRAMES * GOAL_FRAME_DIM  # 730
CRITIC_FEATURE_DIM = 184
POLICY_EXPLICIT_DIM = PROPRIO_HISTORY_DIM + GOAL_DIM  # 1720
CRITIC_EXPLICIT_DIM = CRITIC_FEATURE_DIM + GOAL_DIM  # 914

REWARD_NAMES = tuple(REWARD_WEIGHTS)
"""Column order of ``reward_parts``."""
METRIC_NAMES = ("mpjpe_l_mm", "mpjpe_g_mm", "anchor_pos_err_m", "anchor_ori_err_rad")
"""Column order of ``metrics``."""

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

_W_BODY_POS = REWARD_WEIGHTS["body_pos"]
_W_BODY_ORI = REWARD_WEIGHTS["body_ori"]
_W_BODY_LIN = REWARD_WEIGHTS["body_lin_vel"]
_W_BODY_ANG = REWARD_WEIGHTS["body_ang_vel"]
_W_ROOT_POS = REWARD_WEIGHTS["root_pos"]
_W_ROOT_ORI = REWARD_WEIGHTS["root_ori"]
_W_ACTION = REWARD_WEIGHTS["action_rate"]
_W_LIMIT = REWARD_WEIGHTS["joint_limit"]
_POSITION_WIDTH = wp.vec3(*RESET_NOISE_WIDTHS["position"])
_ROTATION_WIDTH = wp.vec3(*RESET_NOISE_WIDTHS["rotation"])
_LINEAR_WIDTH = wp.vec3(*RESET_NOISE_WIDTHS["linear_velocity"])
_ANGULAR_WIDTH = wp.vec3(*RESET_NOISE_WIDTHS["angular_velocity"])


# -- host-side tables ----------------------------------------------------------


@wp.struct
class G1Chain:
    """Kinematic paths from the pelvis to each tracked body."""

    origin_pos: wp.array(dtype=wp.vec3)
    origin_rot: wp.array(dtype=wp.mat33)
    axis: wp.array(dtype=wp.vec3)
    joint: wp.array(dtype=wp.int32)  # canonical joint index, -1 for fixed
    path: wp.array2d(dtype=wp.int32)  # (body, depth): link entries, root first
    depth: wp.array(dtype=wp.int32)


@wp.struct
class G1Reference:
    """The reference bank as device arrays. Body tables are indexed (row, body).

    Without ``has_bodies`` the tables are empty and the kernels compute the
    reference bodies of a row by forward kinematics through ``chain``.
    """

    states: wp.array2d(dtype=wp.float32)
    start: wp.array(dtype=wp.int32)
    length: wp.array(dtype=wp.int32)
    body_pos: wp.array2d(dtype=wp.vec3)
    body_rot: wp.array2d(dtype=wp.mat33)
    body_lin_vel: wp.array2d(dtype=wp.vec3)
    body_ang_vel: wp.array2d(dtype=wp.vec3)
    has_bodies: wp.bool
    chain: G1Chain


def make_reference(library, *, body_table: bool = True) -> G1Reference:
    """Build the device tables of a ``G1ReferenceLibrary``, without changing it.

    The body table takes 252 floats per row. With ``body_table=False`` none is
    built, and the rows are read where the library holds them (GPU, host-mapped
    or managed memory).
    """
    device = str(library.device)
    states = library.states.contiguous()
    ref = G1Reference()
    ref.states = wp.from_torch(states, dtype=wp.float32)
    ref.start = wp.from_torch(library.start.int().contiguous(), dtype=wp.int32)
    ref.length = wp.from_torch(library.length.int().contiguous(), dtype=wp.int32)
    ref.chain = make_chain(library.kin, library.body_names, device)
    ref.has_bodies = bool(body_table)
    if body_table:
        bodies = library.body_table
        if bodies is None:
            parts = []
            for lo in range(0, library.num_rows, TABLE_CHUNK):
                row = states[lo : lo + TABLE_CHUNK]
                parts.append(
                    library.kin.forward_with_velocity(
                        row[:, :3],
                        _torch_rotmat(row[:, 3:7]),
                        row[:, 13:42],
                        row[:, 7:10],
                        row[:, 10:13],
                        row[:, 42:71],
                        library.body_names,
                    )
                )
            bodies = tuple(torch.cat(column) for column in zip(*parts))
        pos, rot, lin, ang = (part.contiguous() for part in bodies)
        ref.body_pos = wp.from_torch(pos, dtype=wp.vec3)
        ref.body_rot = wp.from_torch(rot, dtype=wp.mat33)
        ref.body_lin_vel = wp.from_torch(lin, dtype=wp.vec3)
        ref.body_ang_vel = wp.from_torch(ang, dtype=wp.vec3)
    else:
        shape = (0, len(library.body_names))
        ref.body_pos = wp.zeros(shape, dtype=wp.vec3, device=device)
        ref.body_rot = wp.zeros(shape, dtype=wp.mat33, device=device)
        ref.body_lin_vel = wp.zeros(shape, dtype=wp.vec3, device=device)
        ref.body_ang_vel = wp.zeros(shape, dtype=wp.vec3, device=device)
    assert ref.states.device == wp.get_device(device)
    return ref


def _torch_rotmat(quat: torch.Tensor) -> torch.Tensor:
    from imitationlab.envs.isaaclab.task_model.g1_kinematics import quat_wxyz_to_matrix

    return quat_wxyz_to_matrix(quat)


def make_chain(kin, body_names, device) -> G1Chain:
    """Flatten ``G1Kinematics`` into the paths of ``body_names``."""
    paths = []
    for name in body_names:
        link, path = kin.link_index(name), []
        while link != 0:
            path.append(link - 1)
            link = kin._parent_index[link - 1]
        paths.append(path[::-1])
    width = max(max(len(p) for p in paths), 1)
    chain = G1Chain()
    device = str(device)

    def array(value, dtype):
        return wp.array(value, dtype=dtype, device=device)

    chain.origin_pos = array(kin.origin_pos.cpu().numpy(), wp.vec3)
    chain.origin_rot = array(kin.origin_rot.cpu().numpy(), wp.mat33)
    chain.axis = array(kin.axes.cpu().numpy(), wp.vec3)
    chain.joint = array(kin._qpos_index, wp.int32)
    chain.path = array([p + [0] * (width - len(p)) for p in paths], wp.int32)
    chain.depth = array([len(p) for p in paths], wp.int32)
    return chain


# -- row helpers ---------------------------------------------------------------


@wp.func
def _vec3(row: wp.array(dtype=wp.float32), col: int) -> wp.vec3:
    return wp.vec3(row[col], row[col + 1], row[col + 2])


@wp.func
def _quat(row: wp.array(dtype=wp.float32)) -> wp.vec4:
    return wp.vec4(row[3], row[4], row[5], row[6])


@wp.func
def _put3(out: wp.array(dtype=wp.float32), col: int, v: wp.vec3):
    out[col] = v[0]
    out[col + 1] = v[1]
    out[col + 2] = v[2]


@wp.func
def _put_rot6d(out: wp.array(dtype=wp.float32), col: int, r: wp.mat33):
    six = rotmat_to_rot6d(r)
    for i in range(6):
        out[col + i] = six[i]


@wp.func
def _copy(src: wp.array(dtype=wp.float32), dst: wp.array(dtype=wp.float32)):
    for i in range(dst.shape[0]):
        dst[i] = src[i]


@wp.func
def reference_row(ref: G1Reference, rank: int, frame: int) -> int:
    """Bank row of a clip frame, clamped to the clip."""
    return ref.start[rank] + wp.clamp(frame, 0, ref.length[rank] - 1)


@wp.func
def _heading(r: wp.mat33) -> wp.mat33:
    x = r[0, 0]
    y = r[1, 0]
    norm = wp.sqrt(x * x + y * y + 1.0e-9)
    c = x / norm
    s = y / norm
    return wp.mat33(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0)


@wp.func
def _rotation_error_sq(a: wp.mat33, b: wp.mat33) -> wp.float32:
    cosine = (wp.ddot(a, b) - 1.0) / 2.0
    angle = wp.acos(wp.clamp(cosine, -1.0 + 1.0e-6, 1.0 - 1.0e-6))
    return angle * angle


@wp.func
def _xyzw_rotmat(q: wp.quatf) -> wp.mat33:
    return quat_wxyz_to_rotmat(wp.vec4(q[3], q[0], q[1], q[2]))


# -- action --------------------------------------------------------------------


@wp.func
def g1_action_target(
    world: int,
    action: wp.array2d(dtype=wp.float32),
    joint_ids: wp.array(dtype=wp.int32),
    default_q: wp.array(dtype=wp.float32),
    joint_offset: wp.array2d(dtype=wp.float32),
    action_scale: wp.array(dtype=wp.float32),
    target: wp.array2d(dtype=wp.float32),
):
    """Joint position targets; ``joint_offset`` is ``context[:, 1:30]``."""
    for j in range(joint_ids.shape[0]):
        target[world, joint_ids[j]] = (
            default_q[j] + joint_offset[world, j] + action_scale[j] * action[world, j]
        )


@wp.kernel
def g1_action_target_kernel(
    action: wp.array2d(dtype=wp.float32),
    joint_ids: wp.array(dtype=wp.int32),
    default_q: wp.array(dtype=wp.float32),
    joint_offset: wp.array2d(dtype=wp.float32),
    action_scale: wp.array(dtype=wp.float32),
    target: wp.array2d(dtype=wp.float32),
):
    g1_action_target(
        wp.tid(), action, joint_ids, default_q, joint_offset, action_scale, target
    )


# -- live state ----------------------------------------------------------------


@wp.kernel
def g1_root_link_velocity_kernel(
    root_link_pose_w: wp.array(dtype=wp.transformf),
    root_com_vel_w: wp.array(dtype=wp.spatial_vectorf),
    body_com_pos_b: wp.array2d(dtype=wp.vec3),
    lin_vel: wp.array(dtype=wp.vec3),
    ang_vel: wp.array(dtype=wp.vec3),
):
    """Link-origin velocity of the root (body 0) from the MDP2 COM field."""
    w = wp.tid()
    rotation = _xyzw_rotmat(wp.transform_get_rotation(root_link_pose_w[w]))
    omega = wp.spatial_bottom(root_com_vel_w[w])
    ang_vel[w] = omega
    lin_vel[w] = com_to_link_lin_vel(
        wp.spatial_top(root_com_vel_w[w]), omega, rotation, body_com_pos_b[w, 0]
    )


@wp.kernel
def g1_body_link_velocity_kernel(
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_com_vel_w: wp.array2d(dtype=wp.spatial_vectorf),
    body_com_pos_b: wp.array2d(dtype=wp.vec3),
    lin_vel: wp.array2d(dtype=wp.vec3),
    ang_vel: wp.array2d(dtype=wp.vec3),
):
    """Link-origin velocities of all bodies from the MDP2 COM field; dim (W, B)."""
    w, b = wp.tid()
    rotation = _xyzw_rotmat(wp.transform_get_rotation(body_link_pose_w[w, b]))
    omega = wp.spatial_bottom(body_com_vel_w[w, b])
    ang_vel[w, b] = omega
    lin_vel[w, b] = com_to_link_lin_vel(
        wp.spatial_top(body_com_vel_w[w, b]), omega, rotation, body_com_pos_b[w, b]
    )


@wp.kernel
def g1_extract_live_state_kernel(
    root_link_pose_w: wp.array(dtype=wp.transformf),
    root_link_lin_vel_w: wp.array(dtype=wp.vec3),
    root_link_ang_vel_w: wp.array(dtype=wp.vec3),
    joint_pos: wp.array2d(dtype=wp.float32),
    joint_vel: wp.array2d(dtype=wp.float32),
    env_origins: wp.array(dtype=wp.vec3),
    joint_ids: wp.array(dtype=wp.int32),
    state: wp.array2d(dtype=wp.float32),
):
    w = wp.tid()
    out = state[w]
    pose = root_link_pose_w[w]
    q = wp.transform_get_rotation(pose)
    _put3(out, 0, wp.transform_get_translation(pose) - env_origins[w])
    out[3] = q[3]
    out[4] = q[0]
    out[5] = q[1]
    out[6] = q[2]
    _put3(out, 7, root_link_lin_vel_w[w])
    _put3(out, 10, root_link_ang_vel_w[w])
    for j in range(joint_ids.shape[0]):
        out[13 + j] = joint_pos[w, joint_ids[j]]
        out[42 + j] = joint_vel[w, joint_ids[j]]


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
def g1_proprio_and_shift_rings_kernel(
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
    for t in range(9):
        _copy(states[w, t + 1], states[w, t])
        _copy(actions[w, t + 1], actions[w, t])
        _copy(proprio[w, t + 1], proprio[w, t])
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
    offset_enabled: wp.bool,
    obs_noise_enabled: wp.bool,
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
    previous_action: wp.array2d(dtype=wp.float32),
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
    if offset_enabled:
        offset_key = rng_key(seed, STREAM_OFFSET, w, episode)
        for j in range(29):
            context[w, 1 + j] = -0.01 + 0.02 * uniform_f32(offset_key, j)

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
        previous_action[w, j] = 0.0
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


# -- reference bodies ----------------------------------------------------------


@wp.func
def _axis_rotation(a: wp.vec3, angle: wp.float32) -> wp.mat33:
    c = wp.cos(angle)
    s = wp.sin(angle)
    t = 1.0 - c
    return wp.mat33(
        t * a[0] * a[0] + c, t * a[0] * a[1] - s * a[2], t * a[0] * a[2] + s * a[1],
        t * a[0] * a[1] + s * a[2], t * a[1] * a[1] + c, t * a[1] * a[2] - s * a[0],
        t * a[0] * a[2] - s * a[1], t * a[1] * a[2] + s * a[0], t * a[2] * a[2] + c,
    )  # fmt: skip


@wp.func
def _body_position(
    chain: G1Chain,
    body: int,
    root_pos: wp.vec3,
    root_rot: wp.mat33,
    state: wp.array(dtype=wp.float32),
) -> wp.vec3:
    """Forward kinematics of one tracked body's link origin."""
    p = root_pos
    r = root_rot
    for d in range(chain.depth[body]):
        k = chain.path[body, d]
        p = p + r * chain.origin_pos[k]
        r = r * chain.origin_rot[k]
        j = chain.joint[k]
        if j >= 0:
            r = r * _axis_rotation(chain.axis[k], state[13 + j])
    return p


@wp.func
def _reference_body(ref: G1Reference, row: int, body: int):
    """Position, rotation and twist of one reference body at a bank row."""
    p = wp.vec3(0.0, 0.0, 0.0)
    r = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    v = wp.vec3(0.0, 0.0, 0.0)
    w = wp.vec3(0.0, 0.0, 0.0)
    if ref.has_bodies:
        p = ref.body_pos[row, body]
        r = ref.body_rot[row, body]
        v = ref.body_lin_vel[row, body]
        w = ref.body_ang_vel[row, body]
    else:
        s = ref.states[row]
        p = _vec3(s, 0)
        r = quat_wxyz_to_rotmat(_quat(s))
        v = _vec3(s, 7)
        w = _vec3(s, 10)
        for d in range(ref.chain.depth[body]):
            k = ref.chain.path[body, d]
            step = r * ref.chain.origin_pos[k]
            v = v + wp.cross(w, step)
            p = p + step
            r = r * ref.chain.origin_rot[k]
            j = ref.chain.joint[k]
            if j >= 0:
                axis = ref.chain.axis[k]
                w = w + (r * axis) * s[42 + j]
                r = r * _axis_rotation(axis, s[13 + j])
    return p, r, v, w


@wp.func
def _reference_body_position(ref: G1Reference, row: int, body: int) -> wp.vec3:
    if ref.has_bodies:
        return ref.body_pos[row, body]
    s = ref.states[row]
    return _body_position(
        ref.chain, body, _vec3(s, 0), quat_wxyz_to_rotmat(_quat(s)), s
    )


# -- reward, metrics, termination ----------------------------------------------


@wp.kernel
def g1_reward_and_metrics_kernel(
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
    kernel_scale: wp.float32,
    heading_velocity: wp.bool,
    previous_action: wp.array2d(dtype=wp.float32),
    reward_parts: wp.array2d(dtype=wp.float32),
    reward: wp.array(dtype=wp.float32),
    metrics: wp.array2d(dtype=wp.float32),
):
    """The eight reward terms and the tracking metrics of one step.

    ``reward_parts`` are dt-scaled, as ``G1MDP.reward`` returns them. ``reward``
    is their sum divided by ``CONTROL_DT``, so that an MDP2 reward of weight one
    yields the sum. ``previous_action`` advances to ``action``.
    """
    w = wp.tid()
    s = state[w]
    row = reference_row(ref, int(rank[w]), int(frame[w]))
    r = ref.states[row]
    p = _vec3(s, 0)
    rotation = quat_wxyz_to_rotmat(_quat(s))
    ref_p = _vec3(r, 0)
    ref_rotation = quat_wxyz_to_rotmat(_quat(r))
    delta = _heading(rotation * wp.transpose(ref_rotation))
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
        ori_error += _rotation_error_sq(delta * ref_br, br)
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
        previous_action[w, j] = action[w, j]

    k = kernel_scale
    reward_parts[w, 0] = (
        wp.exp(-(pos_error / count) / ((0.3 * k) * (0.3 * k)))
        * _W_BODY_POS
        * CONTROL_DT
    )
    reward_parts[w, 1] = (
        wp.exp(-(ori_error / count) / ((0.4 * k) * (0.4 * k)))
        * _W_BODY_ORI
        * CONTROL_DT
    )
    reward_parts[w, 2] = (
        wp.exp(-(lin_error / count) / (k * k)) * _W_BODY_LIN * CONTROL_DT
    )
    reward_parts[w, 3] = (
        wp.exp(-(ang_error / count) / ((3.14 * k) * (3.14 * k)))
        * _W_BODY_ANG
        * CONTROL_DT
    )
    reward_parts[w, 4] = (
        wp.exp(-wp.length_sq(ref_p - p) / ((0.3 * k) * (0.3 * k)))
        * _W_ROOT_POS
        * CONTROL_DT
    )
    reward_parts[w, 5] = (
        wp.exp(-_rotation_error_sq(ref_rotation, rotation) / ((0.4 * k) * (0.4 * k)))
        * _W_ROOT_ORI
        * CONTROL_DT
    )
    reward_parts[w, 6] = action_rate * _W_ACTION * CONTROL_DT
    reward_parts[w, 7] = limit * _W_LIMIT * CONTROL_DT
    total = wp.float32(0.0)
    for i in range(8):
        total += reward_parts[w, i]
    reward[w] = total / CONTROL_DT

    metrics[w, 0] = local_error / count * 1000.0
    metrics[w, 1] = global_error / count * 1000.0
    metrics[w, 2] = wp.length(ref_p - p)
    metrics[w, 3] = wp.sqrt(_rotation_error_sq(ref_rotation, rotation))


@wp.func
def g1_tracking_failed(
    world: int,
    state: wp.array2d(dtype=wp.float32),
    rank: wp.array(dtype=wp.float32),
    frame: wp.array(dtype=wp.float32),
    ref_states: wp.array2d(dtype=wp.float32),
    clip_starts: wp.array(dtype=wp.int32),
    clip_lengths: wp.array(dtype=wp.int32),
) -> wp.bool:
    """``G1MDP.termination(hard=True)``."""
    clip = int(rank[world])
    row = clip_starts[clip] + wp.clamp(int(frame[world]), 0, clip_lengths[clip] - 1)
    live = state[world]
    ez = wp.abs(ref_states[row, 2] - live[2])
    er = wp.abs(
        quat_wxyz_to_rotmat(_quat(ref_states[row]))[2, 2]
        - quat_wxyz_to_rotmat(_quat(live))[2, 2]
    )
    return ez > 0.25 or er > 0.8


@wp.kernel
def g1_tracking_failed_kernel(
    state: wp.array2d(dtype=wp.float32),
    rank: wp.array(dtype=wp.float32),
    frame: wp.array(dtype=wp.float32),
    ref_states: wp.array2d(dtype=wp.float32),
    clip_starts: wp.array(dtype=wp.int32),
    clip_lengths: wp.array(dtype=wp.int32),
    failed: wp.array(dtype=wp.bool),
):
    w = wp.tid()
    failed[w] = g1_tracking_failed(
        w, state, rank, frame, ref_states, clip_starts, clip_lengths
    )


# -- critic features and goal --------------------------------------------------


@wp.func
def _write_critic_features(
    out: wp.array(dtype=wp.float32),
    state: wp.array(dtype=wp.float32),
    context: wp.array(dtype=wp.float32),
    ref: G1Reference,
    row: int,
    chain: G1Chain,
):
    r = ref.states[row]
    p = _vec3(state, 0)
    rotation = quat_wxyz_to_rotmat(_quat(state))
    inverse = wp.transpose(rotation)
    ref_p = _vec3(r, 0)
    ref_rotation = quat_wxyz_to_rotmat(_quat(r))
    ht = wp.transpose(_heading(rotation))
    out[0] = state[2]
    _put_rot6d(out, 1, ht * rotation)
    _put3(out, 7, inverse * _vec3(state, 7))
    _put3(out, 10, inverse * _vec3(state, 10))
    for j in range(29):
        out[13 + j] = state[13 + j]
        out[42 + j] = state[42 + j]
        out[71 + j] = r[13 + j] - state[13 + j]
    delta = _heading(rotation * wp.transpose(ref_rotation))
    anchor = wp.vec3(p[0], p[1], ref_p[2])
    for b in range(chain.depth.shape[0]):
        target = anchor + delta * (_reference_body_position(ref, row, b) - ref_p)
        _put3(
            out,
            100 + 3 * b,
            ht * (target - _body_position(chain, b, p, rotation, state)),
        )
    _put3(out, 142, ht * (ref_p - p))
    _put_rot6d(out, 145, inverse * ref_rotation)
    out[151] = (context[0] - 0.75) / 0.45
    for j in range(29):
        out[152 + j] = context[1 + j] / 0.01
    for i in range(3):
        out[181 + i] = context[30 + i] / 0.05


@wp.func
def _write_goal_frame(
    out: wp.array(dtype=wp.float32),
    col: int,
    ref: G1Reference,
    rank: int,
    frame: int,
    h: int,
):
    """Frame ``frame + h + 1`` of ``G1ReferenceLibrary.goal``, clamped to the clip.

    Velocities are zero past the clip's end.
    """
    current = ref.states[reference_row(ref, rank, frame)]
    future = frame + h + 1
    s = ref.states[reference_row(ref, rank, future)]
    rotation = quat_wxyz_to_rotmat(_quat(s))
    ht = wp.transpose(_heading(quat_wxyz_to_rotmat(_quat(current))))
    valid = future <= ref.length[rank] - 1
    _put3(out, col, ht * (_vec3(s, 0) - _vec3(current, 0)))
    _put_rot6d(out, col + 3, ht * rotation)
    lin = wp.vec3(0.0, 0.0, 0.0)
    ang = wp.vec3(0.0, 0.0, 0.0)
    if valid:
        inverse = wp.transpose(rotation)
        lin = inverse * _vec3(s, 7)
        ang = inverse * _vec3(s, 10)
    _put3(out, col + 9, lin)
    _put3(out, col + 12, ang)
    for j in range(29):
        out[col + 15 + j] = s[13 + j]
        out[col + 44 + j] = wp.where(valid, s[42 + j] * 0.1, 0.0)


@wp.kernel
def g1_critic_features_kernel(
    state: wp.array2d(dtype=wp.float32),
    context: wp.array2d(dtype=wp.float32),
    rank: wp.array(dtype=wp.float32),
    frame: wp.array(dtype=wp.float32),
    ref: G1Reference,
    chain: G1Chain,
    out: wp.array2d(dtype=wp.float32),
):
    """(W, 184)."""
    w = wp.tid()
    row = reference_row(ref, int(rank[w]), int(frame[w]))
    _write_critic_features(out[w], state[w], context[w], ref, row, chain)


@wp.kernel
def g1_goal_kernel(
    rank: wp.array(dtype=wp.float32),
    frame: wp.array(dtype=wp.float32),
    ref: G1Reference,
    out: wp.array2d(dtype=wp.float32),
):
    """(W, 730); dim (W, 10)."""
    w, h = wp.tid()
    _write_goal_frame(out[w], h * 73, ref, int(rank[w]), int(frame[w]), h)


# -- observation packing -------------------------------------------------------


@wp.kernel
def g1_policy_explicit_kernel(
    proprio: wp.array3d(dtype=wp.float32),
    rank: wp.array(dtype=wp.float32),
    frame: wp.array(dtype=wp.float32),
    ref: G1Reference,
    out: wp.array2d(dtype=wp.float32),
):
    """(W, 1720) = proprio history then goal; dim (W, 10)."""
    w, h = wp.tid()
    for i in range(99):
        out[w, h * 99 + i] = proprio[w, h, i]
    _write_goal_frame(out[w], 990 + h * 73, ref, int(rank[w]), int(frame[w]), h)


@wp.kernel
def g1_critic_explicit_kernel(
    state: wp.array2d(dtype=wp.float32),
    context: wp.array2d(dtype=wp.float32),
    rank: wp.array(dtype=wp.float32),
    frame: wp.array(dtype=wp.float32),
    ref: G1Reference,
    chain: G1Chain,
    out: wp.array2d(dtype=wp.float32),
):
    """(W, 914) = critic features then goal; dim (W, 10)."""
    w, h = wp.tid()
    clip = int(rank[w])
    current = int(frame[w])
    if h == 0:
        row = reference_row(ref, clip, current)
        _write_critic_features(out[w], state[w], context[w], ref, row, chain)
    _write_goal_frame(out[w], 184 + h * 73, ref, clip, current, h)


@wp.kernel
def g1_policy_latent_kernel(
    proprio: wp.array3d(dtype=wp.float32),
    command: wp.array2d(dtype=wp.float32),
    out: wp.array2d(dtype=wp.float32),
):
    """(W, 990 + D) = proprio history then command; dim (W, 990 + D)."""
    w, i = wp.tid()
    if i < 990:
        out[w, i] = proprio[w, i // 99, i % 99]
    else:
        out[w, i] = command[w, i - 990]


@wp.kernel
def g1_critic_latent_kernel(
    state: wp.array2d(dtype=wp.float32),
    context: wp.array2d(dtype=wp.float32),
    rank: wp.array(dtype=wp.float32),
    frame: wp.array(dtype=wp.float32),
    ref: G1Reference,
    chain: G1Chain,
    command: wp.array2d(dtype=wp.float32),
    out: wp.array2d(dtype=wp.float32),
):
    """(W, 184 + D) = critic features then command; dim W."""
    w = wp.tid()
    row = reference_row(ref, int(rank[w]), int(frame[w]))
    _write_critic_features(out[w], state[w], context[w], ref, row, chain)
    for i in range(command.shape[1]):
        out[w, 184 + i] = command[w, i]


@wp.kernel
def g1_state_obs_kernel(
    states: wp.array3d(dtype=wp.float32),
    actions: wp.array3d(dtype=wp.float32),
    proprio: wp.array3d(dtype=wp.float32),
    rank: wp.array(dtype=wp.float32),
    frame: wp.array(dtype=wp.float32),
    episode_length: wp.array(dtype=wp.int32),
    context: wp.array2d(dtype=wp.float32),
    root_state: wp.array2d(dtype=wp.float32),
    joint_state: wp.array2d(dtype=wp.float32),
    last_action: wp.array2d(dtype=wp.float32),
    reference_cursor: wp.array2d(dtype=wp.float32),
    sim_context: wp.array2d(dtype=wp.float32),
    push_flag: wp.array2d(dtype=wp.float32),
    proprio_history: wp.array2d(dtype=wp.float32),
):
    """The seven ``state`` observations; dim (W, 10)."""
    w, t = wp.tid()
    for i in range(13):
        root_state[w, t * 13 + i] = states[w, t, i]
    for i in range(58):
        joint_state[w, t * 58 + i] = states[w, t, 13 + i]
    for i in range(29):
        last_action[w, t * 29 + i] = actions[w, t, i]
    for i in range(99):
        proprio_history[w, t * 99 + i] = proprio[w, t, i]
    if t == 0:
        reference_cursor[w, 0] = rank[w]
        reference_cursor[w, 1] = frame[w]
        reference_cursor[w, 2] = float(episode_length[w])
        for i in range(sim_context.shape[1]):
            sim_context[w, i] = context[w, i]
        push_flag[w, 0] = 0.0


assert (STATE_DIM, PROPRIO_DIM, GOAL_FRAME_DIM, CONTEXT_DIM) == (71, 99, 73, 33)
assert len(REWARD_NAMES) == 8

__all__ = [
    "CRITIC_EXPLICIT_DIM",
    "CRITIC_FEATURE_DIM",
    "GOAL_DIM",
    "METRIC_NAMES",
    "POLICY_EXPLICIT_DIM",
    "REWARD_NAMES",
    "G1Chain",
    "G1Reference",
    "g1_action_target",
    "g1_action_target_kernel",
    "g1_body_link_velocity_kernel",
    "g1_critic_explicit_kernel",
    "g1_critic_features_kernel",
    "g1_critic_latent_kernel",
    "g1_extract_live_state_kernel",
    "g1_goal_kernel",
    "g1_masked_reset_kernel",
    "g1_policy_explicit_kernel",
    "g1_policy_latent_kernel",
    "g1_proprio_and_shift_rings_kernel",
    "g1_reward_and_metrics_kernel",
    "g1_root_link_velocity_kernel",
    "g1_state_obs_kernel",
    "g1_tracking_failed",
    "g1_tracking_failed_kernel",
    "make_chain",
    "make_reference",
    "reference_row",
]
