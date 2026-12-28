"""Reference tables, live state and forward kinematics of the tracked bodies, in Warp.

Every formula follows ``task_model.g1_math`` (``G1MDP``, ``G1ReferenceLibrary``).
Canonical joint order is ``G1_ISAACLAB_JOINT_NAMES``; ``joint_ids`` maps it to
the solver's order and ``body_ids`` maps ``G1_TRACKED_BODY_NAMES`` likewise.
Positions in states are relative to the environment origin. ``rank`` and
``frame`` are ``float32`` arrays holding exact integers.

The kernels are launched by the caller.
"""

from __future__ import annotations

import torch
import warp as wp

from imitationlab.envs.isaaclab.task_model.g1_math import (
    CONTEXT_DIM,
    GOAL_FRAME_DIM,
    PROPRIO_DIM,
    STATE_DIM,
    TABLE_CHUNK,
)

from ...common.warp import com_to_link_lin_vel, quat_wxyz_to_rotmat, rotmat_to_rot6d

NUM_JOINTS = 29
NUM_BODIES = 14
HISTORY = 10
GOAL_FRAMES = 10
PROPRIO_HISTORY_DIM = HISTORY * PROPRIO_DIM  # 990
GOAL_DIM = GOAL_FRAMES * GOAL_FRAME_DIM  # 730
CRITIC_FEATURE_DIM = 184
POLICY_EXPLICIT_DIM = PROPRIO_HISTORY_DIM + GOAL_DIM  # 1720
CRITIC_EXPLICIT_DIM = CRITIC_FEATURE_DIM + GOAL_DIM  # 914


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


def make_reference(library, *, body_table: bool = True, window=None) -> G1Reference:
    """Build the device tables of a ``G1ReferenceLibrary``, without changing it.

    The body table takes 252 floats per row. With ``body_table=False`` none is
    built, and the rows are read where the library holds them (GPU, host-mapped
    or managed memory).
    """
    device = str(library.device)
    states = library.states.contiguous() if window is None else window.fields["states"]
    start = library.start if window is None else window.offset
    length = library.length if window is None else window.length
    ref = G1Reference()
    ref.states = wp.from_torch(states, dtype=wp.float32)
    ref.start = wp.from_torch(start.int().contiguous(), dtype=wp.int32)
    ref.length = wp.from_torch(length.int().contiguous(), dtype=wp.int32)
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
def _xyzw_rotmat(q: wp.quatf) -> wp.mat33:
    return quat_wxyz_to_rotmat(wp.vec4(q[3], q[0], q[1], q[2]))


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


__all__ = [
    "CRITIC_EXPLICIT_DIM",
    "CRITIC_FEATURE_DIM",
    "GOAL_DIM",
    "POLICY_EXPLICIT_DIM",
    "G1Chain",
    "G1Reference",
    "g1_body_link_velocity_kernel",
    "g1_extract_live_state_kernel",
    "g1_root_link_velocity_kernel",
    "make_chain",
    "make_reference",
    "reference_row",
]
assert (STATE_DIM, PROPRIO_DIM, GOAL_FRAME_DIM, CONTEXT_DIM) == (71, 99, 73, 33)


def init_live(ctx):
    pose = ctx.inputs["pose"]
    ctx.cache.update(
        state=pose.new_empty((len(pose), STATE_DIM)),
        root_lin=pose.new_empty((len(pose), 3)),
        root_ang=pose.new_empty((len(pose), 3)),
    )


def live(pose, com_vel, q, qd, origins, cache):
    """Convert root velocity at the solver COM to velocity at the link origin."""
    v = wp.from_torch
    w = cache["calibration"]
    lin, ang = v(cache["root_lin"], wp.vec3), v(cache["root_ang"], wp.vec3)
    root = v(pose, wp.transformf)
    wp.launch(
        g1_root_link_velocity_kernel,
        dim=len(q),
        device=str(q.device),
        inputs=[root, v(com_vel, wp.spatial_vectorf), w["com_pos_b"], lin, ang],
    )
    wp.launch(
        g1_extract_live_state_kernel,
        dim=len(q),
        device=str(q.device),
        inputs=[
            root,
            lin,
            ang,
            v(q),
            v(qd),
            v(origins, wp.vec3),
            w["joint_ids"],
            v(cache["state"]),
        ],
    )
    return cache["state"]


def body_velocity(pose, com_vel, cache):
    v = wp.from_torch
    lin, ang = cache["body_lin"], cache["body_ang"]
    wp.launch(
        g1_body_link_velocity_kernel,
        dim=pose.shape[:2],
        device=str(pose.device),
        inputs=[
            v(pose, wp.transformf),
            v(com_vel, wp.spatial_vectorf),
            cache["calibration"]["com_pos_b"],
            v(lin, wp.vec3),
            v(ang, wp.vec3),
        ],
    )
    return lin, ang
