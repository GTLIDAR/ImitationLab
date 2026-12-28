"""Observation groups and feature order of the G1 tracking checkpoints.

The kernels pack the explicit or encoded command features.
"""

from __future__ import annotations


import torch
import warp as wp

from ...common.warp import quat_wxyz_to_rotmat
from .frames import heading
from .kinematics import (
    CRITIC_FEATURE_DIM,
    GOAL_FRAME_DIM,
    HISTORY,
    NUM_JOINTS,
    PROPRIO_DIM,
    PROPRIO_HISTORY_DIM,
    G1Chain,
    G1Reference,
    _body_position,
    _put3,
    _put_rot6d,
    _quat,
    _reference_body_position,
    _vec3,
    reference_row,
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
    ht = wp.transpose(heading(rotation))
    out[0] = state[2]
    _put_rot6d(out, 1, ht * rotation)
    _put3(out, 7, inverse * _vec3(state, 7))
    _put3(out, 10, inverse * _vec3(state, 10))
    for j in range(NUM_JOINTS):
        out[13 + j] = state[13 + j]
        out[42 + j] = state[42 + j]
        out[71 + j] = r[13 + j] - state[13 + j]
    delta = heading(rotation * wp.transpose(ref_rotation))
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
    for j in range(NUM_JOINTS):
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
    ht = wp.transpose(heading(quat_wxyz_to_rotmat(_quat(current))))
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
    for j in range(NUM_JOINTS):
        out[col + 15 + j] = s[13 + j]
        out[col + 44 + j] = wp.where(valid, s[42 + j] * 0.1, 0.0)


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
    for i in range(PROPRIO_DIM):
        out[w, h * PROPRIO_DIM + i] = proprio[w, h, i]
    _write_goal_frame(
        out[w],
        PROPRIO_HISTORY_DIM + h * GOAL_FRAME_DIM,
        ref,
        int(rank[w]),
        int(frame[w]),
        h,
    )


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
    _write_goal_frame(
        out[w], CRITIC_FEATURE_DIM + h * GOAL_FRAME_DIM, ref, clip, current, h
    )


@wp.kernel
def g1_policy_latent_kernel(
    proprio: wp.array3d(dtype=wp.float32),
    command: wp.array2d(dtype=wp.float32),
    out: wp.array2d(dtype=wp.float32),
):
    """Append the encoded command to the flattened proprioceptive history."""
    w, i = wp.tid()
    if i < PROPRIO_HISTORY_DIM:
        out[w, i] = proprio[w, i // PROPRIO_DIM, i % PROPRIO_DIM]
    else:
        out[w, i] = command[w, i - PROPRIO_HISTORY_DIM]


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
    """Append the encoded command to the current critic features."""
    w = wp.tid()
    row = reference_row(ref, int(rank[w]), int(frame[w]))
    _write_critic_features(out[w], state[w], context[w], ref, row, chain)
    for i in range(command.shape[1]):
        out[w, CRITIC_FEATURE_DIM + i] = command[w, i]


def read_history(history, start, columns):
    return history.narrow(-1, start, columns).flatten(1)


@wp.func
def read_history_wp(
    world: int,
    element: int,
    history: wp.array3d(dtype=wp.float32),
    start: int,
    columns: int,
) -> float:
    return history[world, element // columns, start + element % columns]


def cursor(reference, frame, length):
    return torch.stack((reference[:, 0], frame, length), dim=-1)


def context_value(context):
    return context


def init_features(ctx, width):
    ctx.cache["out"] = ctx.inputs["frame"].new_empty((ctx.num_worlds, width))


def _latent(cache, live, rank, frame):
    # Only live, world-ordered observations may use the windowed rows.
    task = cache["task"]
    windowed = cache["reference"].window is not None
    if windowed:
        task.library.env_window_activate(True)
    try:
        return task.goal(live, rank.long(), frame.long()).float().contiguous()
    finally:
        if windowed:
            task.library.env_window_activate(False)


def policy_features(live, proprio, reference, frame, cache):
    ref, out = cache["reference"], cache["out"]
    rank = reference[:, 0]
    v = wp.from_torch
    if cache["latent"]:
        goal = _latent(cache, live, rank, frame)
        wp.launch(
            g1_policy_latent_kernel,
            dim=out.shape,
            device=str(out.device),
            inputs=[v(proprio), v(goal), v(out)],
        )
    else:
        wp.launch(
            g1_policy_explicit_kernel,
            dim=(len(out), HISTORY),
            device=str(out.device),
            inputs=[
                v(proprio),
                v(ref.table_indices(rank)),
                v(frame),
                ref.table,
                v(out),
            ],
        )
    return out


def critic_features(live, context, reference, frame, cache):
    ref, out = cache["reference"], cache["out"]
    rank = reference[:, 0]
    v = wp.from_torch
    head = [
        v(live),
        v(context),
        v(ref.table_indices(rank)),
        v(frame),
        ref.table,
        ref.table.chain,
    ]
    if cache["latent"]:
        goal = _latent(cache, live, rank, frame)
        wp.launch(
            g1_critic_latent_kernel,
            dim=len(out),
            device=str(out.device),
            inputs=[*head, v(goal), v(out)],
        )
    else:
        wp.launch(
            g1_critic_explicit_kernel,
            dim=(len(out), HISTORY),
            device=str(out.device),
            inputs=[*head, v(out)],
        )
    return out
