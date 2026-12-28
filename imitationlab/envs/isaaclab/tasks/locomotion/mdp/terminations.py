"""When the robot has lost the reference: root height or tilt is too far off."""

import warp as wp

from ...common.warp import quat_wxyz_to_rotmat
from .kinematics import _quat


@wp.func
def _tracking_result(
    world: int,
    state: wp.array2d(dtype=wp.float32),
    rank: wp.array(dtype=wp.float32),
    frame: wp.array(dtype=wp.float32),
    ref_states: wp.array2d(dtype=wp.float32),
    clip_starts: wp.array(dtype=wp.int32),
    clip_lengths: wp.array(dtype=wp.int32),
):
    clip = int(rank[world])
    row = clip_starts[clip] + wp.clamp(int(frame[world]), 0, clip_lengths[clip] - 1)
    live = state[world]
    ez = wp.abs(ref_states[row, 2] - live[2])
    target = _quat(ref_states[row])
    current = _quat(live)
    er = wp.abs(quat_wxyz_to_rotmat(target)[2, 2] - quat_wxyz_to_rotmat(current)[2, 2])
    failed = ez > 0.25 or er > 0.8
    # A floating-point max can hide NaN in one of its operands.
    risk = wp.max(ez / 0.25, er / 0.8)
    if (
        wp.isnan(ez)
        or wp.isnan(er)
        or not wp.isfinite(target)
        or not wp.isfinite(current)
    ):
        risk = wp.float32(wp.nan)
    return failed, risk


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
    failed, _ = _tracking_result(
        world, state, rank, frame, ref_states, clip_starts, clip_lengths
    )
    return failed


@wp.kernel
def g1_tracking_failed_kernel(
    state: wp.array2d(dtype=wp.float32),
    rank: wp.array(dtype=wp.float32),
    frame: wp.array(dtype=wp.float32),
    ref_states: wp.array2d(dtype=wp.float32),
    clip_starts: wp.array(dtype=wp.int32),
    clip_lengths: wp.array(dtype=wp.int32),
    failed: wp.array(dtype=wp.bool),
    risk: wp.array(dtype=wp.float32),
):
    w = wp.tid()
    lost, score = _tracking_result(
        w, state, rank, frame, ref_states, clip_starts, clip_lengths
    )
    failed[w] = lost
    if risk.shape[0] > 0:
        risk[w] = score


def time_out(length, limit, enabled):
    return (length >= limit) & enabled


def reference_finished(reference, frame, cache, enabled):
    last = cache["reference"].length[reference[:, 0].long()] - 1
    return (frame.long() >= last) & enabled


def tracking_failed(live, reference, frame, cache, enabled):
    ref = cache["reference"]
    failed = cache["failed"]
    v = wp.from_torch
    wp.launch(
        g1_tracking_failed_kernel,
        dim=len(frame),
        device=str(frame.device),
        inputs=[
            v(live),
            v(ref.table_indices(reference[:, 0])),
            v(frame),
            ref.table.states,
            ref.table.start,
            ref.table.length,
            v(failed),
            cache["risk"],
        ],
    )
    return failed & enabled
