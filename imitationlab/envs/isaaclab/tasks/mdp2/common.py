"""Reference timing and Warp primitives shared by native MDP2 tracking tasks.

State quaternions are ``(w, x, y, z)`` in a ``wp.vec4``; simulator poses are
``wp.transformf`` with ``(x, y, z, w)`` quaternions. Frames, clip ranks and
start frames are stored as ``float32`` holding exact integers below ``2**24``.
"""

from __future__ import annotations

import torch
import warp as wp
from isaaclab_experimental import mdp2

_MAX_FRAME = 2**24
Vec6 = wp.types.vector(length=6, dtype=wp.float32)


# -- array params in configs ---------------------------------------------------


class _ConfigArray(wp.array):
    """A ``wp.array`` that ``dump_yaml`` can write: its values, or its shape if large."""

    @property
    def __dict__(self):
        if self.size > 64:
            return {"shape": list(self.shape), "dtype": self.dtype.__name__}
        return {"values": self.numpy().tolist()}


def serializable(array: wp.array) -> wp.array:
    """Make ``array``, used as a term param, safe to serialize. Returns it.

    ``dump_yaml`` walks into a plain ``wp.array`` and fails on its pointers.
    """
    array.__class__ = _ConfigArray
    return array


# -- single-clip clock ---------------------------------------------------------


def _reset_reference(mask, command, start: int):
    command.masked_fill_(mask, float(start))


def _frame(start, length, last: int):
    # MDP2 increments length before scoring and resets it before the next observation.
    return (start.int() + length).clamp_max(last).float()


def reference_clock(last_frame: int, start_frame: int = 0):
    """Return task commands and quantities for one clip, with inclusive frame bounds.

    Only the reset offset lives in a float32 command. MDP2 owns the integer
    step counter. Both the score and final observation read the post-action
    frame, even when another world in the batch is resetting.
    """
    if not 0 <= start_frame < last_frame <= _MAX_FRAME:
        raise ValueError("Expected 0 <= start_frame < last_frame <= 2**24")
    commands = {
        "reference": mdp2.Command(
            mdp2.Term(torch=_reset_reference), params={"start": start_frame}
        )
    }
    quantities = {
        "frame": mdp2.Quantity(
            mdp2.Term(torch=_frame),
            inputs={"start": mdp2.commands.reference, "length": mdp2.episode_length},
            params={"last": last_frame},
        )
    }
    return commands, quantities


# -- multi-clip clock ----------------------------------------------------------


@wp.func
def frame_from_start_and_length(
    world: int,
    start_frame: wp.array(dtype=wp.float32),
    episode_length: wp.array(dtype=wp.int32),
    clip_rank: wp.array(dtype=wp.float32),
    clip_lengths: wp.array(dtype=wp.int32),
) -> wp.float32:
    last = clip_lengths[int(clip_rank[world])] - 1
    return float(wp.min(int(start_frame[world]) + episode_length[world], last))


@wp.func
def is_reference_finished(
    world: int,
    frame: wp.array(dtype=wp.float32),
    clip_rank: wp.array(dtype=wp.float32),
    clip_lengths: wp.array(dtype=wp.int32),
) -> wp.bool:
    return int(frame[world]) >= clip_lengths[int(clip_rank[world])] - 1


@wp.func
def _set_command(world: int, command: wp.array(dtype=wp.float32), start: float):
    command[world] = start


@wp.func
def _cycle_rank(
    world: int,
    command: wp.array(dtype=wp.float32),
    clip_lengths: wp.array(dtype=wp.int32),
):
    command[world] = float(world % clip_lengths.shape[0])


def _set_command_torch(mask, command, start: float):
    command.masked_fill_(mask, start)


def _cycle_rank_torch(mask, command, clip_lengths):
    worlds = torch.arange(len(command), device=command.device)
    command.copy_(torch.where(mask, (worlds % clip_lengths.shape[0]).float(), command))


def _frame_torch(start_frame, episode_length, clip_rank, clip_lengths):
    last = wp.to_torch(clip_lengths)[clip_rank.long()] - 1
    return torch.minimum(start_frame.int() + episode_length, last).float()


def multiclip_reference_clock(
    lengths_tensor_or_provider, start_frame: int = 0, device: str | None = None
):
    """Return commands and quantities for a bank of clips.

    ``lengths_tensor_or_provider`` is the per-clip frame count: a tensor, a
    ``wp.array``, a sequence, or a callable returning one of these (called here,
    once). Commands: ``clip_rank`` (world ``i`` tracks clip ``i % num_clips``)
    and ``reference`` (the start frame). Quantity: ``frame``. A task that samples
    clips or starts replaces the two command terms. For the clip-end termination,
    bind :func:`is_reference_finished` with the same ``clip_lengths`` param.
    """
    lengths = lengths_tensor_or_provider
    if callable(lengths):
        lengths = lengths()
    if isinstance(lengths, wp.array):
        host = lengths.numpy().tolist()
        device = device or str(lengths.device)
    else:
        if device is None and isinstance(lengths, torch.Tensor):
            device = str(lengths.device)
        host = lengths.tolist() if hasattr(lengths, "tolist") else list(lengths)
    if not host or not all(0 <= start_frame < n - 1 and n <= _MAX_FRAME for n in host):
        raise ValueError("Every clip needs 0 <= start_frame < length - 1 < 2**24.")
    clip_lengths = serializable(wp.array(host, dtype=wp.int32, device=device or "cpu"))
    commands = {
        "clip_rank": mdp2.Command(
            mdp2.Term(torch=_cycle_rank_torch, warp=_cycle_rank),
            params={"clip_lengths": clip_lengths},
        ),
        "reference": mdp2.Command(
            mdp2.Term(torch=_set_command_torch, warp=_set_command),
            params={"start": float(start_frame)},
        ),
    }
    quantities = {
        "frame": mdp2.Quantity(
            mdp2.Term(torch=_frame_torch, warp=frame_from_start_and_length),
            inputs={
                "start_frame": mdp2.commands.reference,
                "episode_length": mdp2.episode_length,
                "clip_rank": mdp2.commands.clip_rank,
            },
            params={"clip_lengths": clip_lengths},
        )
    }
    return commands, quantities


# -- counter RNG, bit for bit with ``envs/graph_step/counter_rng.py`` ----------

_GOLDEN = wp.uint64(0x9E3779B97F4A7C15)
_MIX1 = wp.uint64(0xBF58476D1CE4E5B9)
_MIX2 = wp.uint64(0x94D049BB133111EB)
_STREAM_MIX = wp.uint64(0x632BE59BD9B4E019)


@wp.func
def splitmix64_u64(x: wp.uint64) -> wp.uint64:
    z = x + _GOLDEN
    z = (z ^ (z >> wp.uint64(30))) * _MIX1
    z = (z ^ (z >> wp.uint64(27))) * _MIX2
    return z ^ (z >> wp.uint64(31))


@wp.func
def rng_key(seed: wp.uint64, stream: int, world: int, counter: int) -> wp.uint64:
    """``counter_rng.hash_keys(seed, stream, world, counter)``."""
    prefix = splitmix64_u64(seed ^ (wp.uint64(stream) * _STREAM_MIX))
    state = splitmix64_u64(wp.uint64(world) ^ prefix)
    return splitmix64_u64(state ^ wp.uint64(counter))


@wp.func
def uniform_f32(key: wp.uint64, channel: int) -> wp.float32:
    """Column ``channel`` of ``counter_rng.uniform``: a float32 in ``[0, 1)``."""
    bits = splitmix64_u64(key ^ (wp.uint64(channel) * _GOLDEN))
    return float(bits >> wp.uint64(40)) * 5.9604644775390625e-8


@wp.func
def symmetric_f32(key: wp.uint64, channel: int) -> wp.float32:
    """``2 * uniform_f32 - 1``, in ``[-1, 1)``."""
    return 2.0 * uniform_f32(key, channel) - 1.0


# -- rotations -----------------------------------------------------------------


@wp.func
def quat_wxyz_to_rotmat(q: wp.vec4) -> wp.mat33:
    """``g1_kinematics.quat_wxyz_to_matrix``, including its normalization."""
    norm = wp.max(
        wp.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]), 1.0e-12
    )
    w = q[0] / norm
    x = q[1] / norm
    y = q[2] / norm
    z = q[3] / norm
    return wp.mat33(
        1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y),
        2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
        2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y),
    )  # fmt: skip


@wp.func
def quat_xyzw_to_wxyz(q: wp.vec4) -> wp.vec4:
    return wp.vec4(q[3], q[0], q[1], q[2])


@wp.func
def quat_wxyz_to_xyzw(q: wp.vec4) -> wp.vec4:
    return wp.vec4(q[1], q[2], q[3], q[0])


@wp.func
def quat_apply(q: wp.vec4, v: wp.vec3) -> wp.vec3:
    """Rotate ``v`` by the WXYZ quaternion ``q``."""
    return quat_wxyz_to_rotmat(q) * v


@wp.func
def quat_inv_apply(q: wp.vec4, v: wp.vec3) -> wp.vec3:
    return wp.transpose(quat_wxyz_to_rotmat(q)) * v


@wp.func
def quat_mul(a: wp.vec4, b: wp.vec4) -> wp.vec4:
    """WXYZ product, as ``task_model.quat.quat_mul``."""
    return wp.vec4(
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    )


@wp.func
def quat_exp(rotvec: wp.vec3) -> wp.vec4:
    """Rotation vector to WXYZ, as ``task_model.quat.quat_exp``."""
    theta2 = wp.dot(rotvec, rotvec)
    theta = wp.sqrt(wp.max(theta2, 1.0e-12))
    if theta2 < 1.0e-8:
        w = 1.0 - theta2 / 8.0
        s = 0.5 - theta2 / 48.0
    else:
        w = wp.cos(0.5 * theta)
        s = wp.sin(0.5 * theta) / theta
    return wp.vec4(w, s * rotvec[0], s * rotvec[1], s * rotvec[2])


@wp.func
def rotmat_to_rot6d(r: wp.mat33) -> Vec6:
    """The interleaved layout of ``matrix_to_rot6d``."""
    return Vec6(r[0, 0], r[0, 1], r[1, 0], r[1, 1], r[2, 0], r[2, 1])


@wp.func
def quat_to_rot6d(q: wp.vec4) -> Vec6:
    return rotmat_to_rot6d(quat_wxyz_to_rotmat(q))


# -- link origin <-> center of mass velocity -----------------------------------


@wp.func
def link_to_com_lin_vel(
    link_vel: wp.vec3, ang_vel: wp.vec3, rotation: wp.mat33, com_b: wp.vec3
) -> wp.vec3:
    return link_vel + wp.cross(ang_vel, rotation * com_b)


@wp.func
def com_to_link_lin_vel(
    com_vel: wp.vec3, ang_vel: wp.vec3, rotation: wp.mat33, com_b: wp.vec3
) -> wp.vec3:
    return com_vel - wp.cross(ang_vel, rotation * com_b)
