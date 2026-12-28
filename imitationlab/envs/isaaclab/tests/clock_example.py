from __future__ import annotations
import torch
import warp as wp
from isaaclab_experimental import mdp2

_MAX_FRAME = 2**24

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
