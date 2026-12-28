"""Episode starts for adaptive clip selection and fixed scene assignments."""

import torch
import warp as wp

from imitationlab.envs.isaaclab.envs.graph_step import counter_rng
from imitationlab.envs.isaaclab.tasks.common.warp import rng_key, uniform_f32


def sample_adaptive_starts(sampler, mask, seed, env_index, reset_counter):
    """Draw return bins and per-bin starts from independent counter streams."""

    def draw(stream, dtype):
        return counter_rng.uniform(
            seed,
            stream,
            env_index,
            reset_counter,
            width=1,
            dtype=dtype,
        )[:, 0]

    return sampler.sample_masked(
        draw(counter_rng.STREAM_RESET_BIN, torch.float64),
        draw(counter_rng.STREAM_RESET_FRAME, torch.float32),
        mask.any(),
    )


@wp.kernel
def sample_start_frames_kernel(
    mask: wp.array(dtype=wp.bool),
    env_clip: wp.array(dtype=wp.int32),
    clip_lengths: wp.array(dtype=wp.int32),
    reset_counter: wp.array(dtype=wp.int32),
    seed: wp.array(dtype=wp.int64),  # (1,), read at run time
    stream: wp.int32,
    fixed_frame: wp.int32,  # >= 0: that frame; -1: sampled
    cdf: wp.array2d(dtype=wp.float64),  # (C, L_max) unnormalized, or (0, 0)
    out_start_frame: wp.array(dtype=wp.float32),
):
    """``StartFrameSampler.sample_steps_from_uniforms`` of the masked worlds."""
    w = wp.tid()
    if not mask[w]:
        return
    clip = env_clip[w]
    length = clip_lengths[clip]
    if fixed_frame >= 0:
        out_start_frame[w] = float(wp.min(fixed_frame, wp.max(length - 1, 0)))
        return
    count = reset_counter[w]
    reset_counter[w] = count + 1
    u = wp.float64(uniform_f32(rng_key(wp.uint64(seed[0]), stream, w, count), 0))
    if cdf.shape[0] == 0:  # uniform over the first ``length - 2`` frames
        room = wp.max(length - 2, 1)
        out_start_frame[w] = float(wp.min(int(u * wp.float64(room)), room - 1))
        return
    # ``searchsorted(cdf, u * total, right=True)``; the tail past a clip is flat.
    target = u * cdf[clip, cdf.shape[1] - 1]
    lo = int(0)
    hi = int(length)
    while lo < hi:
        mid = (lo + hi) // 2
        if cdf[clip, mid] > target:
            hi = mid
        else:
            lo = mid + 1
    out_start_frame[w] = float(wp.min(lo, length - 1))


@wp.kernel
def scene_draws(
    mask: wp.array(dtype=wp.bool),
    seed: wp.array(dtype=wp.int64),
    stream: int,
    counter: wp.array(dtype=wp.int32),
    out: wp.array(dtype=wp.float32),
):
    w = wp.tid()
    if mask[w]:
        out[w] = uniform_f32(rng_key(wp.uint64(seed[0]), stream, w, counter[w]), 0)
