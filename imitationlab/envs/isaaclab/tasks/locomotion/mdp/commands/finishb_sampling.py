"""Training-only risk and frame-zero sampling for the finishB G1 recipe."""

import hashlib

import numpy as np
import torch

from imitationlab.envs.isaaclab.envs.graph_step.counter_rng import uniform


def check_pool(pool):
    """Guard against vendor contact model or rank ordering changes."""
    if (
        pool.shape != (809,)
        or pool.dtype != np.int64
        or hashlib.sha256(pool.tobytes()).hexdigest()
        != "5088d6a086eecf7e082cf954460a55b549916ebd92e673a7e01c90f013663a01"
    ):
        raise ValueError("Expected the 809 Omni v4 severe initial contacts")


def install(interface, env, path):
    """Bind once before capture. Keep native adaptive updates for every reset."""
    ref = interface.reference
    sampler = interface.g1_reset_sampler
    if ref.pinned:
        return
    cfg = env.cfg
    if not (
        sampler.fail_at_bin_exit
        and not cfg.reset_exclude_names_file
        and cfg.start_gap == 0.01
        and cfg.reset_noise
        and cfg.self_collision_enabled
    ):
        raise ValueError(
            "finishB requires all ranks, bin-exit failures, self-collisions and noisy 1 cm leg separation"
        )
    with np.load(path) as data:
        peaks, weights, pool = data["frames"], data["weights"], data["pool"]
        if data["persist_id"].item() != cfg.data.persist_id:
            raise ValueError("Reset risk bank does not match the active reference")
    check_pool(pool)
    if not (
        peaks.shape == weights.shape == tuple(ref.length.shape) == (129514,)
        and np.issubdtype(peaks.dtype, np.integer)
        and np.all(np.isfinite(weights) & (weights > 0))
        and np.all((peaks >= 0) & (peaks < ref.length.cpu().numpy()))
    ):
        raise ValueError("Invalid finishB reset frames or weights")
    cdf = np.cumsum(weights, dtype=np.float64)
    cdf = torch.as_tensor(cdf / cdf[-1], device=ref.device)
    peaks = torch.as_tensor(peaks, dtype=torch.long, device=ref.device)
    pool = torch.as_tensor(pool, device=ref.device)
    severe = torch.zeros(len(peaks), device=ref.device, dtype=torch.bool)
    severe[pool] = True
    bypass = torch.zeros_like(ref.env_index, dtype=torch.bool)
    cache = env.state.caches["events.history"]
    project = cache["separate"]
    record = sampler.record_bin_exits
    draw = ref.draw_starts

    # One recent near miss per lane. Stale draws keep the native sample.
    step = torch.zeros((), dtype=torch.long, device=ref.device)
    recent_rank = torch.zeros_like(ref.env_index)
    recent_frame = torch.zeros_like(ref.env_index)
    seen = torch.full_like(ref.env_index, -513)

    def observe(rank, frame, risk, done, terminated):
        record(rank, frame, risk, done, terminated)
        step.add_(1)
        mse = interface.metrics.errors[:, 0]
        near = (
            (risk >= 0.5)
            & (risk <= 1.0)
            & (mse >= 0.12**2)
            & torch.isfinite(mse)
            & (sampler.ep_step > 0)
            & ~terminated
        )
        torch.where(near, rank, recent_rank, out=recent_rank)
        torch.where(near, frame, recent_frame, out=recent_frame)
        torch.where(near, step, seen, out=seen)

    def starts(mask, sampler):
        bypass.zero_()
        ranks, frames, bins = draw(mask, sampler)
        if ref.pinned or ref.explicit is not None:
            return ranks, frames, bins
        u, v, w = uniform(
            ref.seed,
            27031,
            ref.env_index,
            ref.reset_counter,
            width=3,
            dtype=torch.float64,
        ).unbind(1)
        scale = ((6400 - step).float() / 1600).clamp(0, 1)
        lane = (v * len(seen)).long()
        geo = mask & (u < 0.15 * scale)
        online = mask & ~geo & (u < 0.25 * scale) & (step - seen[lane] <= 512)
        static = torch.searchsorted(cdf, v.contiguous(), right=True)
        target = torch.where(online, recent_frame[lane], peaks[static])
        start = (target - 75 - (71 * w).long()).clamp_min(0)
        embedded = mask & (u >= 0.98)
        static = torch.where(embedded, pool[(v * pool.numel()).long()], static)
        start = torch.where(embedded, 0, start)
        replace = geo | online | embedded
        ranks = torch.where(
            replace, torch.where(online, recent_rank[lane], static), ranks
        )
        frames = torch.where(replace, start, frames)
        # Include native severe starts. Only bypass the leg projection.
        coin = uniform(
            ref.seed,
            49173,
            ref.env_index,
            ref.reset_counter,
            width=1,
            dtype=torch.float64,
        ).flatten()
        bypass.copy_(mask & (frames == 0) & severe[ranks] & (coin < 0.5))
        # Preserve native bins for singleton tails.
        bins = torch.where(replace, sampler.bin_ids(ranks, frames), bins)
        return ranks, frames, bins

    def separate(q, mask, start):
        return project(q, mask & ~(bypass & (start == 0)), start)

    sampler.record_bin_exits = observe
    ref.draw_starts = starts
    cache["separate"] = separate
