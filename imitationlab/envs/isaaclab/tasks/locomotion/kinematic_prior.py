"""One-time reference-only kinematic reset prior for G1, computed before graph capture."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import Tensor


def _normalize_or_zero(w: Tensor) -> tuple[Tensor, bool]:
    total = w.sum()
    if bool(torch.isfinite(total) & (total > 0)):
        return w / total, True
    return torch.zeros_like(w), False


@torch.no_grad()
def pose_scores(
    states: Tensor, lengths: Tensor, *, joint_start: int = 13
) -> tuple[Tensor, Tensor]:
    """Mahalanobis posture rarity scores per clip from resident reference states."""
    cols = [2, 3, 4, 5, 6] + [joint_start + i for i in (*range(11), 13, 14, 17, 18)]
    stride = 10 if int(lengths.min()) >= 10 else 1
    a = states[::stride].index_select(1, torch.tensor(cols, device=states.device))
    w, x, y, z = a[:, 1:5].unbind(1)
    pose = torch.cat(
        [
            a[:, :1],
            torch.stack(
                [
                    2 * (x * z - w * y),
                    2 * (y * z + w * x),
                    1 - 2 * (x * x + y * y),
                ],
                dim=1,
            ),
            a[:, 5:],
        ],
        dim=1,
    )
    sample_stride = 10 if len(pose) >= 100 else 1
    h = pose[::sample_stride].double()
    mu = h.mean(0)
    h = h - mu
    denom = max(len(h) - 1, 1)
    cov = h.T @ h / denom
    cov.diagonal().add_(1e-5)
    ic = torch.linalg.inv_ex(cov)[0].float()
    u = pose - mu.float()
    d2 = ((u @ ic) * u).sum(1)
    end = (lengths.cumsum(0) + stride - 1) // stride
    sizes = torch.diff(end, prepend=end.new_zeros(1))
    peak = torch.segment_reduce(d2, "max", lengths=sizes, unsafe=True)
    rms = torch.segment_reduce(d2.square(), "mean", lengths=sizes, unsafe=True).sqrt()
    return peak, rms


@torch.no_grad()
def rise_prior(sampler: Any, z: Tensor) -> tuple[Tensor, bool]:
    """Bias resets 30-80 frames ahead of rapid rises from near-ground height."""
    lengths = sampler.lengths
    start = lengths.cumsum(0) - lengths
    hi = torch.segment_reduce(z, "max", lengths=lengths)
    lo = torch.segment_reduce(z, "min", lengths=lengths)
    rank = sampler.bin_rank
    base = sampler.bin_start
    t = base[:, None] + torch.arange(0, 50, 5, device=z.device)
    i = t + start[rank, None]
    j = (i + 40).clamp_max(len(z) - 1)
    a, b = z[i.clamp_max(len(z) - 1)], z[j]
    active = (t + 40 < lengths[rank, None]) & (a < 0.51)
    rise = torch.where(active, (b - a).relu(), 0.0)
    h, pos = rise.max(1)
    n = torch.diff(
        sampler.bin_offsets, append=sampler.bin_offsets.new_tensor([len(rank)])
    )
    best = torch.segment_reduce(h, "max", lengths=n)
    amount = (
        (hi - lo).clamp(max=0.65).square()
        * best.clamp(max=0.55).square()
        * (lo < 0.25)
        * (hi > 0.55)
    )
    bucket = (base + pos * 5 - 55).clamp_min(0) // 50 + sampler.bin_offsets[rank]
    top = (h == best[rank]) & (h > 0)
    weights = torch.zeros_like(h).scatter_add_(0, bucket, amount[rank] * top)
    return _normalize_or_zero(weights)


@torch.no_grad()
def balance_prior(sampler: Any, states: Tensor) -> tuple[Tensor, bool]:
    """Prefer low, prolonged references whose initial COM lies behind foot support."""
    import mujoco as mj
    import numpy as np

    from imitationlab.envs.isaaclab.tasks.locomotion.config.g1.constants import (
        G1_29DOF_ISAACLAB_JOINT_NAMES as joints,
    )

    z = states[:, 2].contiguous()
    lengths = sampler.lengths
    lo = torch.segment_reduce(z, "min", lengths=lengths)
    hi = torch.segment_reduce(z, "max", lengths=lengths)
    select = ((hi < 0.55) & (lo > 0.32) & (hi - lo < 0.09) & (lengths > 180)).nonzero()
    select = select.flatten()
    if select.numel() == 0:
        return torch.zeros_like(sampler.bin_G), False
    start = lengths.cumsum(0) - lengths
    initial = states[start[select]].cpu().numpy()
    xml = (
        Path(__file__).resolve().parents[2]
        / "assets/unitree/g1_description/g1_29dof_rev_1_0.xml"
    )
    model = mj.MjModel.from_xml_path(str(xml))
    data = mj.MjData(model)
    order = [joints.index(model.joint(i).name) + 13 for i in range(1, 30)]
    ix = np.where(model.geom_type == mj.mjtGeom.mjGEOM_SPHERE)[0]
    body = model.geom_bodyid[ix]

    def deficit(x: np.ndarray) -> float:
        data.qpos[:7] = x[:7]
        data.qpos[7:] = x[order]
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        com = data.subtree_com[1]
        feet = (data.xmat[body].reshape(-1, 3, 3) @ model.geom_pos[ix, :, None])[
            :, :, 0
        ] + data.xpos[body]
        if feet[:, 2].max() >= 0.04:
            return 0.0
        forward = data.xmat[1].reshape(3, 3)[:2, 0]
        return float(
            max(
                0.0,
                ((feet[:, :2] - com[:2]) @ forward / np.linalg.norm(forward)).min(),
            )
        )

    amount = states.new_tensor([deficit(x) for x in initial])
    weight = torch.zeros_like(lo)
    weight[select] = amount
    w_norm, ok = _normalize_or_zero(weight)
    if not ok:
        return torch.zeros_like(sampler.bin_G), False
    q_bin, ok_bin = _normalize_or_zero(weight[sampler.bin_rank])
    if not ok_bin:
        return torch.zeros_like(sampler.bin_G), False
    q = q_bin.clone()
    q[sampler.bin_offsets] += w_norm
    return q * 0.5, True


@torch.no_grad()
def posture_prior(
    sampler: Any, states: Tensor
) -> tuple[tuple[Tensor, bool], tuple[Tensor, bool], tuple[Tensor, bool]]:
    """Start before prolonged single-support, low inclined, or sustained holds."""
    lengths = sampler.lengths
    rank = sampler.bin_rank
    start = lengths.cumsum(0) - lengths
    t = sampler.bin_start[:, None] + torch.arange(0, 50, 10, device=lengths.device)
    valid = t + 10 < lengths[rank, None]
    idx = (start[rank, None] + t).clamp_max(len(states) - 1)
    future = (idx + 10).clamp_max(len(states) - 1)
    z = states[idx, 2]
    up = 1 - 2 * (states[idx, 4].square() + states[idx, 5].square())
    hip = (states[idx, 13] - states[idx, 14]).abs()
    knee = (states[idx, 22] - states[idx, 23]).abs()
    speed2 = (
        (states[future, 0] - states[idx, 0]).square()
        + (states[future, 1] - states[idx, 1]).square()
    ) * 25
    gap = ((torch.maximum(hip, knee) - 0.92) / 0.92).clamp(0, 1)
    balance = gap.square() * (speed2 < 0.45**2) * (z > 0.55) * (up > 0.44)
    low = (z > 0.23) & (z < 0.59) & (up < 0.79) & (up > -0.25)
    tilt = low * (speed2.sqrt() / 0.48).clamp(0.35, 1.0)
    hit = valid & (z > 0.60) & (speed2 < 0.20**2) & (torch.maximum(hip, knee) > 1.20)
    count = hit.sum(1).float()
    sustain = count * (count >= 3)

    def mass(amount: Tensor) -> tuple[Tensor, bool]:
        offset = sampler.bin_offsets[rank]
        first = torch.zeros_like(amount).scatter_add_(0, offset, amount)
        lead = (sampler.bin_start - 55).clamp_min(0) // 50 + offset
        preceding = torch.zeros_like(amount).scatter_add_(0, lead, amount)
        return _normalize_or_zero(0.45 * first + 0.55 * preceding)

    return (
        mass((balance * valid).sum(1) / lengths[rank]),
        mass((tilt * valid).sum(1) / lengths[rank]),
        mass(sustain),
    )


@torch.no_grad()
def dynamic_prior(sampler: Any, states: Tensor) -> tuple[Tensor, bool]:
    """Start before ballistic jumps and sustained fast turns.

    Both events come from the root alone: a jump is an upward launch whose vertical
    speed then falls at a rate only free flight explains, which rejects standing up;
    a turn is a signed yaw rate held over half a second, which rejects sway. Each
    kind carries half of the mass, or all of it when the bank lacks the other.
    """
    lengths = sampler.lengths
    rank = sampler.bin_rank
    start = lengths.cumsum(0) - lengths
    # Every second frame of a 50-frame bin, plus the half second that follows it.
    t = sampler.bin_start[:, None] + torch.arange(0, 74, 2, device=lengths.device)
    inside = t < lengths[rank, None]
    idx = (start[rank, None] + t).clamp_max(len(states) - 1)
    upright = inside & (states[idx, 2] > 0.6)

    rise = states[idx, 9]
    # 0.12 s after a launch, free flight has removed about 1.2 m/s; require half.
    ballistic = upright[:, :25] & inside[:, 3:28]
    ballistic &= rise[:, :25] - rise[:, 3:28] > 0.6
    launch = (rise[:, :25].clamp(max=2.5) - 0.9).relu().square() * ballistic

    speed = states[idx, 7:9].square().sum(-1).sqrt()
    yaw = torch.where(upright, states[idx, 12], 0.0)
    held = torch.nn.functional.avg_pool1d(yaw[:, None], 13, stride=1)[:, 0].abs()
    travel = 1.0 + speed[:, :25].clamp(max=4.0)
    turn = (held.clamp(max=10.0) - 3.5).relu() * travel

    def mass(score: Tensor) -> tuple[Tensor, bool]:
        amount, onset = score.max(1)
        offset = sampler.bin_offsets[rank]
        lead = (sampler.bin_start + 2 * onset - 55).clamp_min(0) // 50 + offset
        ahead = torch.zeros_like(amount).scatter_add_(0, lead, amount)
        return _normalize_or_zero(0.3 * amount + 0.7 * ahead)

    found = [q for q, ok in (mass(launch * travel), mass(turn)) if ok]
    if not found:
        return torch.zeros_like(sampler.bin_G), False
    return torch.stack(found).mean(0), True


@torch.no_grad()
def install_kinematic_prior(sampler: Any, states: Tensor) -> None:
    """Install a one-time reference-only kinematic focus prior on ``sampler``."""
    if sampler.bin_keep is not None or sampler.focus_q is not None:
        raise ValueError(
            "reset_kinematic_prior expects a full bank without another focus prior."
        )
    z = states[:, 2].contiguous()
    lengths = sampler.lengths
    spread = torch.segment_reduce(z, "max", lengths=lengths) - torch.segment_reduce(
        z, "min", lengths=lengths
    )
    weight = spread.square().square()
    w_spread, ok_spread = _normalize_or_zero(weight)
    if not ok_spread:
        raise ValueError("reset_kinematic_prior needs a finite nonzero vertical range.")
    q = torch.zeros_like(sampler.bin_G)
    q[sampler.bin_offsets] = w_spread
    peak, rms = pose_scores(states, lengths)
    prior, ok_pose = _normalize_or_zero((peak * rms).clamp_max(50000.0).pow(1.5))
    if ok_pose:
        q[sampler.bin_offsets] = 0.5 * (q[sampler.bin_offsets] + prior)

    parts: list[tuple[Tensor, float]] = [(q, 0.08)]
    extra, ok_rise = rise_prior(sampler, z)
    if ok_rise:
        parts.append((extra, 0.06))
    low, ok_low = balance_prior(sampler, states)
    if ok_low:
        parts.append((low, 0.018))
    (bal, ok_bal), (tlt, ok_tlt), (held, ok_held) = posture_prior(sampler, states)
    if ok_bal:
        parts.append((bal, 0.030))
    if ok_held:
        parts.append((held, 0.010))
    if ok_tlt:
        parts.append((tlt, 0.021))
    dynamic, ok_dynamic = dynamic_prior(sampler, states)
    if ok_dynamic:
        parts.append((dynamic, 0.025))

    x = states[lengths.cumsum(0) - lengths]
    upright = 1.0 - 2.0 * (x[:, 4].square() + x[:, 5].square())
    folded = (
        (x[:, 2] < 0.55)
        & (upright > 0.70)
        & (x[:, 22:24].amin(1) > 1.30)
        & (x[:, 13:15].amin(1) > -0.65)
    )
    if int(folded.sum()) > 0:
        f_q = torch.zeros_like(sampler.bin_G)
        f_q[sampler.bin_offsets] = folded.float() / folded.sum()
        parts.append((f_q, 0.010))

    total_share = sum(share for _, share in parts)
    combined = torch.zeros_like(sampler.bin_G)
    for dist_q, share in parts:
        combined = combined + dist_q * (share / total_share)
    sampler.enable_focus()
    sampler.set_focus(combined, total_share)
