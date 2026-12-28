"""Fit a six-step G1 tracking controller from this launch's initial replay.

The unconstrained first setpoint of a linear least-squares tracking problem
is affine in the measured pose, gyro and future goals. Bound its correction
about a velocity lead, and stabilize tilt with the relative root rotation.
The caller embeds the result in the ordinary policy once, before BPTT.
"""

import torch

from imitationlab.envs.isaaclab.task_model.g1_kinematics import G1_ISAACLAB_JOINT_NAMES
from imitationlab.envs.isaaclab.task_model.g1_math import increment, invariant_features

_LEAD = 0.05116
_PROP = 891
_GOAL = 990
_H = 6


def velocity_lead(obs, default_q, scale):
    q = obs[..., _GOAL + 15 : _GOAL + 44]
    qd = obs[..., _GOAL + 44 : _GOAL + 73] * 10
    return (q + _LEAD * qd - default_q) / scale


def _lead_terms(default_q, scale):
    """Fixed lead on the first goal. No correction or balance feedback."""
    W = scale.new_zeros(1720, 60)
    b = scale.new_zeros(60)
    diag = scale.reciprocal().diag()
    W[_GOAL + 15 : _GOAL + 44, :29] = diag
    W[_GOAL + 44 : _GOAL + 73, :29] = (10 * _LEAD) * diag
    b[:29] = -default_q / scale
    return W, b, scale.new_zeros(2, 29)


def _linear_model(state, next_state, action, context, default_q, scale):
    # Model inputs in canonical joint order, gyro in the pelvis frame.
    error = default_q + context[:, 1:30] + action * scale - state[:, 13:42]
    x = torch.cat((state[:, 42:], invariant_features(state)[:, 10:13], error), 1)
    delta = increment(state, next_state)
    y = torch.cat((delta[:, 12:41], delta[:, 3:6], delta[:, 41:], delta[:, 9:12]), 1)
    mean, bias = x.mean(0), y.mean(0)
    std = x.std(0).clamp_min(1e-4)
    z = (x - mean) / std
    gram = z.T @ z + (0.01 * len(z)) * torch.eye(61, dtype=x.dtype, device=x.device)
    weights = torch.linalg.solve(gram, z.T @ (y - bias)) / std[:, None]
    return weights, bias - mean @ weights


def _gains(weights, bias, scale):
    """Condense the six-step linear tracking solve to its first setpoint."""

    def eye(n):
        return torch.eye(n, device=scale.device, dtype=scale.dtype)

    # Rows are initial pose, velocity, constant and all six setpoints.
    # Each pose and setpoint is relative to the initial pose.
    A = eye(65)
    A[32:64, :64] += weights[:32]
    A[64, :64] = bias
    B = scale.new_zeros(29, 65)
    B[:, :64] = weights[32:]
    U = eye(_H * 29)
    M = eye(65 + len(U))[:, :65]
    preds = []
    for t in range(_H):
        M = M @ A - M[:, :29] @ B
        start = 65 + t * 29
        M[start : start + 29] += B
        preds.append(M[:, :64])
    J = torch.cat(preds, 1)
    # Track joints only. Orientation feedback is added separately.
    wt = scale.new_tensor([1.0] * 29 + [0.0] * 3 + [0.04] * 29 + [0.0] * 3).repeat(_H)
    L = J[65:] * wt
    penalty = (0.44 / scale).repeat(_H).square() * 0.24 * 0.24
    first = torch.linalg.solve(L @ L.T + penalty.diag(), U[:, :29])
    G = wt[:, None] * (L.T @ first)
    prior = (penalty[:, None] * first).reshape(_H, 29, 29)
    tracking = G.reshape(_H, 64, 29)
    return (tracking[:, :29] + prior, tracking[:, 32:61] + _LEAD * prior, -J[32:65] @ G)


@torch.no_grad()
def fit_prior(state, next_state, action, context, default_q, scale):
    """One-time calibration on homogeneous float32/64 tensors on one device."""
    n = len(state)
    if (
        n < 2
        or state.shape != (n, 71)
        or next_state.shape != state.shape
        or action.shape != (n, 29)
        or context.shape != (n, 33)
        or default_q.shape != (29,)
        or scale.shape != (29,)
    ):
        raise ValueError(
            "Expected at least two flat valid G1 transitions and 29 joint scales."
        )
    model = _linear_model(state, next_state, action, context, default_q, scale)
    qgain, vgain, initial = _gains(*model, scale)
    W, b, tiltmap = _lead_terms(default_q, scale)
    # Fold q = latest proprio[:29] + default_q and the goal's .1 velocity scale
    # into the raw actor matrix. Correction is relative to the fixed lead.
    corr = W[:, 29:58]
    summed = qgain.sum(0)
    corr[_PROP : _PROP + 29] = (
        torch.eye(29, dtype=scale.dtype, device=scale.device) - summed
    ) / scale
    corr[_PROP + 29 : _PROP + 61] = initial[:32] / scale
    goal = corr[_GOAL : _GOAL + 73 * _H].view(_H, 73, 29)
    goal[:, 15:44] = qgain / scale
    goal[:, 44:73] = 10 * vgain / scale
    corr -= W[:, :29]
    b[29:58] = (initial[32] - default_q @ summed) / scale - b[:29]
    # Small-angle error from interleaved relative rotation columns, plus gyro.
    W[_PROP + 98, 58] = -5.0
    W[_PROP + 97, 59] = 5.0
    for axis, name in enumerate(("roll", "pitch")):
        W[_PROP + 58 + axis, 58 + axis] = 0.5
        W[_GOAL + 12 + axis, 58 + axis] = -0.5
        for side in ("left", "right"):
            for joint, gain in (("hip", -0.25), ("ankle", 1.0)):
                i = G1_ISAACLAB_JOINT_NAMES.index(f"{side}_{joint}_{name}_joint")
                tiltmap[axis, i] = gain / scale[i]
    # Each channel is either unbounded (zero limit) or symmetrically
    # clipped before the final linear combination in action units.
    limits = scale.new_zeros(60)
    limits[29:58] = 0.65
    limits[58:] = 0.7
    eye = torch.eye(29, device=scale.device, dtype=scale.dtype)
    return W, b, limits, torch.cat((eye, eye, tiltmap))
