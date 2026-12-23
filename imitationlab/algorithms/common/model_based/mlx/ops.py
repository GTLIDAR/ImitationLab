"""Shared MLX affine, normalization and native optimizer operations."""

from __future__ import annotations

import math

import mlx.core as mx
import torch

from ..muon import restore_legacy_mlx_moments as restore_legacy_mlx_moments

# torch.optim.Muon's defaults (torch 2.12).
MUON_MOMENTUM, MUON_EPS, NS_STEPS = 0.95, 1e-7, 5
NS_A, NS_B, NS_C = 3.4445, -4.7750, 2.0315
NORM_EPS = {"in_norm": 1e-2, "out_norm": 1e-4, "inc_norm": 1e-4}


def linear_indices(params: dict[str, mx.array]) -> list[int]:
    return sorted(
        int(name.split(".")[1])
        for name, value in params.items()
        if name.startswith("net.") and name.endswith(".weight") and value.ndim == 2
    )


def muon_names(params: dict[str, mx.array]) -> list[str]:
    """The hidden Linear weights: every one but the MLP's first and last."""
    return [f"net.{i}.weight" for i in linear_indices(params)[1:-1]]


def optimizer_state(params, use_muon):
    muon = set(muon_names(params)) if use_muon else set()
    return {
        "params": params,
        "updated": mx.array(False),
        "muon": {k: mx.zeros_like(params[k]) for k in muon},
        "adam_m": {k: mx.zeros_like(v) for k, v in params.items() if k not in muon},
        "adam_v": {k: mx.zeros_like(v) for k, v in params.items() if k not in muon},
        "adam_t": {k: mx.array(0, mx.int64) for k in params if k not in muon},
    }


def precast_params(params, bf16):
    """Build differentiable affine views for one parameter version."""
    layers = []
    for i in linear_indices(params):
        w, b = params[f"net.{i}.weight"], params[f"net.{i}.bias"]
        if bf16:
            w, b = w.astype(mx.bfloat16), b.astype(mx.bfloat16)
        layers.append((i, w.T, b))
    return layers


def affine(x, wt, bias):
    """Apply an affine transform in the operands' common dtype."""
    if wt.dtype == mx.bfloat16:
        return mx.addmm(bias, x, wt)
    return x @ wt + bias


def affine_precast(x, wt, bias):
    """Use the prepared weight dtype for the matmul and return FP32 activations."""
    return affine(x.astype(wt.dtype), wt, bias).astype(mx.float32)


def update_norm(norm, x, valid, live):
    """``RunningNorm.update`` on the rows ``valid`` keeps (Chan merge), when ``live``."""
    valid = valid.astype(mx.bool_)
    n = valid.astype(mx.int64).sum()
    weight = valid[:, None]
    nf = n.astype(mx.float32)
    denom = mx.maximum(nf, 1.0)
    bmean = mx.where(weight, x, 0).sum(0) / denom
    bvar = mx.where(weight, (x - bmean) ** 2, 0).sum(0) / denom
    total = norm["count"] + n
    safe = mx.maximum(total.astype(mx.float32), 1.0)
    frac = nf / safe
    delta = bmean - norm["mean"]
    mean = norm["mean"] + delta * frac
    count = norm["count"].astype(mx.float32)
    var = (norm["var"] * count + bvar * nf + delta**2 * (count * frac)) / safe
    keep = live & ~norm["frozen"] & (n > 0)
    return {
        "mean": mx.where(keep, mean, norm["mean"]),
        "var": mx.where(keep, var, norm["var"]),
        "count": mx.where(keep, total, norm["count"]),
        "frozen": norm["frozen"],
    }


def _orthogonalize(g, coefficients, steps, eps):
    tall = g.shape[0] > g.shape[1]
    x = (g.T if tall else g).astype(mx.bfloat16)
    x = x / mx.maximum(mx.linalg.norm(x), eps)
    a, b, c = coefficients
    for _ in range(steps):
        gram = x @ x.T
        update = mx.addmm(gram, gram, gram, beta=b, alpha=c)
        x = mx.addmm(x, update, x, beta=a)
    return (x.T if tall else x).astype(mx.float32)


def make_optimizer_step(
    betas,
    adam_eps,
    adam_decay,
    muon_group,
    grad_clip_norm,
    clip_value=0,
    skip_nonfinite=True,
):
    """Native Muon/Adam arithmetic shared by dynamics model and actor/critic steps."""
    b1, b2 = betas
    group = muon_group or {}
    momentum = group.get("momentum", MUON_MOMENTUM)
    nesterov = group.get("nesterov", True)
    ns = (
        group.get("ns_coefficients", (NS_A, NS_B, NS_C)),
        group.get("ns_steps", NS_STEPS),
        group.get("eps", MUON_EPS),
    )
    muon_decay = group.get("weight_decay", 0.0)
    adjust_lr = group.get("adjust_lr_fn", "match_rms_adamw")

    def step(state, grads, lr, adam_lr):
        params = state["params"]
        grad_norm = mx.sqrt(sum((g * g).sum() for g in grads.values()))
        ok = mx.isfinite(grad_norm) if skip_nonfinite else mx.array(True)
        clip = mx.minimum(grad_clip_norm / (grad_norm + 1e-6), 1.0)
        adam_t = {}
        new_params, muon, adam_m, adam_v = {}, {}, {}, {}
        for name, p in params.items():
            g = mx.where(ok, grads[name] * clip, 0.0)
            if clip_value > 0:
                g = mx.clip(g, -clip_value, clip_value)
            if name in state["muon"]:
                buf = state["muon"][name]
                buf = buf + (g - buf) * (1 - momentum)
                step = _orthogonalize(
                    g + (buf - g) * momentum if nesterov else buf, *ns
                )
                ratio = (
                    0.2 * math.sqrt(max(p.shape))
                    if adjust_lr == "match_rms_adamw"
                    else math.sqrt(max(1, p.shape[0] / p.shape[1]))
                )
                new_params[name] = mx.where(
                    ok, p * (1 - lr * muon_decay) - lr * ratio * step, p
                )
                muon[name] = mx.where(ok, buf, state["muon"][name])
            else:
                t = state["adam_t"][name] + 1
                adam_t[name] = mx.where(ok, t, state["adam_t"][name])
                t = t.astype(mx.float32)
                m = b1 * state["adam_m"][name] + (1 - b1) * g
                v = b2 * state["adam_v"][name] + (1 - b2) * g * g
                denom = mx.sqrt(v / (1 - b2**t)) + adam_eps
                new_params[name] = mx.where(
                    ok,
                    p * (1 - adam_lr * adam_decay)
                    - adam_lr * (m / (1 - b1**t)) / denom,
                    p,
                )
                adam_m[name] = mx.where(ok, m, state["adam_m"][name])
                adam_v[name] = mx.where(ok, v, state["adam_v"][name])
        new_state = {
            **state,
            "params": new_params,
            "updated": state["updated"] | ok,
            "muon": muon,
            "adam_m": adam_m,
            "adam_v": adam_v,
            "adam_t": adam_t,
        }
        return new_state, grad_norm

    return step


def import_moments(state, params, muon, adam):
    for name, p in params.items():
        if name in state["muon"]:
            buf = muon.state.get(p, {}).get("momentum_buffer")
            if buf is not None:
                state["muon"][name] = mx.array(buf.detach().cpu().numpy())
        elif entry := adam.state.get(p):
            for key, native in (("adam_m", "exp_avg"), ("adam_v", "exp_avg_sq")):
                state[key][name] = mx.array(entry[native].detach().cpu().numpy())
            state["adam_t"][name] = mx.array(int(entry["step"]), mx.int64)


def export_moments(state, params, muon, adam):
    (group,) = adam.param_groups
    steps = {name: int(v) for name, v in state["adam_t"].items()}
    updated = bool(state["updated"])
    for name, p in params.items():
        if name in state["muon"]:
            if updated or p in muon.state:
                muon.state[p]["momentum_buffer"] = torch.from_dlpack(
                    state["muon"][name]
                ).clone()
        elif steps[name] or p in adam.state:
            entry = adam.state[p]
            entry["exp_avg"] = torch.from_dlpack(state["adam_m"][name]).clone()
            entry["exp_avg_sq"] = torch.from_dlpack(state["adam_v"][name]).clone()
            device = (
                p.device if group.get("fused") or group.get("capturable") else "cpu"
            )
            entry["step"] = torch.tensor(float(steps[name]), device=device)
