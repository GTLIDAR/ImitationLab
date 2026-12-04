"""The world-model update as one compiled MLX function (Apple silicon).

The eager PyTorch update on MPS spends most of its time between small
operations. Here the normalizer update, the open-loop rollout, its gradient and
the Muon/Adam step are one traced graph. Parameters keep the names of
``DynamicsModel.state_dict()`` so weights move between the two learners.

The arithmetic follows ``WorldModelLearner._update_world_model`` with
``wm.wm_structured`` and ``wm.wm_opt=muon``: an update whose gradient norm is
not finite leaves every parameter and optimizer moment unchanged.
"""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import numpy as np
import torch

from imitationlab.algorithms.common.world_model.muon import MuonAdam

# torch.optim.Muon's defaults (torch 2.12).
MUON_MOMENTUM, MUON_EPS, NS_STEPS = 0.95, 1e-7, 5
NS_A, NS_B, NS_C = 3.4445, -4.7750, 2.0315
NORM_EPS = {"in_norm": 1e-2, "out_norm": 1e-4, "inc_norm": 1e-4}


def _linear_indices(params: dict[str, mx.array]) -> list[int]:
    return sorted(
        int(name.split(".")[1])
        for name, value in params.items()
        if name.startswith("net.") and name.endswith(".weight") and value.ndim == 2
    )


def muon_names(params: dict[str, mx.array]) -> list[str]:
    """The hidden Linear weights: every one but the MLP's first and last."""
    return [f"net.{i}.weight" for i in _linear_indices(params)[1:-1]]


def init_state(state_dict: dict[str, Any], *, use_muon: bool = True) -> dict[str, Any]:
    """Learner state from a ``DynamicsModel.state_dict()`` (tensors or arrays)."""
    values = {k: np.asarray(v) for k, v in state_dict.items()}
    params = {
        k: mx.array(v, dtype=mx.float32)
        for k, v in values.items()
        if k.startswith("net.")
    }
    norms = {
        name: {
            "mean": mx.array(values[f"{name}.mean"], dtype=mx.float32),
            "var": mx.array(values[f"{name}.var"], dtype=mx.float32),
            "count": mx.array(values[f"{name}.count"].astype(np.int64)),
            "frozen": mx.array(values[f"{name}.frozen"]),
        }
        for name in NORM_EPS
    }
    return {**optimizer_state(params, use_muon), "norms": norms}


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


def to_state_dict(state: dict[str, Any]) -> dict[str, np.ndarray]:
    """The model's arrays under ``DynamicsModel.state_dict()`` names."""
    out = {k: np.array(v) for k, v in state["params"].items()}
    for name, norm in state["norms"].items():
        out[f"{name}.mean"], out[f"{name}.var"] = (
            np.array(norm["mean"]),
            np.array(norm["var"]),
        )
        out[f"{name}.count"] = np.array(norm["count"], dtype=np.float64)
    return out


def _std(norm, eps):
    return mx.sqrt(norm["var"] + eps**2)


def linear_layers(params, bf16):
    """Build differentiable affine views for one parameter version."""
    layers = []
    for i in _linear_indices(params):
        w, b = params[f"net.{i}.weight"], params[f"net.{i}.bias"]
        if bf16:
            w, b = w.astype(mx.bfloat16), b.astype(mx.bfloat16)
        layers.append((i, w.T, b))
    return layers


def affine(x, wt, bias):
    if wt.dtype == mx.bfloat16:
        return mx.addmm(bias, x.astype(mx.bfloat16), wt).astype(mx.float32)
    return x @ wt + bias


def forward(params, norms, x, bf16: bool = False):
    """Denormalized model output: LayerNorm + SiLU MLP between two normalizers."""
    return forward_with_layers(params, norms, x, linear_layers(params, bf16))


def forward_with_layers(params, norms, x, layers):
    z = (x - norms["in_norm"]["mean"]) / _std(norms["in_norm"], NORM_EPS["in_norm"])
    for i, wt, bias in layers[:-1]:
        z = affine(z, wt, bias)
        z = mx.fast.layer_norm(
            z, params[f"net.{i + 1}.weight"], params[f"net.{i + 1}.bias"], 1e-5
        )
        z = z * mx.sigmoid(z)
    _, wt, bias = layers[-1]
    y = affine(z, wt, bias)
    out = norms["out_norm"]
    return y * _std(out, NORM_EPS["out_norm"]) + out["mean"]


def _update_norm(norm, x, valid, live):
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


def rollout_mask(valid, ended=None):
    """``replay.rollout_mask`` on float (B, k) arrays."""
    if ended is None:
        return mx.cumprod(valid, axis=1)
    went_on = valid * (1 - ended)
    return valid * mx.concatenate(
        (mx.ones_like(valid[:, :1]), mx.cumprod(went_on[:, :-1], axis=1)), axis=1
    )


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
    """Native Muon/Adam arithmetic shared by world model and actor/critic steps."""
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


def _rollout_errors(task, params, norms, win, window, bf16):
    state, context = win["state"][:, 0], win["context"]
    layers = linear_layers(params, bf16)
    errors = []
    for j in range(window):
        out = forward_with_layers(
            params,
            norms,
            task.wm_input(state, win["action"][:, j], context),
            layers,
        )
        state = task.structured_integrate(state, out)
        errors.append(task.state_error(state, win["next_state"][:, j]))
    return mx.stack(errors, axis=1)


def make_update(
    task,
    *,
    window: int,
    mirror_rows: int,
    grad_clip_norm: float = 1.0,
    betas: tuple[float, float] = (0.9, 0.999),
    adam_eps: float = 1e-8,
    norm_freeze_samples: float = 2e8,
    compiled: bool = True,
    bf16: bool = False,
    norm_from_collection: bool = False,
    muon_group: dict | None = None,
    adam_decay: float = 0.0,
):
    """``update(state, batch, lr) -> (state, metrics)`` for one replay batch.

    ``batch`` holds ``state`` (B, k + 1, S), ``action`` (B, k, A), ``context``
    (B, C), ``next_state`` (B, k, S) and float ``valid`` (B, k), with ``ended``
    (B, k) when terminal states are stored. ``task`` supplies the state math
    (``envs.isaaclab.task_model.g1_mlx.G1WorldModelMath``).
    """
    freeze_at = (
        math.ceil(norm_freeze_samples)
        if math.isfinite(norm_freeze_samples)
        else norm_freeze_samples
    )
    step = make_optimizer_step(betas, adam_eps, adam_decay, muon_group, grad_clip_norm)

    def loss_fn(params, norms, scale, win, mask):
        errors = _rollout_errors(task, params, norms, win, window, bf16)
        per = ((errors / scale) ** 2).mean(-1)
        return (per * mask).sum() / mx.maximum(mask[:, 0].sum(), 1.0)

    def update(state, batch, lr, adam_lr=None):
        if adam_lr is None:
            adam_lr = lr
        params, norms = state["params"], state["norms"]
        first, nxt = batch["state"][:, 0], batch["next_state"][:, 0]
        live = norms["out_norm"]["count"] < freeze_at
        features = {
            "in_norm": task.wm_input(first, batch["action"][:, 0], batch["context"]),
            "out_norm": task.structured_targets(first, nxt),
            "inc_norm": task.increment(first, nxt),
        }
        norms = {
            name: _update_norm(norms[name], features[name], batch["valid"][:, 0], live)
            if not norm_from_collection or name == "out_norm"
            else norms[name]
            for name in NORM_EPS
        }
        full = norms["out_norm"]["count"] >= freeze_at
        for name in NORM_EPS:
            if not norm_from_collection or name == "out_norm":
                norms[name]["frozen"] = norms[name]["frozen"] | full
        scale = mx.maximum(
            _std(norms["inc_norm"], NORM_EPS["inc_norm"]), task.increment_floor
        )
        win = task.mirror_window(batch, mirror_rows) if mirror_rows else batch
        mask = rollout_mask(batch["valid"], batch.get("ended"))
        loss, grads = mx.value_and_grad(loss_fn)(params, norms, scale, win, mask)
        new_state, grad_norm = step(state, grads, lr, adam_lr)
        new_state["norms"] = norms
        metrics = {
            "wm/loss": loss,
            "wm/grad_norm": grad_norm,
            "wm/valid_window_frac": mask[:, -1].mean(),
        }
        if "ended" in batch:
            metrics["wm/terminal_frac"] = (mask * batch["ended"]).sum() / mx.maximum(
                mask.sum(), 1.0
            )
        return new_state, metrics

    return mx.compile(update) if compiled else update


class HybridWorldModel:
    """A PyTorch ``DynamicsModel`` on ``mps`` trained by the compiled MLX update.

    Replay windows enter and the updated model returns through DLPack, on the
    GPU. PyTorch's queued work is finished before MLX reads its tensors, and the
    MLX arrays are evaluated and held until PyTorch has copied them.
    """

    def __init__(
        self,
        dynamics,
        task,
        *,
        optimizer,
        norm_from_collection=False,
        bf16: bool = False,
        **options,
    ):
        if next(dynamics.parameters()).device.type != "mps":
            raise ValueError("wm.wm_update_backend=mlx needs the learner on mps.")
        self.window = options["window"]
        self.norm_from_collection = norm_from_collection
        self.params = dict(dynamics.named_parameters())
        self.buffers = dict(dynamics.named_buffers())
        self.adam = optimizer.adam if isinstance(optimizer, MuonAdam) else optimizer
        self.muon = optimizer.muon if isinstance(optimizer, MuonAdam) else None
        self.state = init_state(
            {k: v.detach().cpu().numpy() for k, v in dynamics.state_dict().items()},
            use_muon=self.muon is not None,
        )
        (adam_group,) = self.adam.param_groups
        self._update = make_update(
            task,
            **options,
            bf16=bf16,
            norm_from_collection=norm_from_collection,
            betas=adam_group["betas"],
            adam_eps=adam_group["eps"],
            adam_decay=adam_group["weight_decay"],
            muon_group=self.muon.param_groups[0] if self.muon else None,
        )

        def evaluate(params, norms, win):
            # Native Torch evaluation on MPS uses float32 even during bf16 training.
            errors = _rollout_errors(
                task, params, norms, win, win["action"].shape[1], False
            )
            mask = rollout_mask(win["valid"], win.get("ended"))
            scale = mx.maximum(
                _std(norms["inc_norm"], NORM_EPS["inc_norm"]), task.increment_floor
            )
            return errors, mask, scale

        self._evaluate = mx.compile(evaluate)
        import_moments(self.state, self.params, self.muon, self.adam)
        self._dirty = False
        self._published = None

    def _window_tensors(self, win):
        k = self.window
        batch = {
            "state": win["state"][:, : k + 1],
            "next_state": win["next_state"][:, :k],
            "action": win["action"][:, :k],
            "context": win["context"][:, 0],
            "valid": win["valid"][:, :k].float(),
        }
        if "ended" in win:
            batch["ended"] = win["ended"][:, :k].float()
        return batch

    @torch.no_grad()
    def step_many(self, windows, *, publish=True):
        """One producer fence and one publication for K sequential optimizer updates."""
        if isinstance(windows, dict):
            if not windows["state"].shape[0]:
                return {}
            indices = range(windows["state"].shape[0])
            inputs = windows
        else:
            if not windows:
                return {}
            # Concatenating preserves legacy callers' unequal minibatch sizes.
            batches = [self._window_tensors(win) for win in windows]
            inputs = {k: torch.cat([b[k] for b in batches]) for k in batches[0]}
            indices = []
            offset = 0
            for batch in batches:
                end = offset + batch["state"].shape[0]
                indices.append(slice(offset, end))
                offset = end
        stacked = self._import_windows(inputs)
        state = self._current_state()
        adam_lr = mx.array(float(self.adam.param_groups[0]["lr"]))
        lr = mx.array(float(self.muon.param_groups[0]["lr"])) if self.muon else adam_lr
        rows = []
        for index in indices:
            state, metrics = self._update(
                state, {k: v[index] for k, v in stacked.items()}, lr, adam_lr
            )
            rows.append(metrics)
        metrics = {k: mx.stack([row[k] for row in rows]) for k in rows[0]}
        mx.eval(state, metrics)
        self.state = state
        self._dirty = True
        if publish:
            self.publish_to_torch()
        return {k: torch.from_dlpack(v) for k, v in metrics.items()}

    @staticmethod
    def _import_windows(inputs):
        tensors = {k: v.contiguous() for k, v in inputs.items()}
        torch.mps.synchronize()
        return {k: mx.from_dlpack(v) for k, v in tensors.items()}

    def _current_state(self):
        state = self.state
        if self.norm_from_collection:
            norms = dict(state["norms"])
            for name in ("in_norm", "inc_norm"):
                norms[name] = {
                    k: mx.from_dlpack(self.buffers[f"{name}.{k}"]) for k in norms[name]
                }
            state = {**state, "norms": norms}
        return state

    def evaluate(self, window):
        """Errors, prefix mask and normalization scale from the authoritative weights."""
        batch = self._import_windows(window)
        state = self._current_state()
        result = self._evaluate(state["params"], state["norms"], batch)
        mx.eval(result)
        return tuple(torch.from_dlpack(v) for v in result)

    @torch.no_grad()
    def publish_to_torch(self):
        if not self._dirty:
            return
        for name, v in self.state["params"].items():
            self.params[name].copy_(torch.from_dlpack(v))
        for name, norm in self.state["norms"].items():
            if not self.norm_from_collection or name == "out_norm":
                for k, v in norm.items():
                    self.buffers[f"{name}.{k}"].copy_(torch.from_dlpack(v))
        self._record_publication()
        self._dirty = False

    def _record_publication(self):
        if self._published is None:
            self._published = torch.mps.Event()
        self._published.record()

    def __del__(self):
        # self.state owns the source buffers until MPS has completed its last copy.
        if event := getattr(self, "_published", None):
            event.synchronize()

    def export_optimizer(self):
        """Populate the native optimizer at checkpoint time, including its step devices."""
        export_moments(self.state, self.params, self.muon, self.adam)
        self._record_publication()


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
