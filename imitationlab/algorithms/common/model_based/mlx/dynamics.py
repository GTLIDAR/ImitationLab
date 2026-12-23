"""The dynamics-model update as one compiled MLX function (Apple silicon).

The eager PyTorch update on MPS spends most of its time between small
operations. Here the normalizer update, the open-loop rollout, its gradient and
the Muon/Adam step are one traced graph. Parameters keep the names of
``DynamicsModel.state_dict()`` so weights move between the two learners.

The arithmetic follows ``ModelBasedLearner._fit_dynamics`` with
``mbrl.dynamics_structured`` and ``mbrl.dynamics_opt=muon``: an update whose gradient norm is
not finite leaves every parameter and optimizer moment unchanged.
"""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import numpy as np
import torch

from imitationlab.algorithms.common.model_based.muon import MuonAdam

from .ops import (
    NORM_EPS,
    optimizer_state,
    precast_params,
    affine_precast,
    update_norm,
    make_optimizer_step,
    import_moments,
    export_moments,
)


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


def forward(params, norms, x, bf16: bool = False, *, layers=None):
    """Denormalized model output: LayerNorm + SiLU MLP between two normalizers."""
    if layers is None:
        layers = precast_params(params, bf16)
    z = (x - norms["in_norm"]["mean"]) / _std(norms["in_norm"], NORM_EPS["in_norm"])
    for i, wt, bias in layers[:-1]:
        z = affine_precast(z, wt, bias)
        z = mx.fast.layer_norm(
            z, params[f"net.{i + 1}.weight"], params[f"net.{i + 1}.bias"], 1e-5
        )
        z = z * mx.sigmoid(z)
    _, wt, bias = layers[-1]
    y = affine_precast(z, wt, bias)
    out = norms["out_norm"]
    return y * _std(out, NORM_EPS["out_norm"]) + out["mean"]


def rollout_mask(valid, ended=None):
    """``replay.rollout_mask`` on float (B, k) arrays."""
    if ended is None:
        return mx.cumprod(valid, axis=1)
    went_on = valid * (1 - ended)
    return valid * mx.concatenate(
        (mx.ones_like(valid[:, :1]), mx.cumprod(went_on[:, :-1], axis=1)), axis=1
    )


def _rollout_errors(task, params, norms, win, window, bf16):
    state, context = win["state"][:, 0], win["context"]
    layers = precast_params(params, bf16)
    errors = []
    for j in range(window):
        out = forward(
            params,
            norms,
            task.dynamics_input(state, win["action"][:, j], context),
            layers=layers,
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
    (``envs.isaaclab.task_model.mlx.G1DynamicsMath``).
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
            "in_norm": task.dynamics_input(
                first, batch["action"][:, 0], batch["context"]
            ),
            "out_norm": task.structured_targets(first, nxt),
            "inc_norm": task.increment(first, nxt),
        }
        norms = {
            name: update_norm(norms[name], features[name], batch["valid"][:, 0], live)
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
            "dynamics/loss": loss,
            "dynamics/grad_norm": grad_norm,
            "dynamics/valid_window_frac": mask[:, -1].mean(),
        }
        if "ended" in batch:
            metrics["dynamics/terminal_frac"] = (
                mask * batch["ended"]
            ).sum() / mx.maximum(mask.sum(), 1.0)
        return new_state, metrics

    return mx.compile(update) if compiled else update


class HybridDynamicsModel:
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
            raise ValueError(
                "mbrl.dynamics_update_backend=mlx needs the learner on mps."
            )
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
