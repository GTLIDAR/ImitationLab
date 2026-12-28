# ``EncDecActor`` is adapted from NDM Gym (https://github.com/Frank-ZY-Dou/ndm-gym @ 05ea9f3: ``TrackingPolicy`` in
# ndm_gym/policies/tracking_policy.py), under the MIT License:
#
# Copyright (c) 2026 NDM Gym Contributors
# Copyright (c) 2026 ETH Zurich, Chong Zhang
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Networks of the model-based BPTT agent."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class RunningNorm(nn.Module):
    """Running mean / std of a feature vector, updated explicitly.

    ``update`` uses the parallel (Chan) merge; ``freeze`` stops updates. The
    statistics are buffers, so they travel with ``state_dict``.
    """

    def __init__(self, dim: int, eps: float = 1e-2) -> None:
        super().__init__()
        self.eps = float(eps)
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros((), dtype=torch.float64))
        self.register_buffer("frozen", torch.zeros((), dtype=torch.bool))

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        if self.count.dtype == torch.int64:
            destination[prefix + "count"] = self.count.cpu().double()

    def _load_from_state_dict(self, state_dict, prefix, *args):
        key = prefix + "count"
        if key in state_dict and self.count.dtype == torch.int64:
            state_dict = {**state_dict, key: state_dict[key].long()}
        super()._load_from_state_dict(state_dict, prefix, *args)

    @torch.no_grad()
    def update(self, x: Tensor) -> None:
        if bool(self.frozen):
            return
        x = x.reshape(-1, x.shape[-1]).float()
        n = x.shape[0]
        if n == 0:
            return
        bmean = x.mean(0)
        bvar = x.var(0, unbiased=False)
        tot = self.count + n
        delta = bmean - self.mean
        w = n / tot
        self.mean += (delta * w).to(self.mean.dtype)
        m2 = self.var * self.count + bvar * n + delta.square() * (self.count * w)
        self.var.copy_((m2 / tot).to(self.var.dtype))
        self.count.copy_(tot)

    def std(self) -> Tensor:
        return (self.var + self.eps**2).sqrt()

    def forward(self, x: Tensor) -> Tensor:
        return (x - self.mean) / self.std()


ACTIVATIONS: dict[str, Callable[[], nn.Module]] = {
    "elu": nn.ELU,
    "silu": nn.SiLU,
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
}


def activation(name: str) -> Callable[[], nn.Module]:
    """Activation constructor by configured name."""
    try:
        return ACTIVATIONS[name.lower()]
    except KeyError:
        msg = f"unknown activation {name!r}; one of {sorted(ACTIVATIONS)}"
        raise ValueError(msg) from None


def _align16(dim: int) -> int:
    """Round ``dim`` up to a multiple of 16 for tensor-core alignment."""
    return ((dim + 15) // 16) * 16


class AlignedLinear(nn.Linear):
    """``nn.Linear`` backed by multiple-of-16 padded weights for tensor cores.

    Inputs of width ``logical_in`` are zero-padded to ``padded_in`` (pre-padded
    inputs of width ``padded_in`` pass through without copying). Outputs are
    sliced to ``logical_out``. Padding rows/columns are initialized to zero and
    receive zero gradient, keeping math and optimizer updates identical to
    ``nn.Linear(in_features, out_features)``. Checkpoints store and load the
    unpadded logical tensors.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        pad_in: int | None = None,
        pad_out: int | None = None,
    ) -> None:
        self.logical_in = int(in_features)
        self.logical_out = int(out_features)
        self.padded_in = int(pad_in) if pad_in is not None else self.logical_in
        self.padded_out = int(pad_out) if pad_out is not None else self.logical_out
        if self.padded_in < self.logical_in or self.padded_out < self.logical_out:
            msg = (
                f"AlignedLinear padding ({self.padded_in}, {self.padded_out}) must be "
                f">= logical ({self.logical_in}, {self.logical_out})"
            )
            raise ValueError(msg)
        super().__init__(self.padded_in, self.padded_out, bias=bias)
        self._init_logical_parameters()

    def _init_logical_parameters(self) -> None:
        # Match nn.Linear.reset_parameters() using logical_in as fan_in.
        with torch.no_grad():
            self.weight.zero_()
            nn.init.kaiming_uniform_(
                self.weight[: self.logical_out, : self.logical_in], a=5**0.5
            )
            if self.bias is not None:
                self.bias.zero_()
                bound = 1.0 / (self.logical_in**0.5) if self.logical_in > 0 else 0.0
                nn.init.uniform_(self.bias[: self.logical_out], -bound, bound)

    def forward(self, input: Tensor) -> Tensor:  # noqa: A002
        if self.padded_in > self.logical_in and input.shape[-1] == self.logical_in:
            input = F.pad(input, (0, self.padded_in - self.logical_in))
        out = F.linear(input, self.weight, self.bias)
        if self.padded_out > self.logical_out:
            out = out[..., : self.logical_out]
        return out

    def _save_to_state_dict(self, destination, prefix, keep_vars) -> None:
        super()._save_to_state_dict(destination, prefix, keep_vars)
        w_key = prefix + "weight"
        if w_key in destination:
            destination[w_key] = destination[w_key][
                : self.logical_out, : self.logical_in
            ]
        b_key = prefix + "bias"
        if b_key in destination and destination[b_key] is not None:
            destination[b_key] = destination[b_key][: self.logical_out]

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        w_key = prefix + "weight"
        b_key = prefix + "bias"
        if w_key in state_dict:
            w = state_dict[w_key]
            if w.shape == (self.logical_out, self.logical_in) and w.shape != (
                self.padded_out,
                self.padded_in,
            ):
                state_dict = dict(state_dict)
                padded_w = w.new_zeros((self.padded_out, self.padded_in))
                padded_w[: self.logical_out, : self.logical_in].copy_(w)
                state_dict[w_key] = padded_w
        if b_key in state_dict and state_dict[b_key] is not None:
            b = state_dict[b_key]
            if b.shape == (self.logical_out,) and b.shape != (self.padded_out,):
                state_dict = dict(state_dict)
                padded_b = b.new_zeros((self.padded_out,))
                padded_b[: self.logical_out].copy_(b)
                state_dict[b_key] = padded_b
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )


def _make_linear(in_dim: int, out_dim: int, *, align_dims: bool = False) -> nn.Linear:
    if not align_dims:
        return nn.Linear(in_dim, out_dim)
    pad_in = _align16(in_dim) if in_dim % 16 != 0 else in_dim
    pad_out = _align16(out_dim) if out_dim > 1 and out_dim % 16 != 0 else out_dim
    if pad_in == in_dim and pad_out == out_dim:
        return nn.Linear(in_dim, out_dim)
    return AlignedLinear(in_dim, out_dim, pad_in=pad_in, pad_out=pad_out)


def mlp(
    in_dim: int,
    hidden: Sequence[int],
    out_dim: int,
    *,
    act: Callable[[], nn.Module] = nn.SiLU,
    layer_norm: bool = False,
    out_gain: float = 1.0,
    zero_out: bool = False,
    align_dims: bool = False,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for i, h in enumerate(hidden):
        if align_dims and i == 0 and d % 16 != 0:
            layers.append(AlignedLinear(d, h, pad_in=_align16(d), pad_out=h))
        else:
            layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    last = _make_linear(
        d,
        out_dim,
        align_dims=align_dims and (not hidden or (out_dim > 1 and out_dim % 16 != 0)),
    )
    if zero_out:
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
    elif out_gain != 1.0:
        with torch.no_grad():
            last.weight.mul_(out_gain)
            last.bias.zero_()
    layers.append(last)
    return nn.Sequential(*layers)


class DynamicsModel(nn.Module):
    """f(features(s), a, xi) -> normalized increment; LayerNorm + SiLU MLP.

    Inputs and increments are scaled by running normalizers; the last layer is
    zero, so the untrained model predicts the mean increment.

    ``structured`` (``mbrl.dynamics_structured``): the outputs are the task's semi-implicit
    targets, which ``out_norm`` fits, and ``inc_norm`` fits the plain increments,
    whose scale divides the fit's state error (NDM Gym's
    ``SemiImplicitIncrementDynamics``). Only then is ``inc_norm`` a buffer, so a
    default model keeps its ``state_dict`` keys.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden: Sequence[int],
        *,
        structured: bool = False,
        align_dims: bool = False,
    ) -> None:
        super().__init__()
        self.in_norm = RunningNorm(in_dim, eps=1e-2)
        self.out_norm = RunningNorm(out_dim, eps=1e-4)
        self.net = mlp(
            in_dim,
            hidden,
            out_dim,
            layer_norm=True,
            zero_out=True,
            align_dims=align_dims,
        )
        self.structured = bool(structured)
        if self.structured:
            self.inc_norm = RunningNorm(out_dim, eps=1e-4)

    def forward(self, x: Tensor, *, bf16: bool = False) -> Tensor:
        """Denormalized increment."""
        z = self.in_norm(x)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16 and z.is_cuda):
            y = self.net(z)
        return y.float() * self.out_norm.std() + self.out_norm.mean


class Actor(nn.Module):
    """Deterministic actor over normalized features."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden: Sequence[int],
        out_gain: float,
        act: str = "elu",
        *,
        align_dims: bool = False,
    ) -> None:
        super().__init__()
        self.obs_norm = RunningNorm(in_dim, eps=1e-2)
        self.net = mlp(
            in_dim,
            hidden,
            out_dim,
            act=activation(act),
            out_gain=out_gain,
            align_dims=align_dims,
        )

    def forward(self, obs: Tensor, *, bf16: bool = False) -> Tensor:
        z = self.obs_norm(obs)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16 and z.is_cuda):
            a = self.net(z)
        return a.float()

    def muon_mlps(self) -> list[nn.Module]:
        """The MLPs whose hidden matrices Muon updates (``mbrl.actor_opt=muon``)."""
        return [self.net]


class EncDecActor(nn.Module):
    """``mbrl.actor_arch=enc_dec``: NDM Gym's ``TrackingPolicy`` (paper Table A.4), ported
    from ``ndm_gym/policies/tracking_policy.py`` at ``05ea9f3`` under the MIT License
    (the notice heads this file).

    The last ``goal_dim`` columns of the normalized input, the goal, pass an encoder
    to a latent bounded by tanh; a decoder maps (latent, the normalized rest, the
    proprio history) to the action. Both MLPs have the ``hidden`` widths; the
    decoder's last layer has the gain ``out_gain`` and no bias. The input normalizer
    is this module's one per-column statistic, as for ``Actor``, where NDM Gym keeps
    one per-frame statistic for all history slots and one for the goal.
    ``net.enc`` and ``net.dec`` are the two MLPs.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        goal_dim: int,
        hidden: Sequence[int],
        latent_dim: int,
        out_gain: float,
        act: str = "elu",
    ) -> None:
        super().__init__()
        if not 0 < goal_dim < in_dim:
            msg = f"EncDecActor splits {in_dim} input columns; a goal of {goal_dim} leaves no other input."
            raise ValueError(msg)
        self.split = in_dim - goal_dim
        self.obs_norm = RunningNorm(in_dim, eps=1e-2)
        a = activation(act)
        self.net = nn.ModuleDict(
            {
                "enc": mlp(goal_dim, hidden, latent_dim, act=a),
                "dec": mlp(
                    latent_dim + self.split, hidden, out_dim, act=a, out_gain=out_gain
                ),
            }
        )

    def forward(self, obs: Tensor, *, bf16: bool = False) -> Tensor:
        z = self.obs_norm(obs)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16 and z.is_cuda):
            latent = torch.tanh(self.net.enc(z[..., self.split :]).float())
            a = self.net.dec(torch.cat((latent, z[..., : self.split]), -1))
        return a.float()

    def muon_mlps(self) -> list[nn.Module]:
        """Each MLP's own hidden matrices: the encoder's last and the decoder's first
        layer are the input and output layers of their MLPs."""
        return [self.net.enc, self.net.dec]


ACTOR_ARCHS = ("flat", "enc_dec")


def build_actor(
    arch: str,
    in_dim: int,
    out_dim: int,
    hidden: Sequence[int],
    out_gain: float,
    act: str = "elu",
    *,
    goal_dim: int | None = None,
    latent_dim: int = 32,
    align_dims: bool = False,
) -> nn.Module:
    """The actor of ``mbrl.actor_arch``: ``Actor`` (``flat``) or ``EncDecActor``."""
    if arch == "flat":
        return Actor(in_dim, out_dim, hidden, out_gain, act, align_dims=align_dims)
    if arch == "enc_dec":
        if goal_dim is None:
            msg = "mbrl.actor_arch=enc_dec needs the goal's width (the task's policy_goal_dim)."
            raise ValueError(msg)
        return EncDecActor(in_dim, out_dim, goal_dim, hidden, latent_dim, out_gain, act)
    msg = f"mbrl.actor_arch must be one of {ACTOR_ARCHS}, got {arch!r}."
    raise ValueError(msg)


class Critic(nn.Module):
    """State-value MLP with a running input normalizer.

    ``forward`` maps critic features ``(..., in_dim)`` to values ``(...)`` in
    float32; ``bf16`` runs the MLP under bfloat16 autocast on CUDA.
    """

    def __init__(
        self, in_dim: int, hidden: Sequence[int], act: str = "elu", *, out_dim: int = 1
    ) -> None:
        super().__init__()
        self.obs_norm = RunningNorm(in_dim, eps=1e-2)
        self.net = mlp(
            in_dim, hidden, out_dim, act=activation(act), align_dims=out_dim > 1
        )

    @torch.no_grad()
    def bf16_fit_inputs(self, obs: Tensor) -> Tensor:
        """Cache detached regression rows at the first linear layer's input precision.

        When the first layer is an ``AlignedLinear``, the returned rows are
        already zero-padded to ``padded_in`` so every fit epoch avoids padding.
        """
        first = self.net[0]
        logical_in = obs.shape[-1]
        padded_in = (
            first.padded_in
            if isinstance(first, AlignedLinear) and first.padded_in > logical_in
            else logical_in
        )
        if padded_in > logical_in:
            rows = torch.zeros(
                *obs.shape[:-1], padded_in, device=obs.device, dtype=torch.bfloat16
            )
            dst_view = rows[..., :logical_in]
        else:
            rows = torch.empty_like(obs, dtype=torch.bfloat16)
            dst_view = rows
        # Keep the fp32 subtraction and division temporaries bounded at long horizons.
        for src, dst in zip(obs.split(8192), dst_view.split(8192), strict=True):
            dst.copy_(self.obs_norm(src))
        return rows

    def forward(self, obs: Tensor, *, bf16: bool = False) -> Tensor:
        return self.forward_normalized(self.obs_norm(obs), bf16=bf16)

    def forward_normalized(self, z: Tensor, *, bf16: bool = False) -> Tensor:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16 and z.is_cuda):
            v = self.net(z)
        return v.float().squeeze(-1)


class HistogramCritic(Critic):
    """HL-Gauss regression for scalar returns with fixed symmetric support."""

    limit = 4.0
    bins = 64

    def __init__(
        self,
        in_dim: int,
        hidden: Sequence[int],
        act: str = "elu",
    ) -> None:
        super().__init__(in_dim, hidden, act, out_dim=self.bins)
        edges = torch.linspace(-self.limit, self.limit, self.bins + 1)
        self.register_buffer("edges", edges, persistent=False)
        self.register_buffer(
            "centers", (edges[1:] + edges[:-1]) * 0.5, persistent=False
        )

    def forward_normalized(self, z: Tensor, *, bf16: bool = False) -> Tensor:
        logits = super().forward_normalized(z, bf16=bf16)
        return (logits.softmax(-1) * self.centers).sum(-1)

    def labels(self, targets: Tensor) -> Tensor:
        # Integrate a truncated Gaussian over each bin, renormalizing at the edges.
        sigma = 0.75 * (2 * self.limit / self.bins)
        delta = self.edges - targets.detach().clamp(-self.limit, self.limit).unsqueeze(
            -1
        )
        cdf = torch.erf(delta / (math.sqrt(2) * sigma))
        return (cdf[..., 1:] - cdf[..., :-1]) / (cdf[..., -1:] - cdf[..., :1])

    def histogram_loss(
        self, cobs: Tensor, targets: Tensor, idx: Tensor, normalized: bool, bf16: bool
    ) -> Tensor:
        z = cobs.index_select(0, idx)
        if not normalized:
            z = self.obs_norm(z)
        logits = super().forward_normalized(z, bf16=bf16)
        labels = self.labels(targets.index_select(0, idx))
        return -(labels * logits.log_softmax(-1)).sum(-1).mean()
