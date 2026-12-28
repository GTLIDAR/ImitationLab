"""Evaluate a paired flat actor in reflection coordinates during BPTT."""

from __future__ import annotations

from functools import partial
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .networks import Actor
from .paired import Paired


# Pair sums and differences have squared row norm two. Use the same
# normalization for a fixed point in both the input and the weights.
_FIXED = 2**0.5


class _Split(torch.autograd.Function):
    """Group signed pairs by sum/difference and fixed points by sign."""

    @staticmethod
    def forward(ctx: Any, x, left, right, sign, even, odd, inverse):
        a = x[:, left]
        b = x[:, right] * sign
        e = torch.cat((a + b, x[:, even] * _FIXED), 1)
        o = torch.cat((a - b, x[:, odd] * _FIXED), 1)
        ctx.save_for_backward(sign, inverse)
        ctx.widths = e.size(1), o.size(1)
        width = max(ctx.widths)
        return torch.stack(
            (F.pad(e, (0, width - e.size(1))), F.pad(o, (0, width - o.size(1))))
        )

    @staticmethod
    def backward(ctx: Any, grad: Tensor):
        # The permutation is bijective. Gather once instead of scattering
        # four indexed gradients into full-width zero-filled buffers.
        sign, inverse = ctx.saved_tensors
        n = sign.numel()
        ne, no = ctx.widths
        e, o = grad[0, :, :n], grad[1, :, :n]
        grouped = torch.cat(
            (
                e + o,
                (e - o) * sign,
                grad[0, :, n:ne] * _FIXED,
                grad[1, :, n:no] * _FIXED,
            ),
            1,
        )
        return grouped[:, inverse], None, None, None, None, None, None


class Parity:
    """Static indices and a differentiable packer. Owns no policy state."""

    def __init__(self, actor: nn.Module, paired: Paired, *, compile_pack: bool):
        if not isinstance(actor, Actor):
            raise TypeError("Parity requires a flat Actor.")
        self.actor = actor
        self.hidden = paired.layers[:-1]
        p, s = paired.p, paired.s
        i = torch.arange(len(p), device=p.device)
        left = i[i < p]
        right = p[left]
        even = i[(p == i) & (s == 1)]
        odd = i[(p == i) & (s == -1)]
        inverse = torch.cat((left, right, even, odd)).argsort()
        self.indices = left, right, s[left], even, odd, inverse
        self.pad = len(p) - len(actor.obs_norm.mean)
        self.pack = (
            torch.compile(self._pack, fullgraph=True, dynamic=False)
            if compile_pack
            else self._pack
        )

    @torch.no_grad()
    def check_weights(self, paired: Paired) -> None:
        """Check the exact redundancy assumed by _pack once after a resume."""
        for i, layer in enumerate(self.hidden):
            first, second = layer.weight.chunk(2)
            expected = (
                first.index_select(1, paired.p) * paired.s
                if i == 0
                else first.roll(first.shape[1] // 2, 1)
            )
            if not torch.equal(second, expected):
                raise ValueError(
                    f"mbrl.actor_parity requires symmetric live weights in layer {i}."
                )

    def _pack(self) -> tuple[Tensor, ...]:
        # The second row block is redundant on the paired subspace. The
        # learner projects the resulting dense gradients before clipping.
        first = self.hidden[0].weight.chunk(2)[0]
        blocks = [_Split.apply(first, *self.indices)]
        for layer in self.hidden[1:]:
            a, b = layer.weight.chunk(2)[0].chunk(2, 1)
            blocks.append(torch.stack((a + b, a - b)))
        return tuple(blocks)

    def rollout(self):
        # Keep blocks in FP32 so repeated backward contributions accumulate
        # in master precision. Their lifetime ends with this rollout.
        return partial(self._forward, self.pack())

    def _forward(
        self, blocks: tuple[Tensor, ...], obs: Tensor, *, bf16: bool
    ) -> Tensor:
        z = self.actor.obs_norm(obs)
        z = _Split.apply(F.pad(z, (0, self.pad)), *self.indices)
        for i, weight in enumerate(blocks):
            if bf16 and z.is_cuda:
                z, weight = z.bfloat16(), weight.bfloat16()
            even, odd = torch.bmm(z, weight.transpose(1, 2)).float().unbind(0)
            # Nonlinearities operate on the original left and right channels.
            ba, bb = self.hidden[i].bias.chunk(2)
            activate = self.actor.net[2 * i + 1]
            a = activate((even + odd) * 0.5 + ba)
            b = activate((even - odd) * 0.5 + bb)
            if i + 1 < len(blocks):
                z = torch.stack((a + b, a - b))
            else:
                z = torch.cat((a, b), 1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16 and z.is_cuda):
            return self.actor.net[-1](z).float()
