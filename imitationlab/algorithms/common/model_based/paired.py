"""Project a dense G1 actor onto its reflection-equivariant subspace."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def halves(x: Tensor) -> Tensor:
    return x.roll(x.shape[0] // 2, 0)


def pair_hidden(x: Tensor) -> Tensor:
    return x.roll((x.shape[0] // 2, x.shape[1] // 2), (0, 1))


class Paired:
    """Enforce left-right reflection equivariance on a G1 actor MLP.

    Mirroring swaps the two halves of every hidden layer. The Linear layers are found
    in registration order at any depth: the first reads the observation, the last
    writes the action and the others map hidden to hidden. Elementwise activations
    commute with the swap.
    """

    @torch.no_grad()
    def __init__(
        self, actor: nn.Module, reflection: tuple[Tensor, Tensor, Tensor, Tensor]
    ) -> None:
        self.norm = actor.obs_norm
        self.layers: list[nn.Linear] = [
            layer for layer in actor.net.modules() if isinstance(layer, nn.Linear)
        ]
        first, last = self.layers[0], self.layers[-1]
        in_dim = first.weight.shape[1]
        out_dim = last.weight.shape[0]
        p, s, q, t = reflection
        if in_dim < len(p) or out_dim < len(q) or len(self.norm.mean) != len(p):
            raise ValueError("Actor dimensions do not match the task reflection.")
        if not all(layer.weight.shape[0] % 2 == 0 for layer in self.layers[:-1]):
            raise ValueError("Paired actor requires even hidden layer widths.")
        dev = first.weight.device

        def pad(perm, sign, width):
            # Padding columns on a tensor-core boundary map to themselves.
            extra = torch.arange(len(perm), width, device=dev)
            return (
                torch.cat((perm.to(dev), extra)),
                torch.cat((sign.to(dev), sign.new_ones(len(extra), device=dev))),
            )

        self.p, self.s = pad(p, s, in_dim)
        self.q, self.t = pad(q, t, out_dim)
        self.project(False)

    @torch.no_grad()
    def normalize(self) -> None:
        mu, var = self.norm.mean, self.norm.var
        p = self.p[: len(mu)]
        partner = mu[p] * self.s[: len(mu)]
        var.copy_((var + var[p]) * 0.5 + ((mu - partner) * 0.5).square())
        mu.copy_((mu + partner) * 0.5)

    @torch.no_grad()
    def project(self, grad: bool) -> None:
        for i, layer in enumerate(self.layers):
            w, b = (
                (layer.weight.grad, layer.bias.grad)
                if grad
                else (layer.weight, layer.bias)
            )
            if w is None or b is None:
                continue
            if i == 0:
                other = halves(w).index_select(1, self.p) * self.s
            elif i == len(self.layers) - 1:
                other = (
                    w.index_select(0, self.q).roll(w.shape[1] // 2, 1) * self.t[:, None]
                )
            else:
                other = pair_hidden(w)
            # Retain initial weight variance, then use orthogonal projection for gradients.
            w.add_(other).mul_(0.5 if grad else 2**-0.5)
            partner = b[self.q] * self.t if i == len(self.layers) - 1 else halves(b)
            b.add_(partner).mul_(0.5)

    def gradients(self) -> None:
        self.project(True)

    @torch.no_grad()
    def hidden(self) -> None:
        # Muon's low precision reductions can break exact permutation symmetry.
        for layer in self.layers[1:-1]:
            w = layer.weight
            w.add_(pair_hidden(w)).mul_(0.5)
