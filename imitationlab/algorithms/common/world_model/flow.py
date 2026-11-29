"""Conditional flow matching on normalized structured world-model outputs."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from imitationlab.algorithms.common.world_model.networks import RunningNorm, mlp


class FlowDynamics(nn.Module):
    """Generate one full-period structured target with two Euler steps in flow time."""

    def __init__(
        self, in_dim: int, out_dim: int, hidden: Sequence[int], *, residual: bool
    ):
        super().__init__()
        self.in_norm = RunningNorm(in_dim, eps=1e-2)
        self.out_norm = RunningNorm(out_dim, eps=1e-4)
        self.inc_norm = RunningNorm(out_dim, eps=1e-4)
        self.base = (
            mlp(in_dim, hidden, out_dim, layer_norm=True, zero_out=True)
            if residual
            else None
        )
        self.net = mlp(
            in_dim + out_dim + 1, hidden, out_dim, layer_norm=True, zero_out=True
        )
        self.out_dim = out_dim

    def _velocity(self, x: Tensor, z: Tensor, time: Tensor) -> Tensor:
        return self.net(torch.cat((x, z, time), dim=-1)).float()

    def forward(
        self,
        x: Tensor,
        *,
        bf16: bool = False,
        noise: Tensor | None = None,
        detach_base: bool = False,
        base_only: bool = False,
    ) -> Tensor:
        x = self.in_norm(x)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16 and x.is_cuda):
            base = self.base(x).float() if self.base is not None else None
            if base_only:
                assert base is not None
                y = base
            else:
                z = (
                    x.new_empty((*x.shape[:-1], self.out_dim)).normal_()
                    if noise is None
                    else noise
                )
                time = torch.zeros_like(z[..., :1])
                z = z + 0.5 * self._velocity(x, z, time)
                y = z + 0.5 * self._velocity(x, z, time + 0.5)
                if base is not None:
                    y = y + (base.detach() if detach_base else base)
        return y * self.out_norm.std() + self.out_norm.mean

    def matching_loss(
        self, inputs: Tensor, targets: Tensor, mask: Tensor, *, bf16: bool
    ) -> Tensor:
        """Teacher-forced MSE on valid transitions; base receives only its own rollout loss."""
        x = self.in_norm(inputs)
        target = self.out_norm(targets)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16 and x.is_cuda):
            if self.base is not None:
                target = target - self.base(x).float().detach()
            noise = torch.randn_like(target)
            time = torch.rand_like(target[..., :1])
            velocity = self._velocity(x, torch.lerp(noise, target, time), time)
        errors = (velocity - (target - noise)).square().mean(-1)
        return (errors * mask).sum() / mask.sum().clamp_min(1.0)
