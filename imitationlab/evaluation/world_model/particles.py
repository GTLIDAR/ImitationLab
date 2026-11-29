"""Summaries of stochastic predictions of the G1 physical state."""

import torch
from torch import Tensor


def mean_state(draws: Tensor) -> Tensor:
    """Average particles (B, P, 71), aligning quaternion signs before averaging."""
    state = draws.mean(dim=1)
    quat = draws[..., 3:7]
    aligned = torch.where((quat * quat[:, :1]).sum(-1, keepdim=True) < 0, -quat, quat)
    q = torch.nn.functional.normalize(aligned.mean(1), dim=-1)
    return torch.cat((state[:, :3], q, state[:, 7:]), dim=-1)


def dispersion(draws: Tensor, mean: Tensor, true: Tensor) -> Tensor:
    """Per-window pelvis and joint variance, squared mean error and interval coverage.

    Pelvis statistics sum the three component variances (m²); joint statistics
    average over the 29 angles (rad²). Coverage is marginal per coordinate.
    """
    values = []
    for sl in (slice(0, 3), slice(13, 42)):
        samples = draws[..., sl]
        variance = samples.var(dim=1, unbiased=True)
        err2 = (mean[..., sl] - true[..., sl]).square()
        low, high = torch.quantile(samples, samples.new_tensor([0.05, 0.95]), dim=1)
        covered = ((low <= true[..., sl]) & (true[..., sl] <= high)).float().mean(-1)
        if sl.start == 0:
            values.extend((variance.sum(-1), err2.sum(-1), covered))
        else:
            values.extend((variance.mean(-1), err2.mean(-1), covered))
    return torch.stack(values, dim=-1)
