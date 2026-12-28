"""MimicNow G1 reset correction adapted to Isaac Lab order and pinned weights.

Derived from MimicNow's self_collision.py and start_state.py (Apache-2.0).
See third_party/mimicnow/README.md for the source revision and modifications.
"""

import hashlib
import io
from pathlib import Path
import sysconfig

import torch
from torch import Tensor, nn

from imitationlab.paths import REPO_ROOT

from .g1_kinematics import G1_ISAACLAB_JOINT_NAMES

_WEIGHTS = REPO_ROOT / "third_party/mimicnow/leg_gap_net.pt"
if not _WEIGHTS.is_file():
    _WEIGHTS = (
        Path(sysconfig.get_path("data")) / "share/imitationlab/mimicnow/leg_gap_net.pt"
    )
_SHA256 = "84d78c5c14b053a59f7680de97bd5c6fe6f0e476216e9f218cd659ec96287a9e"
_SDK_LEGS = tuple(
    f"{side}_{joint}_joint"
    for side in ("left", "right")
    for joint in (
        "hip_pitch",
        "hip_roll",
        "hip_yaw",
        "knee",
        "ankle_pitch",
        "ankle_roll",
    )
)


class _LegGapNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Avoid consuming the training RNG for parameters replaced by the checkpoint.
        with torch.device("meta"):
            self.register_buffer("lo", torch.empty(12))
            self.register_buffer("span", torch.empty(12))
            self.net = nn.Sequential(
                nn.Linear(36, 384),
                nn.SiLU(),
                nn.Linear(384, 384),
                nn.SiLU(),
                nn.Linear(384, 384),
                nn.SiLU(),
                nn.Linear(384, 1),
            )
        data = _WEIGHTS.read_bytes()
        if hashlib.sha256(data).hexdigest() != _SHA256:
            raise ValueError(
                f"MimicNow leg-gap weights failed SHA-256 verification at {_WEIGHTS}"
            )
        checkpoint = torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")
        self.load_state_dict(checkpoint["state"], assign=True)
        self.requires_grad_(False)

    def forward(self, q: Tensor) -> Tensor:
        x = (q - self.lo) / self.span * 2 - 1
        return self.net(torch.cat((x, q.sin(), q.cos()), -1)).squeeze(-1) * 0.05

    def value_and_grad(self, q: Tensor) -> tuple[Tensor, Tensor]:
        """Return estimated gap in metres and its input gradient without autograd."""
        x = (q - self.lo) / self.span * 2 - 1
        sin, cos = q.sin(), q.cos()
        h = torch.cat((x, sin, cos), -1)
        pre = []
        for i in (0, 2, 4):
            z = self.net[i](h)
            pre.append(z)
            h = self.net[i + 1](z)
        gap = self.net[6](h).squeeze(-1) * 0.05
        grad = self.net[6].weight.expand_as(h)
        for i, z in zip((4, 2, 0), reversed(pre), strict=True):
            s = z.sigmoid()
            grad = (grad * (s * (1 + z * (1 - s)))) @ self.net[i].weight
        dx, ds, dc = grad.split(12, -1)
        return gap, 0.05 * (dx * 2 / self.span + ds * cos - dc * sin)


class G1LegClearance(nn.Module):
    """MimicNow actor cost, in units of the task's best single-step reward."""

    def __init__(self, scale: float, margin: float) -> None:
        super().__init__()
        self.register_buffer(
            "leg",
            torch.tensor([G1_ISAACLAB_JOINT_NAMES.index(name) for name in _SDK_LEGS]),
        )
        self.net = _LegGapNet()
        self.scale, self.margin = scale, margin

    def forward(self, state: Tensor) -> Tensor:
        q = state[..., 13:42].index_select(-1, self.leg)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=q.is_cuda):
            gap = self.net(q.float()).float()
        return self.scale * ((self.margin - gap) / self.margin).clamp(0.0, 3.0)


class G1LegSeparator:
    """Project close reset poses using 29 joint limits in Isaac Lab order."""

    def __init__(self, lower: Tensor, upper: Tensor, gap: float = 0.01) -> None:
        self.leg_idx = torch.tensor(
            [G1_ISAACLAB_JOINT_NAMES.index(name) for name in _SDK_LEGS],
            device=lower.device,
        )
        self.lo, self.hi = lower[self.leg_idx].float(), upper[self.leg_idx].float()
        self.net = _LegGapNet().to(lower.device).eval()
        self.gap = float(gap)
        self.steps = 12
        # Bound the joint-space norm when the learned gap has a shallow gradient.
        self.max_step = 0.12
        self.target_gap = self.gap + 0.002

    def leg_gap(self, q: Tensor) -> Tensor:
        return self.net(q[..., self.leg_idx].float())

    @torch.no_grad()
    def separate(self, q: Tensor) -> tuple[Tensor, Tensor]:
        """Return corrected poses and which rows were below the initial threshold."""
        moved = self.leg_gap(q) < self.gap
        rows = moved.nonzero().flatten()
        if not rows.numel():
            return q, moved
        indices = (rows[:, None], self.leg_idx[None, :])
        legs = q[indices].float()
        for _ in range(self.steps):
            gap, grad = self.net.value_and_grad(legs)
            need = (self.target_gap - gap).clamp_min(0)
            norm2 = grad.square().sum(-1).clamp_min(1e-6)
            scale = torch.minimum(need / norm2, self.max_step * norm2.rsqrt())
            legs = (legs + scale[:, None] * grad).clamp(self.lo, self.hi)
        out = q.clone()
        out[indices] = legs.to(q.dtype)
        return out, moved
