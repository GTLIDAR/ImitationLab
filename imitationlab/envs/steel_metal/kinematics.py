"""Fused forward kinematics and its pullback on the learner's MPS stream."""

from functools import lru_cache
from pathlib import Path

import torch

from imitationlab.envs.isaaclab.task_model.g1_kinematics import (
    G1Kinematics,
    G1_ISAACLAB_JOINT_NAMES,
    G1_TRACKED_BODY_NAMES,
)


@lru_cache(maxsize=1)
def _shader():
    wrappers = Path(__file__).with_suffix(".metal")
    include, kernels = wrappers.read_text().split("\n", 1)
    header = wrappers.parent / include.split('"')[1]
    return torch.mps.compile_shader(header.read_text() + "\n" + kernels)


@torch.library.custom_op("imitationlab::fk", mutates_args=(), device_types="mps")
def _tree(
    rows: torch.Tensor, offsets: torch.Tensor, topology: torch.Tensor
) -> torch.Tensor:
    if (
        rows.dtype != torch.float32
        or offsets.dtype != torch.float32
        or topology.dtype != torch.int32
    ):
        raise TypeError(
            "Metal FK requires float32 pose and offset rows and int32 topology"
        )
    count, links = rows.shape[0], offsets.shape[0] + 1
    if rows.ndim != 2 or rows.shape[1] != 18 + 2 * len(G1_ISAACLAB_JOINT_NAMES):
        raise ValueError("Metal FK expects one packed G1 pose and twist per row")
    out = rows.new_empty((count, links, 18))
    if count:
        _shader().fk(
            out,
            rows.contiguous(),
            offsets.contiguous(),
            topology.contiguous(),
            links,
            (rows.shape[1] - 18) // 2,
            count,
            threads=count,
        )
    return out


@_tree.register_fake
def _tree_fake(rows, offsets, topology):
    return rows.new_empty((rows.shape[0], offsets.shape[0] + 1, 18))


@torch.library.custom_op(
    "imitationlab::fk_backward", mutates_args=(), device_types="mps"
)
def _pullback(
    output_grad: torch.Tensor,
    out: torch.Tensor,
    rows: torch.Tensor,
    offsets: torch.Tensor,
    topology: torch.Tensor,
) -> torch.Tensor:
    # The reverse kernel assigns the root and every G1 joint coordinate.
    grad = torch.empty_like(rows, memory_format=torch.contiguous_format)
    if len(rows):
        adjoints = output_grad.clone(memory_format=torch.contiguous_format)
        _shader().fk_backward(
            grad,
            adjoints,
            out,
            rows.contiguous(),
            offsets.contiguous(),
            topology.contiguous(),
            out.shape[1],
            (rows.shape[1] - 18) // 2,
            len(rows),
            threads=len(rows),
        )
    return grad


@_pullback.register_fake
def _pullback_fake(output_grad, out, rows, offsets, topology):
    return rows.new_empty(rows.shape)


def _save_tree(ctx, inputs, output):
    ctx.save_for_backward(output, *inputs)


def _backward(ctx, grad):
    return _pullback(grad, *ctx.saved_tensors), None, None


_tree.register_autograd(_backward, setup_context=_save_tree)


class MetalG1Kinematics(G1Kinematics):
    """Use the same parsed URDF as the portable G1 task math."""

    def __init__(self, device):
        super().__init__()
        if sorted(i for i in self._qpos_index if i >= 0) != list(
            range(len(self.joint_names))
        ):
            raise ValueError("The Metal FK tree must cover every G1 joint exactly once")
        self.register_buffer(
            "offsets",
            torch.cat((self.origin_pos, self.origin_rot.flatten(1), self.axes), -1),
        )
        self.register_buffer(
            "topology",
            torch.tensor(
                list(zip(self._parent_index, self._qpos_index, strict=True)),
                dtype=torch.int32,
            ),
        )
        self.register_buffer(
            "tracked",
            torch.tensor([self.link_index(n) for n in G1_TRACKED_BODY_NAMES]),
            persistent=False,
        )
        self.to(device)

    def forward_with_velocity(
        self,
        root_pos,
        root_rot,
        joint_pos,
        root_lin_vel,
        root_ang_vel,
        joint_vel,
        links,
    ):
        lead = root_pos.shape[:-1]
        rows = torch.cat(
            (
                root_pos,
                root_rot.flatten(-2),
                root_lin_vel,
                root_ang_vel,
                joint_pos,
                joint_vel,
            ),
            -1,
        )
        out = _tree(rows.reshape(-1, rows.shape[-1]), self.offsets, self.topology)
        indices = (
            self.tracked
            if tuple(links) == G1_TRACKED_BODY_NAMES
            else [self.link_index(n) for n in links]
        )
        selected = out[:, indices].reshape(*lead, len(links), 18)
        return (
            selected[..., :3],
            selected[..., 3:12].reshape(*lead, len(links), 3, 3),
            selected[..., 12:15],
            selected[..., 15:],
        )

    def forward(self, root_pos, root_rot, joint_pos, links):
        zeros = torch.zeros_like(root_pos)
        return self.forward_with_velocity(
            root_pos,
            root_rot,
            joint_pos,
            zeros,
            zeros,
            torch.zeros_like(joint_pos),
            links,
        )[:2]
