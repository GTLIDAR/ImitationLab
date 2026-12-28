"""Shared motion row storage and episode timing."""

import torch


def storage_options(mode, size):
    if mode not in ("resident", "host_mapped", "windowed"):
        raise ValueError(f"Unknown motion_storage {mode!r}")
    if size < 0:
        raise ValueError("library_env_window must be nonnegative")
    return mode in ("host_mapped", "windowed"), size or (
        64 if mode == "windowed" else 0
    )


def episode_frame(start, length, last, out=None):
    if out is None:
        return torch.minimum(start + length, last)
    out.copy_(length).add_(start)
    return torch.minimum(out, last, out=out)


class MotionWindow:
    """Device chunks in world order. Absolute frames address them via mutable offsets."""

    def __init__(self, starts, lengths, fields, worlds, size, lookahead):
        if size <= lookahead:
            raise ValueError(f"library_env_window must exceed lookahead {lookahead}")
        device = starts.device
        self.starts, self.lengths = starts.long(), lengths.long()
        self.size, self.lookahead = size, lookahead
        self.source = fields
        self.fields = {
            key: value.new_empty((worlds * size, *value.shape[1:]))
            for key, value in fields.items()
        }
        self.slots = torch.arange(worlds, device=device)
        self.steps = torch.arange(size, device=device)
        self.rank = torch.full_like(self.slots, -1)
        self.base = torch.zeros_like(self.slots)
        self.rows = torch.zeros(worlds * size, device=device, dtype=torch.long)
        self.offset = torch.zeros_like(self.slots, dtype=torch.int32)
        self.length = torch.zeros_like(self.offset)

    def advance(self, rank, frame, mask=None):
        if self.rank.is_cuda:
            from ._refill import advance_packed

            if advance_packed(self, rank, frame, mask):
                return

        from imitationlab.envs.isaaclab.envs.graph_step.reference_frame import (
            masked_row_gather_,
        )

        rank, frame = rank.long(), frame.long()
        length = self.lengths[rank]
        frame = frame.clamp_min(0).minimum(length - 1)
        if mask is None:
            mask = (
                (rank != self.rank)
                | (frame < self.base)
                | (frame - self.base >= self.size - self.lookahead)
            )
        rows = self.starts[rank, None] + (frame[:, None] + self.steps).minimum(
            length[:, None] - 1
        )
        selected = mask[:, None].expand_as(rows).reshape(-1)
        rows = rows.reshape(-1)
        for key, value in self.source.items():
            if not value.is_contiguous():
                dst = self.fields[key]
                keep = selected.view(-1, *([1] * (value.ndim - 1)))
                torch.where(keep, value.index_select(0, rows), dst, out=dst)
                continue
            masked_row_gather_(
                self.fields[key].view(len(self.rows), -1),
                value.view(len(value), -1),
                rows,
                selected,
            )
        torch.where(selected, rows, self.rows, out=self.rows)
        torch.where(mask, frame, self.base, out=self.base)
        torch.where(mask, rank, self.rank, out=self.rank)
        self.offset.copy_(self.slots * self.size - self.base)
        self.length.copy_(self.lengths[self.rank])


class MotionStorage:
    """Own host registrations for the lifetime of all live reference views."""

    def __init__(self, mode, size, device):
        self.mapped, self.size = storage_options(mode, size)
        self.device = torch.device(device)
        self.registrations = []
        if mode == "host_mapped" and self.device.type != "cuda":
            raise ValueError("host_mapped motion storage requires CUDA")

    def store(self, value):
        if self.mapped and self.device.type == "cuda":
            from imitationlab.envs.isaaclab.envs.host_mapped import HostMappedTensor

            mapping = HostMappedTensor(value.contiguous().cpu(), self.device)
            self.registrations.append(mapping)
            return mapping.device_view
        return value.contiguous()
