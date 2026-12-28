"""Masked row gather for reference rows held in host-mapped memory."""

from __future__ import annotations


import torch

try:  # Triton ships with CUDA builds of torch.
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only installs
    triton = None
    tl = None

# The packed reference store keeps quaternions scalar-first; Isaac Lab 3.0 is
# scalar-last.
_WXYZ_TO_XYZW = (1, 2, 3, 0)


if triton is not None:

    @triton.jit
    def _masked_row_gather_kernel(
        src, idx, mask, dst, width, BLOCK: tl.constexpr
    ):  # pragma: no cover - exercised on GPU
        row = tl.program_id(0)
        if tl.load(mask + row) == 0:
            return
        src_row = tl.load(idx + row).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        keep = cols < width
        values = tl.load(src + src_row * width + cols, mask=keep)
        tl.store(dst + row.to(tl.int64) * width + cols, values, mask=keep)


def masked_row_gather_(
    dst: torch.Tensor, src: torch.Tensor, indices: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """``dst[i] = src[indices[i]]`` for rows with ``mask[i]``; others untouched.

    ``src`` may be a CUDA alias of host-mapped memory: only masked rows cross
    PCIe. Values are copied bit for bit.
    """
    if dst.ndim != 2 or src.ndim != 2 or dst.shape[1] != src.shape[1]:
        raise ValueError("masked_row_gather_ needs [N, W] dst and [R, W] src.")
    if not (dst.is_contiguous() and src.is_contiguous()):
        raise ValueError("masked_row_gather_ needs contiguous buffers.")
    if triton is None or not dst.is_cuda:
        gathered = torch.index_select(src, 0, indices.to(torch.long))
        torch.where(mask.unsqueeze(-1), gathered, dst, out=dst)
        return dst
    width = int(dst.shape[1])
    block = max(16, triton.next_power_of_2(width))
    _masked_row_gather_kernel[(int(dst.shape[0]),)](
        src,
        indices.to(torch.long),
        mask.to(torch.uint8),
        dst,
        width,
        BLOCK=block,
    )
    return dst


__all__ = ["masked_row_gather_"]
