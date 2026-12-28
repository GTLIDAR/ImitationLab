"""Conditional refill for a single packed state bank, one program per world."""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only torch
    triton = None


def advance_packed(window, rank, frame, mask):
    """Return False for layouts that need the general masked row gather."""
    src = window.source.get("states")
    if (
        triton is None
        or len(window.source) != 1
        or src is None
        or not src.is_cuda
        or src.dtype != torch.float32
        or src.ndim != 2
        or not src.is_contiguous()
        # Bound the statically unrolled copy to eight tiles.
        or not 0 < window.size * src.shape[1] <= 8 * _TILE
        or src.device != window.rank.device
        or not window.starts.is_contiguous()
        or not window.lengths.is_contiguous()
        or any(
            x.device != src.device
            or x.shape != window.rank.shape
            or x.layout != torch.strided
            for x in (rank, frame, mask)
            if x is not None
        )
        or any(
            x.dtype not in (torch.int32, torch.int64, torch.float32)
            for x in (rank, frame)
        )
        or (mask is not None and mask.dtype != torch.bool)
    ):
        return False
    _launch(window, rank, frame, mask)
    return True


_TILE = 1024


def _launch(window, rank, frame, mask):
    src = window.source["states"]
    _advance[(len(window.rank),)](
        src,
        window.fields["states"],
        window.starts,
        window.lengths,
        rank,
        frame,
        mask,
        window.rank,
        window.base,
        window.rows,
        window.offset,
        window.length,
        len(window.starts),
        window.size,
        src.shape[1],
        rank.stride(0),
        frame.stride(0),
        0 if mask is None else mask.stride(0),
        window.size - window.lookahead,
        triton.next_power_of_2(window.size),
        _TILE,
        num_warps=4,
    )


if triton is not None:

    @triton.jit(debug=True)
    def _advance(
        src,
        dst,
        starts,
        lengths,
        rank,
        frame,
        mask,
        prev,
        base,
        rows,
        offset,
        length,
        N: tl.constexpr,
        K: tl.constexpr,
        WIDTH: tl.constexpr,
        RANK_STRIDE: tl.constexpr,
        FRAME_STRIDE: tl.constexpr,
        MASK_STRIDE: tl.constexpr,
        LIMIT: tl.constexpr,
        ROW_BLOCK: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        i = tl.program_id(0)
        r = tl.load(rank + i * RANK_STRIDE).to(tl.int64)
        # Match torch's signed indexing, including the initial rank of -1.
        j = tl.where(r < 0, r + N, r)
        tl.device_assert((j >= 0) & (j < N), "invalid motion rank")
        if (j < 0) | (j >= N):
            return
        size = tl.load(lengths + j)
        f = tl.load(frame + i * FRAME_STRIDE).to(tl.int64)
        f = tl.minimum(tl.maximum(f, 0), size - 1)
        old = tl.load(prev + i)
        b = tl.load(base + i)
        if mask is None:
            refill = (r != old) | (f < b) | (f - b >= LIMIT)
        else:
            refill = tl.load(mask + i * MASK_STRIDE) != 0
        slot = i.to(tl.int64) * K
        if not refill:
            # Even a masked first call publishes offsets and lengths for all worlds.
            tl.store(offset + i, slot - b)
            tl.store(length + i, tl.load(lengths + tl.where(old < 0, old + N, old)))
            return

        first = tl.load(starts + j) + f
        last = size - 1 - f
        step = tl.arange(0, ROW_BLOCK)
        tl.store(rows + slot + step, first + tl.minimum(step, last), step < K)
        tl.store(prev + i, r)
        tl.store(base + i, f)
        tl.store(offset + i, slot - f)
        tl.store(length + i, size)
        # Consecutive floats coalesce mapped reads. Repeat the last full row at the tail.
        for t in tl.static_range(0, tl.cdiv(K * WIDTH, BLOCK)):
            a = t * BLOCK + tl.arange(0, BLOCK)
            index = tl.where(a < (last + 1) * WIDTH, a, last * WIDTH + a % WIDTH)
            data = tl.load(src + first * WIDTH + index, a < K * WIDTH)
            tl.store(dst + slot * WIDTH + a, data, a < K * WIDTH)
