"""The masked reference-row gather, without a simulator."""

from __future__ import annotations

import pytest
import torch

from imitationlab.envs.isaaclab.envs.graph_step.reference_frame import (
    masked_row_gather_,
)

CUDA = torch.cuda.is_available()


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_host_mapped_gather_equals_cpu_gather() -> None:
    from imitationlab.envs.isaaclab.envs.host_mapped import HostMappedTensor

    host = torch.randn(10_000, 37)
    mapped = HostMappedTensor(host, "cuda")
    try:
        idx = torch.randint(0, 10_000, (777,), device="cuda")
        got = torch.index_select(mapped.device_view, 0, idx).cpu()
        assert torch.equal(got, host[idx.cpu()])
    finally:
        mapped.close()


@pytest.mark.parametrize("device", ["cpu", "cuda"] if CUDA else ["cpu"])
def test_masked_row_gather_writes_only_masked_rows(device: str) -> None:
    src = torch.randn(500, 21, device=device)
    dst = torch.full((64, 21), -7.0, device=device)
    idx = torch.randint(0, 500, (64,), device=device)
    mask = torch.rand(64, device=device) < 0.3
    expected = torch.where(mask[:, None], src[idx], dst)
    masked_row_gather_(dst, src, idx, mask)
    assert torch.equal(dst, expected)
