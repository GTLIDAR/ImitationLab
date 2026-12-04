"""Exact normalizer sample counts when moving older policies to the Apple GPU."""

import pytest
import torch

from imitationlab.algorithms.common.world_model.learner import _network_to
from imitationlab.algorithms.common.world_model.networks import RunningNorm


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="needs a local Apple GPU"
)
def test_mps_running_norm_preserves_counts_above_float32_precision():
    original = RunningNorm(2)
    original.count.fill_(2**24 + 1)
    norm = _network_to(RunningNorm(2), "mps")
    norm.load_state_dict(original.state_dict())
    norm.update(torch.ones((2, 2), device="mps"))
    assert norm.count.dtype == torch.int64
    assert norm.count.item() == 2**24 + 3
