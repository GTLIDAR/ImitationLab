"""Contract tests for shared MPJPE and transition health metrics."""

from __future__ import annotations

import pytest
import torch

from imitationlab.envs.isaaclab.contracts import mpjpe_local_global


def test_mpjpe_local_and_global_have_the_frozen_definition() -> None:
    robot_body = torch.tensor([[[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]])
    reference_body = torch.tensor([[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]])
    robot_root = torch.tensor([[1.0, 0.0, 0.0]])
    reference_root = torch.tensor([[0.0, 0.0, 0.0]])

    local, global_ = mpjpe_local_global(
        robot_body, robot_root, reference_body, reference_root
    )

    assert local.item() == pytest.approx(0.25)
    assert global_.item() == pytest.approx(0.75)
