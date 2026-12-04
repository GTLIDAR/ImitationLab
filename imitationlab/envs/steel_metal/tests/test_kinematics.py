"""Verify Metal pose/twist values and every input gradient against PyTorch FK."""

import pytest
import torch

from imitationlab.envs.isaaclab.task_model.g1_kinematics import (
    G1Kinematics,
    G1_TRACKED_BODY_NAMES,
)
from imitationlab.envs.isaaclab.task_model.rotations import so3_exp
from imitationlab.envs.steel_metal.kinematics import MetalG1Kinematics


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="needs a local Apple GPU"
)
@pytest.mark.parametrize("compiled", [False, True])
def test_metal_fk_and_pullback(compiled):
    torch.manual_seed(42)
    args = (
        torch.randn(3, 7, 3),
        so3_exp(torch.randn(3, 7, 3)),
        torch.randn(3, 7, 29),
        torch.randn(3, 7, 3),
        torch.randn(3, 7, 3),
        torch.randn(3, 7, 29),
    )
    args = [x.requires_grad_() for x in args]
    metal = [x.detach().to("mps").requires_grad_() for x in args]
    expected = G1Kinematics().forward_with_velocity(*args, G1_TRACKED_BODY_NAMES)
    fn = MetalG1Kinematics("mps").forward_with_velocity
    if compiled:
        fn = torch.compile(fn, fullgraph=True, dynamic=False)
    actual = fn(*metal, G1_TRACKED_BODY_NAMES)
    seeds = [torch.randn_like(x) for x in expected]
    for lhs, rhs in zip(actual, expected, strict=True):
        torch.testing.assert_close(lhs.cpu(), rhs, atol=4e-6, rtol=2e-5)
    oracle = torch.autograd.grad(expected, args, seeds)
    grads = torch.autograd.grad(actual, metal, [s.to("mps") for s in seeds])
    for lhs, rhs in zip(grads, oracle, strict=True):
        torch.testing.assert_close(lhs.cpu(), rhs, atol=2e-5, rtol=2e-5)


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="needs a local Apple GPU"
)
def test_empty_batch_and_padded_dispatch():
    from imitationlab.envs.steel_metal.kinematics import _shader, _tree

    kin = MetalG1Kinematics("mps")
    rows = torch.empty((0, 76), device="mps", requires_grad=True)
    out = _tree(rows, kin.offsets, kin.topology)
    assert out.shape == (0, len(kin.offsets) + 1, 18)
    assert torch.autograd.grad(out.sum(), rows)[0].shape == rows.shape
    rows = torch.randn((2, 76), device="mps")
    links = kin.offsets.shape[0] + 1
    out = torch.full((2, links, 18), 7.0, device="mps")
    _shader().fk(out, rows, kin.offsets, kin.topology, links, 29, 1, threads=2)
    assert torch.all(out[1] == 7)
    grad = torch.full_like(rows, 7.0)
    adjoints = torch.ones_like(out)
    _shader().fk_backward(
        grad, adjoints, out, rows, kin.offsets, kin.topology, links, 29, 1, threads=2
    )
    assert torch.all(grad[1] == 7) and torch.all(adjoints[1] == 1)
