"""CPU and CUDA checks for the MimicNow G1 reset adapter."""

import pytest
import torch

from imitationlab.envs.isaaclab.task_model import g1_leg_gap
from imitationlab.envs.isaaclab.task_model.g1_leg_gap import G1LegSeparator


def test_gap_gradient_and_joint_order():
    limit = torch.full((29,), 3.0)
    rng = torch.get_rng_state()
    sep = G1LegSeparator(-limit, limit)
    assert torch.equal(torch.get_rng_state(), rng)
    assert sep.leg_idx.tolist() == [0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18]
    legs = torch.linspace(-0.25, 0.25, 48).reshape(4, 12).requires_grad_()
    reference = sep.net(legs)
    (expected,) = torch.autograd.grad(reference.sum(), legs)
    with torch.inference_mode():
        gap, grad = sep.net.value_and_grad(legs)
    torch.testing.assert_close(gap, reference)
    torch.testing.assert_close(grad, expected, atol=1e-6, rtol=1e-5)


def test_separate_only_close_legs():
    limit = torch.full((29,), 3.0)
    sep = G1LegSeparator(-limit, limit)
    q = torch.zeros(4, 29)
    q[:, 3] = torch.tensor([0, -0.14, -0.16, -0.18])
    q[:, 4] = -q[:, 3]
    q[:, 2] = 0.5
    original = q.clone()
    # Row 1 is above the trigger but below the padded target.
    assert 0.01 < sep.leg_gap(q)[1] < 0.012
    result, moved = sep.separate(q)
    assert moved.tolist() == [False, False, True, True]
    assert torch.equal(original, q)
    assert torch.equal(q[~moved], result[~moved])
    non_leg = torch.ones(29, dtype=torch.bool)
    non_leg[sep.leg_idx] = False
    assert torch.equal(q[:, non_leg], result[:, non_leg])
    assert (sep.leg_gap(result[moved]) >= 0.012).all()
    for batch in (q[:0], q[:2]):
        unchanged, mask = sep.separate(batch)
        assert torch.equal(unchanged, batch)
        assert not mask.any()


def test_infeasible_clearance_respects_joint_limits():
    q = torch.zeros(1, 29)
    q[0, 3], q[0, 4] = -0.18, 0.18
    sep = G1LegSeparator(q[0], q[0])
    result, moved = sep.separate(q)
    assert moved.item()
    assert torch.equal(q, result)


def test_unverified_checkpoint_rejected(tmp_path, monkeypatch):
    weights = tmp_path / "leg_gap_net.pt"
    weights.write_bytes(b"invalid")
    monkeypatch.setattr(g1_leg_gap, "_WEIGHTS", weights)
    with pytest.raises(ValueError, match="SHA-256"):
        G1LegSeparator(torch.zeros(29), torch.ones(29))


def crossed_kneels():
    # Rounded frame-zero leg angles for the two mirrored BONES kneels.
    q = torch.zeros(2, 29)
    limit = torch.full((29,), 3.0)
    sep = G1LegSeparator(-limit, limit)
    q[:, sep.leg_idx] = torch.tensor(
        [
            [
                0.17789,
                -0.52360,
                -0.16935,
                1.84395,
                0.22192,
                -0.26180,
                0.37403,
                0.49523,
                0.45775,
                1.98725,
                -0.26529,
                0.26180,
            ],
            [
                0.37269,
                -0.49903,
                -0.45719,
                1.98650,
                -0.26259,
                -0.26180,
                0.18115,
                0.52360,
                0.17350,
                1.84569,
                0.21635,
                0.26180,
            ],
        ]
    )
    return q, sep


def test_crossed_kneels_use_bounded_newton_steps():
    q, sep = crossed_kneels()
    steps = sep.steps
    sep.steps = 1
    first, moved = sep.separate(q)
    assert moved.all()
    torch.testing.assert_close((first - q).norm(dim=1), torch.full((2,), sep.max_step))
    sep.steps = steps
    result, _ = sep.separate(q)
    torch.testing.assert_close(
        sep.leg_gap(result), torch.full((2,), 0.012), atol=0.001, rtol=0
    )
    left, right = result[:, sep.leg_idx].reshape(2, 2, 6)
    mirror = right.flip(0) * torch.tensor([1, -1, -1, 1, 1, -1])
    assert (left - mirror).abs().max() < 0.05


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("steps", [1, 12])
def test_crossed_kneels_match_sparse_cuda(steps):
    pytest.importorskip("warp")
    from imitationlab.envs.isaaclab.task_model.g1_leg_gap_cuda import prepare_separator

    q, cpu = crossed_kneels()
    limit = torch.full((29,), 3.0, device="cuda")
    gpu = G1LegSeparator(-limit, limit)
    cpu.steps = gpu.steps = steps
    expected, moved = cpu.separate(q)
    actual = q.cuda()
    apply = prepare_separator(gpu)
    mask = apply(
        actual, torch.ones_like(moved, device="cuda"), torch.zeros(2, device="cuda")
    )
    torch.testing.assert_close(mask.cpu(), moved)
    torch.testing.assert_close(actual.cpu(), expected, atol=2e-5, rtol=0)
