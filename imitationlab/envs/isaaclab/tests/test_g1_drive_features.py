"""CPU checks for the G1 drive features in training and deployed policies."""

import pytest
import torch

from imitationlab.algorithms.tests.mbrl_harness import make_agent
from imitationlab.algorithms.common.model_based.learner import deployed_policy


def test_drive_input_uses_offset_and_live_scale_and_preserves_gradients():
    task = make_agent().task
    scale = torch.linspace(0.1, 0.7, 29)
    task.isaac_env.g1_action_scale = scale
    state = task.library.states[:3].clone().requires_grad_()
    action = torch.linspace(-1, 1, 87).reshape(3, 29).requires_grad_()
    ctx = torch.linspace(-0.1, 0.1, 99).reshape(3, 33)
    baseline = task.dynamics_input(state, action, ctx)
    task.bind_drive_error()
    features = task.dynamics_input(state, action, ctx)
    assert features.shape[-1] == task.dynamics_input_dim == baseline.shape[-1] + 29
    drive = features[:, -29:]
    expected = task.default_q + ctx[:, 1:30] + action * scale - state[:, 13:42]
    torch.testing.assert_close(drive, expected)
    torch.testing.assert_close(features[:, :-29], baseline)
    ds, da = torch.autograd.grad(drive.sum(), (state, action))
    torch.testing.assert_close(da, scale.expand_as(action))
    torch.testing.assert_close(ds[:, 13:42], -torch.ones_like(action))
    torch.testing.assert_close(ds[:, 42:], torch.zeros_like(action))
    task.bind_drive_error(False)
    assert task.dynamics_input_dim == baseline.shape[-1]
    torch.testing.assert_close(task.dynamics_input(state, action, ctx), baseline)


def test_drive_checkpoint(tmp_path):
    agent = make_agent(dynamics_drive_error=True)
    path = tmp_path / "drive.pt"
    agent.save_model(path)
    data = torch.load(path, weights_only=False)
    assert "dynamics_drive_error" not in data["policy_meta"]
    deployed = deployed_policy(agent.task.isaac_env, data, "cpu")
    assert deployed.module.task._pd_scale is None
    restored = make_agent(dynamics_drive_error=True)
    restored.load_model(str(path))
    with pytest.raises(ValueError, match="dynamics_drive_error"):
        make_agent().load_model(str(path))


def test_foot_features_match_dense_fk_and_remain_differentiable():
    from imitationlab.envs.isaaclab.task_model.g1_contact import FEET

    task = make_agent().task
    task.bind_drive_error(foot_support=True)
    state = task.library.states[:6].clone().reshape(2, 3, -1).requires_grad_()
    action = torch.zeros(2, 3, 29)
    context = torch.zeros(2, 3, 33)
    feat = task.dynamics_input(state, action, context)
    assert feat.shape == (2, 3, 182)
    idx = [task.body_names.index(f) for f in FEET]
    p, r, v, w = [
        a[..., idx, :, :] if a.ndim == 5 else a[..., idx, :]
        for a in task.mdp.body_states(state)
    ]
    h = []
    slip = []
    for corner in task._sole:
        off = torch.einsum("...ij,j->...i", r, corner)
        vel = v + torch.linalg.cross(w, off)
        z = (p + off)[..., 2] - 0.005 + 0.010 * vel[..., 2]
        h.append((z, vel[..., 2]))
        slip.append(torch.einsum("...ji,...j->...i", r, vel)[..., :2])
    z, vz = [torch.stack(cols, -1) for cols in zip(*h, strict=True)]
    live = torch.sigmoid(180 * (0.003 - z))
    expected = torch.cat(
        [
            (z / 0.012).tanh(),
            live * vz,
            (torch.stack(slip).mean(0) * live.amax(-1, keepdim=True)).tanh(),
        ],
        -1,
    ).flatten(-2)
    torch.testing.assert_close(feat[..., -20:], expected)
    grad = torch.autograd.grad(feat[..., -20:].sum(), state)[0]
    assert (
        grad.isfinite().all()
        and grad[..., 13:42].abs().max() > 0
        and grad[..., 42:].abs().max() > 0
    )
    task.bind_drive_error()
    assert task._sole is None and task.dynamics_input_dim == 162


def test_foot_support_requires_drive_error():
    with pytest.raises(ValueError, match="dynamics_foot_support"):
        make_agent(dynamics_foot_support=True)
