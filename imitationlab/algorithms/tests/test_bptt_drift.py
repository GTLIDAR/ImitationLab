"""G1 root displacement is an actor-only auxiliary on imagined trajectories."""

import mbrl_harness as harness
import pytest
import torch

from imitationlab.algorithms.common.model_based.config import (
    ModelBasedConfig,
    ModelBasedTrainerConfig,
    validate_options,
)


@pytest.mark.parametrize("window", [False, True])
def test_drift_resets_at_each_start_and_tracks_xyz(window):
    task = harness.make_agent().task
    rank = torch.tensor([1, 0])
    frame = torch.tensor([15, 28])
    states = task.library.ref_state(rank, frame[:, None] + torch.arange(4))
    if window:
        rank = task.library.open_window(rank, frame, 4)
    states[0, :, :3] += 0.5
    states[1, :, :3] -= 1.0
    zeros = torch.zeros(2, 3)
    torch.testing.assert_close(task.root_drift(states, rank, frame), zeros)
    states[0, 2, 1] += 0.08
    states[1, 3, 2] -= 0.08
    states.requires_grad_()
    cost = task.root_drift(states, rank, frame)
    expected = zeros.clone()
    expected[0, 1] = expected[1, 2] = 1 - torch.exp(torch.tensor(-1.0))
    torch.testing.assert_close(cost, expected)
    cost.sum().backward()
    assert states.grad[0, 2, 1] > 0 and states.grad[1, 3, 2] < 0
    assert not states.grad[..., 3:].any()


@pytest.mark.parametrize("actor_horizon", [0, 3])
def test_drift_actor_loss_and_critic_parity(actor_horizon):
    agent = harness.make_agent(
        frames=harness.frames_for(3), actor_horizon=actor_horizon
    )
    agent.train()
    agent.task.sensor_noise = False
    cfg = agent.config.mbrl
    assert cfg.actor_drift_weight == 0
    rng = torch.random.get_rng_state()
    base = agent._imagine(16, grad=True)
    cfg.actor_drift_weight = 0.2
    torch.random.set_rng_state(rng)
    out = agent._imagine(16, grad=True)
    for key in ("states", "actions", "rewards", "dones", "alives", "J"):
        torch.testing.assert_close(out[key], base[key], atol=0, rtol=0)
    torch.testing.assert_close(agent._critic_obs_seq(out), agent._critic_obs_seq(base))
    h = actor_horizon or cfg.horizon
    drift = agent.task.root_drift(out["states"][:, : h + 1], out["rank"], out["frame0"])
    penalty = 0.2 * (drift * out["alives"][:, :h].detach() * out["cont"][:, :h]).mean(1)
    assert penalty.max() > 0
    torch.testing.assert_close(out["objective"], base["objective"] - penalty)
    if not actor_horizon:
        torch.testing.assert_close(
            out["imm_objective"], base["imm_objective"] - penalty
        )
        torch.testing.assert_close(out["boot_objective"], base["boot_objective"])
    params = list(agent.actor.net.parameters())
    expected = torch.autograd.grad(penalty.mean(), params, retain_graph=True)
    grad = torch.autograd.grad(
        (base["objective"] - out["objective"]).mean(),
        params,
    )
    assert sum(g.abs().sum() for g in grad) > 0
    torch.testing.assert_close(grad, expected)


@pytest.mark.parametrize(
    "override",
    [
        {"actor_drift_weight": -1.0},
        {"actor_drift_weight": float("nan")},
        {"actor_source": "real"},
        {"actor_estimator": "score_function"},
    ],
)
def test_drift_rejects_unsupported_options(override):
    cfg = ModelBasedConfig(**{"actor_drift_weight": 0.2, **override})
    with pytest.raises(ValueError, match="actor_drift_weight"):
        validate_options(ModelBasedTrainerConfig(mbrl=cfg), harness.make_agent().task)
