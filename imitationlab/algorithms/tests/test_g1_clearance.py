"""Leg separation in imagined rollouts must not alter the task's return."""

import math

import mbrl_harness as harness
import pytest
import torch

from imitationlab.envs.isaaclab.task_model.g1_leg_gap import G1LegClearance


def test_imagined_gap_matches_value_and_gradient():
    cost = G1LegClearance(0.1, 0.05)
    state = torch.zeros(2, 3, 71)
    state[:, :, 13 + 3] = torch.tensor([0.0, -0.14, -0.18])
    state[:, :, 13 + 4] = -state[:, :, 13 + 3]
    state.requires_grad_()
    result = cost(state)
    assert all(not p.requires_grad for p in cost.parameters())
    with torch.no_grad():
        x = state[..., 13:42].index_select(-1, cost.leg)
        gap, slope = cost.net.value_and_grad(x)
        expected = 0.1 * ((0.05 - gap) / 0.05).clamp(0, 3)
        partials = torch.where(
            ((expected > 0) & (expected < 0.3))[..., None], -2 * slope, 0.0
        )
        full = torch.zeros_like(state)
        full[..., 13 + cost.leg] = partials
    (actual,) = torch.autograd.grad(result.sum(), state)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(actual, full, atol=1e-5, rtol=1e-5)
    assert actual.abs().sum() > 0


@pytest.mark.parametrize("actor_horizon", [0, 3])
def test_clearance_only_changes_imagined_actor_loss(actor_horizon):
    agent = harness.make_agent(
        frames=harness.frames_for(3),
        actor_horizon=actor_horizon,
        leg_clearance_weight=1.0,
        leg_clearance_margin=0.05,
    )
    agent.train()
    agent.task.sensor_noise = False
    cfg = agent.config.mbrl
    assert agent._leg_clearance.scale == pytest.approx(0.1)
    # Give the synthetic replay states a predictable positive, differentiable cost.
    agent._leg_clearance = lambda states: 0.1 * states[..., 13].sigmoid()
    rng = torch.random.get_rng_state()
    out = agent._imagine(16, grad=True)
    agent._leg_clearance = None
    torch.random.set_rng_state(rng)
    base = agent._imagine(16, grad=True)
    for key in ("states", "actions", "rewards", "dones", "alives", "J"):
        torch.testing.assert_close(out[key], base[key], atol=0, rtol=0)
    torch.testing.assert_close(agent._critic_obs_seq(out), agent._critic_obs_seq(base))
    h = actor_horizon or cfg.horizon
    cost = 0.1 * out["states"][:, 1 : h + 1, 13].sigmoid()
    penalty = (cost * out["alives"][:, :h] * cfg.gamma ** torch.arange(h)).sum(1)
    torch.testing.assert_close(out["objective"], base["objective"] - penalty)
    if not actor_horizon:
        torch.testing.assert_close(
            out["imm_objective"], base["imm_objective"] - penalty
        )
        torch.testing.assert_close(out["boot_objective"], base["boot_objective"])


@pytest.mark.parametrize("value", [-0.1, math.nan, math.inf])
def test_invalid_weight(value):
    with pytest.raises(ValueError, match="leg_clearance_weight"):
        harness.make_agent(leg_clearance_weight=value)
