"""Conditional flow targets, gradient ownership, and learner integration."""

import pytest
import torch
import wm_bptt_harness as harness

from imitationlab.algorithms.common.world_model.flow import FlowDynamics


@pytest.mark.parametrize("mode", ["full", "residual"])
def test_flow_learns_in_the_g1_training_loop(mode):
    agent = harness.make_agent(
        flow_mode=mode, wm_structured=True, frames=harness.frames_for(4)
    )
    agent.train()
    assert agent.dynamics.net[-1].weight.norm() > 0
    if mode == "residual":
        assert agent.dynamics.base[-1].weight.norm() > 0
    assert all(torch.isfinite(p).all() for p in agent.dynamics.parameters())


def test_residual_gradient_ownership_and_actor_path():
    model = FlowDynamics(4, 2, [8, 8], residual=True)
    for head in (model.base, model.net):
        torch.nn.init.normal_(head[-1].weight, std=0.1)
    x = torch.randn(5, 4, requires_grad=True)
    eps = torch.randn(5, 2)
    matching = model.matching_loss(x, eps, torch.ones(5), bf16=False)
    corrected = model(x, noise=eps, detach_base=True)
    (matching + corrected.square().mean()).backward()
    assert all(p.grad is None for p in model.base.parameters())
    assert model.net[-1].weight.grad.norm() > 0
    model.zero_grad(set_to_none=True)
    model(x, base_only=True).square().mean().backward()
    assert model.base[-1].weight.grad.norm() > 0
    assert all(p.grad is None for p in model.net.parameters())
    # Imagined actions see the base's input Jacobian too.
    (both,) = torch.autograd.grad(model(x, noise=eps).sum(), x)
    (flow,) = torch.autograd.grad(model(x, noise=eps, detach_base=True).sum(), x)
    (base,) = torch.autograd.grad(model(x, base_only=True).sum(), x)
    torch.testing.assert_close(both - flow, base)
    assert base.norm() > 0
