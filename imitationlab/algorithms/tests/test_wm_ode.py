"""The G1 world model re-evaluates its held-action field at intermediate poses."""

import pytest
import torch
import wm_bptt_harness as harness


def test_two_euler_substeps_reevaluate_the_field_and_preserve_action_gradients():
    agent = harness.make_agent(ode_substeps=2)
    obs, _ = agent._isaac.reset()
    rows = agent.task.read_obs(obs["wm"])
    state, ctx = rows["state"], rows["context"]
    action = torch.zeros_like(rows["hist_actions"][:, -1], requires_grad=True)
    # The default zero last layer would conceal a stale second field evaluation.
    torch.nn.init.normal_(agent.dynamics.net[-1].weight, std=0.01)

    def half_step(s):
        field = agent.dynamics(agent.task.wm_input(s, action, ctx))
        return agent.task.integrate(s, 0.5 * field)

    expected = half_step(half_step(state))
    predicted, _ = agent._wm_step(state, action, ctx, state)
    torch.testing.assert_close(predicted, expected)
    (grad,) = torch.autograd.grad(predicted.square().sum(), action)
    assert torch.isfinite(grad).all() and grad.abs().max() > 0


@pytest.mark.parametrize(
    "options", [{"ode_substeps": 0}, {"ode_substeps": 2, "wm_structured": True}]
)
def test_rejects_invalid_integration(options):
    with pytest.raises(ValueError, match="ODE substeps|ode_substeps"):
        harness.make_agent(**options)
