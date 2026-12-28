"""Projected gradients and real imagined G1 history with an ephemeral actor."""

from types import SimpleNamespace

import pytest
import torch

from imitationlab.algorithms.common.model_based.networks import ACTIVATIONS, Actor
from imitationlab.algorithms.common.model_based.paired import Paired
from imitationlab.algorithms.common.model_based.parity import Parity
from imitationlab.algorithms.tests.mbrl_harness import frames_for, make_agent
from imitationlab.envs.isaaclab.task_model.g1_math import G1Mirror


def _projected(actor, paired, loss):
    actor.zero_grad(set_to_none=True)
    loss.backward()
    paired.gradients()
    return torch.cat([p.grad.flatten() for p in actor.net.parameters()])


@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_parity_derivatives(activation):
    actor = Actor(1720, 29, [64, 32, 16], 1.0, activation)
    paired = Paired(actor, G1Mirror("cpu").actor_reflection())
    parity = Parity(actor, paired, compile_pack=False)
    actor.obs_norm.update(torch.randn(16, 1720))
    paired.normalize()
    x = torch.randn(8, 1720, requires_grad=True)
    probe = torch.randn(8, 29)

    def run(forward):
        x.grad = None
        y = forward(x, bf16=False)
        grad = _projected(actor, paired, (probe * y).sum())
        return y, x.grad, grad

    torch.testing.assert_close(run(parity.rollout()), run(actor), atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("steps", [1, 4])
def test_parity_rollout(steps, tmp_path, monkeypatch):
    settings = dict(
        actor_mirror_symmetry=True,
        actor_residual=True,
        actor_opt="muon",
        actor_ema=0.99,
        actor_local_aux_weight=0.84,
        critic_local_aux=True,
        tracking_batch_steps=steps,
        reference_window=True,
        sensor_noise=True,
        bf16=False,
    )
    agent = make_agent(
        frames=frames_for(3), log_dir=tmp_path, actor_parity=True, **settings
    )
    agent.train()
    pack = agent._parity.pack
    calls = []

    def counted():
        calls.append(1)
        return pack()

    monkeypatch.setattr(agent._parity, "pack", counted)
    rng = torch.random.get_rng_state()

    def run(enabled):
        agent.config.mbrl.actor_parity = enabled
        torch.random.set_rng_state(rng)
        out = agent._imagine(8, grad=True)
        grad = _projected(agent.actor, agent.paired, out["objective"].mean())
        agent.task.library.close_window()
        return out, grad, torch.random.get_rng_state()

    baseline = run(False)
    assert baseline[1].norm() > 0
    torch.testing.assert_close(run(True), baseline, atol=1e-5, rtol=1e-4)
    with torch.no_grad():
        agent._imagine(8, grad=False)
        agent.task.library.close_window()
    assert len(calls) == 1

    path = tmp_path / "model.pt"
    agent.save_model(path)
    resumed = make_agent(log_dir=tmp_path, **settings)
    resumed.load_model(str(path))
    obs = torch.randn(4, 1720)
    torch.testing.assert_close(resumed.actor(obs), agent.actor(obs), atol=0, rtol=0)


@pytest.mark.parametrize(
    "overrides",
    [
        {"actor_mirror_symmetry": False},
        {"actor_source": "real"},
        {"actor_hidden": []},
    ],
)
def test_invalid_parity(overrides):
    with pytest.raises(ValueError, match="actor_parity"):
        make_agent(actor_parity=True, **({"actor_mirror_symmetry": True} | overrides))


def test_legacy_paired_resume(tmp_path):
    settings = dict(log_dir=tmp_path, actor_mirror_symmetry=True)
    dense = make_agent(frames=frames_for(3), **settings)
    dense.train()
    path = tmp_path / "legacy.pt"
    payload = dense._checkpoint_payload(0)
    del payload["dynamics_config"]["actor_parity"]
    torch.save(payload, path)
    paired = make_agent(actor_parity=True, **settings)
    paired.load_model(str(path))
    obs = torch.randn(4, 1720)
    torch.testing.assert_close(
        paired._parity.rollout()(obs, bf16=False), dense.actor(obs)
    )
    dense.config.mbrl = SimpleNamespace(**vars(dense.config.mbrl))
    del dense.config.mbrl.actor_parity
    assert dense._actor_rollout()["objective"].isfinite().all()
    payload["dynamics_config"]["actor_mirror_symmetry"] = False
    torch.save(payload, path)
    with pytest.raises(ValueError, match="paired training checkpoint"):
        paired.load_model(str(path))


@pytest.mark.parametrize("layer", [0, 1])
def test_parity_resume_checks_live_weights(tmp_path, layer):
    settings = dict(
        log_dir=tmp_path,
        actor_mirror_symmetry=True,
        actor_ema=0.995,
        actor_hidden=[128, 64],
    )
    dense = make_agent(frames=frames_for(3), **settings)
    dense.train()
    with torch.no_grad():
        dense.paired.layers[layer].weight[-1, 0] += 0.25
    path = tmp_path / "inconsistent.pt"
    dense.save_model(path)
    paired = make_agent(actor_parity=True, **settings)
    with pytest.raises(ValueError, match=f"symmetric live weights in layer {layer}"):
        paired.load_model(str(path))
