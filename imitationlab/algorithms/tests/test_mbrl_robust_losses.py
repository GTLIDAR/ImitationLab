"""Opt-in model-based losses on a synthetic G1 batch."""

from collections import defaultdict

import mbrl_harness as harness
import pytest
import torch

from imitationlab.algorithms.common.model_based.learner import _rollout_loss
from imitationlab.algorithms.common.model_based.networks import HistogramCritic


def test_rollout_huber_preserves_mse_near_zero_and_bounds_gradient():
    z = torch.tensor([[[-5.0, -1.0], [1.0, 5.0]]], requires_grad=True)
    torch.testing.assert_close(_rollout_loss(z, 0), z.square().mean(-1))
    loss = _rollout_loss(z, 2.0)
    torch.testing.assert_close(loss, torch.tensor([[8.5, 8.5]]))
    loss.sum().backward()
    torch.testing.assert_close(z.grad, z.detach().clamp(-2, 2))


def test_hl_gauss_fit_and_scalar_bootstrap():
    agent = harness.make_agent(
        critic_hl_gauss=True,
        dynamics_huber_delta=2.0,
        critic_epochs=1,
        critic_minibatches=1,
    )
    critic = agent.critic
    assert isinstance(critic, HistogramCritic)
    y = torch.tensor([-5.0, -4.0, -0.2, 0.0, 0.2, 4.0, 5.0])
    labels = critic.labels(y)
    assert labels.shape == (len(y), 64)
    torch.testing.assert_close(labels.sum(-1), torch.ones_like(y))
    torch.testing.assert_close(labels[0], labels[1])
    torch.testing.assert_close(labels, labels.flip((0, 1)))
    x = torch.randn(len(y), agent.task.critic_obs_dim)
    logits = critic.net(critic.obs_norm(x))
    expected = torch.nn.functional.cross_entropy(logits, labels)
    metrics = defaultdict(list)
    agent._fit_critic(x, y, metrics)
    torch.testing.assert_close(metrics["critic/loss"][0], expected)
    assert metrics["critic/hl_clipped"][0].item() == pytest.approx(2 / 7)
    values = critic(x.requires_grad_())
    assert values.shape == y.shape
    assert (values.abs() < 4).all()
    assert torch.autograd.grad(values.sum(), x)[0].norm() > 0


def test_finishb_training_and_selected_average(tmp_path):
    """Exercise both horizons and the exported EMA on the tiny G1 environment."""
    from pathlib import Path

    from omegaconf import OmegaConf

    from imitationlab.algorithms import SuperMimic
    from imitationlab.algorithms.common.model_based.config import ModelBasedConfig
    from imitationlab.algorithms.common.model_based.learner import deployed_policy

    overrides = []
    for name in (
        "model_based",
        "supermimic",
        "bones_5min_dr",
        "bones_fast",
        "bones_short220",
        "bones_cool265",
        "bones_finishb",
    ):
        for line in (
            Path(f"experiments/recipes/g1/{name}.args").read_text().splitlines()
        ):
            if line.startswith("agent.mbrl."):
                overrides.append(line.removeprefix("agent.mbrl."))
    settings = OmegaConf.to_container(OmegaConf.from_dotlist(overrides))
    assert isinstance(settings, dict)
    cfg = ModelBasedConfig(**settings)
    assert cfg.short_horizon_iters == 2200 and cfg.tracking_batch_steps == 8
    assert cfg.dynamics_huber_delta == 2.0 and cfg.critic_hl_gauss
    assert cfg.actor_ema == 0.995 and cfg.actor_ema_extra == [0.992, 0.99]
    # Keep the objectives, optimizer families and sampling in the recipe.
    # Reduce only widths, batches and schedule length, with eager CPU kernels.
    settings.update(
        compile=False,
        compile_eager=False,
        combo_kernels=False,
        elementwise_3x3=False,
        update_graphs=False,
        graph_early=False,
        dynamics_fused_feet=False,
        short_horizon_iters=2,
        **{
            k: harness.SMALL[k]
            for k in (
                "imagine_batch",
                "actor_hidden",
                "dynamics_hidden",
                "critic_hidden",
                "dynamics_batch_size",
            )
        },
    )
    options = dict(
        learner_cls=SuperMimic, save_interval=5120000, log_dir=tmp_path, **settings
    )
    agent = harness.make_agent(frames=harness.frames_for(4, mbrl=cfg), **options)
    agent.train()
    assert agent._iteration == 4 and agent._imagination_horizon() == 32
    assert isinstance(agent.critic, HistogramCritic)
    assert [avg.updates for avg in agent._averages()] == [4, 4, 4]
    path = tmp_path / "finishb.pt"
    agent.save_model(path)
    data = torch.load(path, weights_only=False)
    selected = deployed_policy(agent.task.isaac_env, data, "cpu", ema_key="0.992")
    obs = torch.randn(4, agent.task.policy_obs_dim)
    expected = agent._averages()[1].module(obs)
    assert expected.isfinite().all()
    torch.testing.assert_close(selected.module.actor(obs), expected, rtol=0, atol=0)
    resumed = harness.make_agent(**options)
    resumed.load_model(str(path))
    torch.testing.assert_close(
        resumed._averages()[1].module(obs), expected, rtol=0, atol=0
    )
