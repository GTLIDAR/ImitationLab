"""CPU checks of batched G1 scoring through the real imagined rollout."""

import pytest
import torch

from imitationlab.algorithms.tests.mbrl_harness import frames_for, make_agent


@pytest.mark.parametrize(
    "options",
    [
        {"tracking_batch_steps": 0},
        {"tracking_batch_steps": 3},
        {"actor_local_aux_weight": 0.0},
        {"actor_horizon": 4},
        {"reference_window": False},
    ],
)
def test_tracking_batch_validation(options):
    cfg = dict(
        tracking_batch_steps=4, actor_local_aux_weight=0.84, reference_window=True
    )
    with pytest.raises(ValueError, match="tracking_batch_steps"):
        make_agent(**(cfg | options))


def test_tracking_batch_pathwise_parity():
    agent = make_agent(
        frames=frames_for(3),
        horizon=32,
        imagine_batch=8,
        bf16=False,
        actor_local_aux_weight=0.84,
        critic_local_aux=True,
        reference_window=True,
        sensor_noise=True,
        actor_residual=True,
        dynamics_structured=True,
        dynamics_drive_error=True,
        dynamics_foot_support=True,
        contact_reward=0.25,
        ref_contact_fix=True,
        actor_drift_weight=0.32,
        actor_drift_mode="huber_regime",
        leg_clearance_weight=1.0,
    )
    agent.train()
    cfg = agent.config.mbrl
    assert cfg.tracking_batch_steps == 1
    rng = torch.random.get_rng_state()
    sizes = []
    score = agent.task.actor_tracking_aux

    def record(state, *args):
        sizes.append(len(state))
        return score(state, *args)

    agent.task.actor_tracking_aux = record

    def rollout(steps, horizon=32):
        cfg.tracking_batch_steps = steps
        sizes.clear()
        torch.random.set_rng_state(rng)
        out = agent._actor_rollout()
        assert sizes == [8 * steps] * (horizon // steps)
        assert out["states"].shape[1] == horizon + 1
        assert out["rewards"].shape[1] == horizon
        critic_inputs = agent._critic_obs_seq(out)
        grads = torch.autograd.grad(
            out["objective"].mean(), agent.actor.net.parameters()
        )
        agent.task.library.close_window()
        return {
            **out,
            "critic_inputs": critic_inputs,
            "rng": torch.random.get_rng_state(),
        }, torch.cat([g.flatten() for g in grads])

    base, expected = rollout(1)
    assert expected.norm() > 0
    for steps in (4, 8, 32):
        out, grads = rollout(steps)
        torch.testing.assert_close(out, base, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(grads, expected, atol=1e-6, rtol=1e-5)

    for iteration, horizon in ((3, 16), (4, 32)):
        agent._iteration = iteration
        cfg.horizon, cfg.short_horizon_iters = horizon, 0
        fixed = rollout(8, horizon)
        cfg.horizon, cfg.short_horizon_iters = 32, 4
        agent._prepare_updates()
        torch.testing.assert_close(rollout(8, horizon), fixed, atol=0, rtol=0)
        assert cfg.horizon == 32
        with torch.no_grad():
            critic = agent._critic_imagined_rollout()
            assert critic["rewards"].shape[1] == horizon
            agent.task.library.close_window()


@pytest.mark.parametrize(
    "options",
    [
        {"short_horizon_iters": -1},
        {"short_horizon_iters": 1.5},
        {"horizon": 16},
        {"tracking_batch_steps": 32},
        {"actor_horizon": 8},
        {"critic_source": "real"},
    ],
)
def test_invalid_short_horizon(options):
    with pytest.raises(ValueError, match="short_horizon_iters"):
        make_agent(**({"horizon": 32, "short_horizon_iters": 4} | options))


def test_short_horizon_graph_and_resume(tmp_path, monkeypatch):
    agent = make_agent(
        frames=frames_for(3),
        log_dir=tmp_path,
        horizon=32,
        short_horizon_iters=4,
        tracking_batch_steps=8,
        actor_local_aux_weight=0.84,
        reference_window=True,
        actor_ema=0.995,
        actor_ema_extra=[0.997],
    )
    agent.train()
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", object)
    syncs = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: syncs.append(1))
    agent._build_update_graphs()
    dynamics = agent._graphs["dynamics"]
    short = agent._graphs["actor_critic"]
    short.calls = short.warmup + 1  # stand in for a captured CUDA graph
    agent._prepare_updates()
    assert agent._graphs["actor_critic"] is short
    assert agent._imagination_horizon() == 16
    path = tmp_path / "resume.pt"
    payload = agent._checkpoint_payload(0)
    assert payload["dynamics_config"]["horizon"] == 32
    assert payload["dynamics_config"]["short_horizon_iters"] == 4
    torch.save(payload, path)

    agent._iteration = 4
    agent._prepare_updates()
    long = agent._graphs["actor_critic"]
    assert long is not short and long.calls == 0
    assert long.pool is short.pool is dynamics.pool
    assert long.ready is short.ready and long.fn is short.fn
    assert long.warmup == short.warmup
    assert agent._graphs["dynamics"] is dynamics
    before = [a.updates for a in agent._averages()]
    long.on_replay()
    assert [a.updates for a in agent._averages()] == [n + 1 for n in before]
    assert agent._imagination_horizon() == 32
    agent._iteration += 1
    agent._prepare_updates()
    assert agent._graphs["actor_critic"] is long
    assert syncs == [1]

    # Loading replaces all graph inputs. The restored iteration alone selects
    # the rollout length, including a resume too late to capture the short graph.
    agent.load_model(str(path))
    assert agent._graphs["actor_critic"] is not long
    assert agent._imagination_horizon() == 16
    agent._iteration += 1
    agent._prepare_updates()
    assert agent._imagination_horizon() == 32
    assert syncs == [1]
    agent.save_model(path)
    agent._iteration = 0
    agent.load_model(str(path))
    assert agent._imagination_horizon() == 32


def test_legacy_checkpoint_has_fixed_horizon(tmp_path):
    agent = make_agent(horizon=32)
    payload = agent._checkpoint_payload(0)
    del payload["dynamics_config"]["short_horizon_iters"]
    path = tmp_path / "legacy.pt"
    torch.save(payload, path)
    agent.load_model(str(path))
    assert agent._imagination_horizon() == 32
    staged = make_agent(horizon=32, short_horizon_iters=4)
    with pytest.raises(ValueError, match="short_horizon_iters"):
        staged.load_model(str(path))


def test_gradient_logging_preserves_pathwise_updates():
    from collections import defaultdict

    def update(log):
        agent = make_agent(
            frames=frames_for(4),
            bf16=False,
            critic_bootstrap=True,
            log_split_gradients=log,
            tracking_batch_steps=4,
            actor_local_aux_weight=0.84,
            reference_window=True,
        )
        agent.train()
        metrics = defaultdict(list)
        agent._update_actor_critic(metrics)
        assert bool(metrics["actor/grad_imm_norm"]) == log
        return tuple(
            p.detach().clone()
            for model in (agent.actor.net, agent.critic, agent.dynamics)
            for p in model.parameters()
        )

    state = torch.random.get_rng_state()
    expected = update(True)
    torch.random.set_rng_state(state)
    torch.testing.assert_close(update(False), expected, rtol=0, atol=0)


def test_imagination_honours_disabled_environment_noise():
    agent = make_agent(frames=frames_for(3), sensor_noise=True)
    agent.train()
    agent.task.imagine_sensor_noise = False
    starts = (torch.full((4,), 22), torch.arange(4))
    before = torch.random.get_rng_state()
    agent._imagine(4, grad=True, starts=starts)
    assert torch.equal(torch.random.get_rng_state(), before)
