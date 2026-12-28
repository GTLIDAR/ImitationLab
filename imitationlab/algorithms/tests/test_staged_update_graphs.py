"""Staged G1 updates use live replay data across CUDA graph recapture."""

from collections import defaultdict

import pytest
import torch

from imitationlab.algorithms.tests.mbrl_harness import make_agent


def _run_stages(log_dir, *, mapped):
    agent = make_agent(
        log_dir=log_dir,
        device="cuda:0",
        horizon=32,
        short_horizon_iters=6,
        dynamics_warmup_iters=0,
        tracking_batch_steps=8,
        actor_local_aux_weight=0.84,
        reference_window=True,
        actor_ema=0.995,
        imagine_batch=8,
        bf16=False,
        no_sync=True,
        fused_adam=True,
        update_graphs=True,
        graph_early=True,
        log_split_gradients=False,
        replay_steps=48,
        replay_host_mapped=mapped,
    )
    replay = agent.ensure_replay()
    dynamics = agent._graphs["dynamics"]
    stats, metrics = defaultdict(list), defaultdict(list)
    obs, _ = agent._isaac.reset()
    for _ in range(40):
        obs = agent._collect_step(obs, stats)

    # Six updates include the initial EMA copy, warmup, capture and replay.
    # The ring wraps during the long stage while the dynamics graph stays live.
    for horizon in (16, 32):
        for i in range(6):
            obs = agent._collect_step(obs, stats)
            agent._prepare_updates()
            assert agent._imagination_horizon() == horizon
            if i == 0:
                actor = agent._graphs["actor_critic"]
                assert actor.graph is None
                if mapped:
                    assert actor.pool is dynamics.pool
                else:
                    actor.pool = None  # independent capture for the resident control
            for name, update in agent._updates_due():
                agent._run_update(name, update, metrics)
            agent._iteration += 1
        assert agent._graphs["dynamics"] is dynamics and dynamics.captures == 1
        assert actor.captures == 1
        del actor  # allow the short graph to release its pool allocations
    assert replay.oldest > 0
    assert agent.actor_avg.updates == 12
    keys = ("dynamics/loss", "actor/objective", "actor/grad_norm", "critic/loss")
    values = {key: torch.stack(metrics[key]).reshape(12, -1).cpu() for key in keys}
    for series in values.values():
        assert torch.isfinite(series).all()
        for stage in series.chunk(2):
            assert not torch.equal(stage[-1], stage[-2])
    return values, [
        p.detach().cpu()
        for model in (agent.dynamics, agent.actor.net, agent.critic)
        for p in model.parameters()
    ]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graphs")
def test_mapped_staged_updates_match_resident_private_pools(tmp_path):
    # Match random draws by running the same capture schedule in both arms.
    with torch.random.fork_rng(devices=[0]):
        expected = _run_stages(tmp_path / "resident", mapped=False)
    with torch.random.fork_rng(devices=[0]):
        actual = _run_stages(tmp_path / "mapped", mapped=True)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
