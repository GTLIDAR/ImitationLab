"""``mbrl.dynamics_structured``: the semi-implicit dynamics model on the real ``G1TrackingTask``.

The task's coordinates are tested in the parent (``test_g1_structured.py``).
Here: the agent fits the outputs on the semi-implicit targets and divides the state
error by the plain increments' scale, as NDM Gym's ``SuperMimic`` does
(``tests/test_blinkmimic.py``, ``test_semi_implicit_in_supermimic``); every model
step (fit, k-step evaluation, imagination) integrates the same way; the default
model keeps its keys; checkpoints carry the option.
"""

from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import mbrl_harness as harness

from imitationlab.algorithms.common.model_based.config import (
    ModelBasedConfig,
    ModelBasedTrainerConfig,
    validate_options,
)
from imitationlab.algorithms.common.model_based.networks import (
    DynamicsModel,
    RunningNorm,
)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
ON = {"dynamics_structured": True}
EXACT = {"rtol": 0, "atol": 0}


def collected(agent: Any, steps: int = 45) -> dict[str, Any]:
    agent.ensure_replay()
    obs, _ = agent._isaac.reset()
    stats: dict[str, list] = defaultdict(list)
    for _ in range(steps):
        obs = agent._collect_step(obs, stats)
    return obs


def window(agent: Any, batch: int = 64, k: int = 8) -> dict[str, Any]:
    tau, env = agent.replay.sample_starts(batch, k)
    return agent.replay.window(tau, env, k + 1)


def test_only_the_structured_model_has_an_increment_normalizer() -> None:
    plain, structured = (
        DynamicsModel(10, 70, [16, 16]),
        DynamicsModel(10, 70, [16, 16], structured=True),
    )
    assert not any(key.startswith("inc_norm.") for key in plain.state_dict())
    extra = set(structured.state_dict()) - set(plain.state_dict())
    assert extra == {
        "inc_norm.mean",
        "inc_norm.var",
        "inc_norm.count",
        "inc_norm.frozen",
    }
    agent = harness.make_agent()
    assert not hasattr(agent.dynamics, "inc_norm")
    assert not agent.dynamics.structured


def test_the_agent_takes_the_drift_weight_from_the_env() -> None:
    agent = harness.make_agent(**ON)
    assert agent.task._drift_weight == 0.625
    assert agent.task.describe()["dynamics_structured_drift_weight"] == 0.625
    assert (
        "dynamics_structured_drift_weight" not in harness.make_agent().task.describe()
    )


@pytest.mark.parametrize("no_sync", [False, True])
def test_the_three_normalizers_fit_inputs_targets_and_increments(no_sync: bool) -> None:
    mbrl = {"no_sync": True, "fused_adam": True} if no_sync else {}
    agent = harness.make_agent(**ON, **mbrl)
    collected(agent)
    win = window(agent, 128)
    s0, s1, a, ctx = agent._first_transition(win)
    valid = win["valid"][:, 0]
    agent._update_dynamics_norms((s0, s1, a, ctx), valid)
    t, d = agent.task, agent.dynamics
    for norm, x in (
        (d.in_norm, t.dynamics_input(s0, a, ctx)),
        (d.out_norm, t.structured_targets(s0, s1)),
        (d.inc_norm, t.increment(s0, s1)),
    ):
        ref = RunningNorm(x.shape[-1], eps=norm.eps)
        ref.update(x[valid])
        torch.testing.assert_close(norm.mean, ref.mean, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(norm.var, ref.var, atol=1e-6, rtol=1e-4)
        assert float(norm.count) == float(valid.sum())
    assert not torch.allclose(d.out_norm.mean, d.inc_norm.mean)


def test_the_fit_divides_by_the_plain_increments_scale() -> None:
    agent = harness.make_agent(dynamics_batches_per_iter=1, **ON)
    collected(agent)
    agent._fit_dynamics(defaultdict(list))
    d = agent.dynamics
    for norm in (d.in_norm, d.out_norm, d.inc_norm):
        norm.frozen.fill_(True)  # the next update leaves the scale as it is
    scale = torch.maximum(d.inc_norm.std(), agent.task.increment_floor)
    torch.testing.assert_close(agent._error_scale(), scale, **EXACT)
    assert not torch.equal(
        scale, torch.maximum(d.out_norm.std(), agent.task.increment_floor)
    )
    torch.manual_seed(3)
    tau, env = agent.replay.sample_starts(agent.config.mbrl.dynamics_batch_size, 8)
    errs, mask = agent._dynamics_rollout(
        agent.replay.window(tau, env, 9), 8, grad=False
    )
    want = ((errs / scale).square().mean(-1) * mask).sum() / mask[:, 0].sum().clamp_min(
        1.0
    )
    torch.manual_seed(3)
    metrics: dict[str, list] = defaultdict(list)
    agent._fit_dynamics(metrics)
    torch.testing.assert_close(metrics["dynamics/loss"][0], want, rtol=1e-6, atol=0)


def test_every_model_step_integrates_semi_implicitly() -> None:
    agent = harness.make_agent(**ON)
    collected(agent)
    agent._fit_dynamics(defaultdict(list))
    t = agent.task
    win = window(agent, 32)
    errs, _ = agent._dynamics_rollout(win, 4, grad=False)
    state, ctx = win["state"][:, 0], win["context"][:, 0]
    for j in range(4):
        out = agent.dynamics(t.dynamics_input(state, win["action"][:, j], ctx))
        state = t.structured_integrate(state, out)
        torch.testing.assert_close(
            errs[:, j], t.state_error(state, win["next_state"][:, j]), **EXACT
        )
    # an untrained (zero) network: positions advance by the drift of the mean output
    fresh = harness.make_agent(**ON)
    collected(fresh)
    s = win["state"][:, 0]
    zero = torch.zeros(s.shape[0], 70)
    step = fresh._next_state(s, zero)
    torch.testing.assert_close(
        step[:, 13:42], s[:, 13:42] + 0.02 * s[:, 42:71], atol=1e-6, rtol=1e-6
    )
    torch.testing.assert_close(
        step[:, :3], s[:, :3] + 0.02 * s[:, 7:10], atol=1e-6, rtol=1e-6
    )
    # imagination
    start = fresh.replay.history(
        torch.full((4,), fresh.replay.steps - 2), torch.arange(4), t.history
    )
    from imitationlab.algorithms.common.model_based.task import history_proprio

    args = (start["hist_states"][:, -1], history_proprio(t, start, False), start["hist_actions"][:, -1],
            start["context"], start["rank"], start["frame"], torch.zeros(4, 29), False)  # fmt: skip
    action, _, nxt, *_ = fresh._imagine_step(*args)
    out = fresh.dynamics(t.dynamics_input(args[0], action, args[3]))
    torch.testing.assert_close(nxt, t.structured_integrate(args[0], out), **EXACT)


def test_the_k_step_evaluation_reports_with_the_structured_model() -> None:
    agent = harness.make_agent(**ON, eval_window=8)
    collected(agent, 60)
    agent._fit_dynamics(defaultdict(list))
    row = agent._dynamics_eval()
    assert {
        "dynamics_eval/k1_root_pos_mm",
        "dynamics_eval/k8_joint_pos_deg",
        "dynamics_eval/k8_normalized",
    } <= set(row)
    assert all(torch.isfinite(torch.tensor(v)) for v in row.values())


def test_the_default_agent_never_reaches_the_structured_task_functions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from imitationlab.envs.isaaclab.task_model.g1_task import G1TrackingTask

    def refuse(*_args: Any) -> None:
        msg = "structured function reached with the option off"
        raise AssertionError(msg)

    for name in ("bind_structured", "structured_targets", "structured_integrate"):
        monkeypatch.setattr(G1TrackingTask, name, refuse)
    harness.make_agent(frames=harness.frames_for(4)).train()


@pytest.mark.parametrize("structured", [False, True])
def test_real_window_reconstructs_recording_and_preserves_action_gradient(
    structured: bool,
) -> None:
    from imitationlab.algorithms.svg.learner import SVG

    agent = harness.make_agent(
        learner_cls=SVG,
        dynamics_structured=structured,
        actor_source="real",
        critic_bootstrap=False,
    )
    collected(agent, 60)
    replay = agent.replay
    env = torch.arange(8)
    tau = torch.full_like(env, replay.steps - agent.config.mbrl.horizon - 1)
    result = agent._real_rollout(
        len(env), grad=True, track_noise=True, starts=(tau, env)
    )
    valid = result["inep"].bool()
    assert valid[:, -1].any()
    error = agent.task.state_error(
        result["states"][valid], result["recorded_states"][valid]
    )
    torch.testing.assert_close(error, torch.zeros_like(error), rtol=0, atol=2e-5)
    (gradient,) = torch.autograd.grad(result["objective"].sum(), result["eta"])
    assert torch.isfinite(gradient).all()
    assert gradient.abs().max() > 0


@pytest.mark.parametrize(
    "estimator,critic",
    [("pathwise", "imagined"), ("pathwise", "real"), ("rebar", "real")],
)
def test_structured_real_window_updates_actor_and_critic(
    estimator: str, critic: str
) -> None:
    from imitationlab.algorithms.svg.learner import SVG

    agent = harness.make_agent(
        learner_cls=SVG,
        **ON,
        actor_source="real",
        actor_estimator=estimator,
        critic_source=critic,
    )
    collected(agent, 60)
    agent._fit_dynamics(defaultdict(list))
    before = [p.detach().clone() for p in agent.actor.parameters()]
    metrics: dict[str, list] = defaultdict(list)
    agent._update_actor_critic(metrics)
    assert any(
        not torch.equal(old, new) for old, new in zip(before, agent.actor.parameters())
    )
    assert metrics["critic/loss"]
    assert all(
        torch.isfinite(torch.as_tensor(value)).all()
        for values in metrics.values()
        for value in values
    )


@pytest.mark.parametrize(
    ("mbrl", "env_cls"),
    [
        ({}, harness.FakeIsaacEnv),
        (
            {"fit_terminal_transitions": True, "norm_from_collection": True},
            harness.FinalObsFakeEnv,
        ),
    ],
    ids=["plain", "terminal_collection"],
)
def test_a_structured_run_trains(mbrl: dict[str, Any], env_cls: type) -> None:
    agent = harness.make_agent(
        frames=harness.frames_for(6), env_cls=env_cls, **ON, **mbrl
    )
    agent.train()
    assert all(torch.isfinite(p).all() for p in agent.dynamics.parameters())
    assert (
        float(agent.dynamics.inc_norm.count) == float(agent.dynamics.out_norm.count) > 0
    )


def config(**mbrl: Any) -> ModelBasedTrainerConfig:
    return ModelBasedTrainerConfig(mbrl=ModelBasedConfig(**mbrl))


CAPABLE = SimpleNamespace(
    structured_targets=lambda _s, n: n,
    structured_integrate=lambda s, _o: s,
    bind_structured=lambda: 0.625,
)


@pytest.mark.parametrize(
    ("mbrl", "task", "match"),
    [
        ({}, SimpleNamespace(), "structured_targets"),
        ({"dynamics_model": "diffsr"}, CAPABLE, "MLP dynamics model"),
    ],
)
def test_refused(mbrl: dict[str, Any], task: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        validate_options(config(dynamics_structured=True, **mbrl), task)
    validate_options(config(dynamics_structured=True), CAPABLE)


def test_an_env_without_physics_settings_is_refused() -> None:
    class Bare(harness.FakeIsaacEnv):
        def __init__(self, num_envs: int, device: Any) -> None:
            super().__init__(num_envs, device)
            del self.cfg

    with pytest.raises(ValueError, match="num_substeps"):
        harness.make_agent(env_cls=Bare, **ON)


def trained(tmp_path: Any, **mbrl: Any) -> Any:
    agent = harness.make_agent(frames=harness.frames_for(4), log_dir=tmp_path, **mbrl)
    agent.train()
    return agent, max(agent._checkpoint_dir().glob("model_step_*.pt"))


def test_checkpoints_carry_the_option(tmp_path: Any) -> None:
    agent, path = trained(tmp_path, **ON)
    data = torch.load(path, weights_only=False)
    assert "inc_norm.mean" in data["dynamics_state_dict"]
    resumed = harness.make_agent(**ON)
    resumed.load_model(str(path))
    assert harness.state_equal(
        resumed.dynamics.state_dict(), agent.dynamics.state_dict()
    )
    with pytest.raises(ValueError, match="dynamics_structured"):
        harness.make_agent().load_model(str(path))
    evaluator = harness.make_agent()  # an inference load reads the policy only
    evaluator.load_policy(str(path))
    _, plain = trained(tmp_path / "plain")
    with pytest.raises(ValueError, match="dynamics_structured"):
        harness.make_agent(**ON).load_model(str(plain))


# ------------------------------------------------------------------ the recipe's systems options
class SyncFreeEnv(harness.FakeIsaacEnv):
    def step(self, _action: Any) -> Any:
        zeros = torch.zeros(self.n, device=self.device)
        self.frame = self.frame + 1
        self.episode = self.episode + 1
        self.frame = torch.where(
            self.frame >= self.g1_library.length[self.rank] - 2, 0, self.frame
        )
        return self._obs(), zeros, zeros.bool(), zeros.bool(), {}


def rounds(agent: Any, obs: dict[str, Any], n: int) -> dict[str, Any]:
    stats: dict[str, list] = defaultdict(list)
    for _ in range(n):
        for _ in range(3):
            obs = agent._collect_step(obs, stats)
        agent._set_lrs()
        agent._run_update("dynamics", agent._fit_dynamics, defaultdict(list))
        agent._run_update("actor_critic", agent._update_actor_critic, defaultdict(list))
    return obs


@cuda
@pytest.mark.parametrize(
    "graphs", [False, True], ids=["no_sync_compile", "update_graphs"]
)
def test_the_structured_model_adds_no_host_read_and_no_recompile(graphs: bool) -> None:
    mbrl = {
        "no_sync": True,
        "fused_adam": True,
        "compile": True,
        "compile_eager": True,
        **ON,
    }
    if graphs:
        mbrl.update(update_graphs=True, graph_early=True)
    agent = harness.make_agent(
        device="cuda:0", num_envs=64, env_cls=SyncFreeEnv, **mbrl
    )
    obs = collected(agent, 44)
    obs = rounds(agent, obs, 5)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        with torch.compiler.set_stance("fail_on_recompile"):
            obs = rounds(agent, obs, 3)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    if graphs:
        assert agent._graphs["dynamics"].captures == 1
    assert float(agent.dynamics.inc_norm.count) > 0
    assert all(torch.isfinite(p).all() for p in agent.dynamics.parameters())
