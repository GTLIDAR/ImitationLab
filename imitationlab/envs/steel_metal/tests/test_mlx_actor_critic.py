"""One native and one compiled AC update from the same trained checkpoint."""

from collections import defaultdict

import pytest
import torch

from imitationlab.algorithms.common.model_based.learner import deployed_policy
from imitationlab.algorithms.supermimic import ModelBasedTrainerConfig, SuperMimic
from imitationlab.envs.steel_metal.tests.test_mlx_imagination import fixture

mx = pytest.importorskip("mlx.core")


@pytest.fixture
def make_learner(tmp_path):
    def build(residual, opt, bf16):
        task = fixture()
        env = task.isaac_env
        env.batch_size = torch.Size([8])
        cfg = ModelBasedTrainerConfig()
        cfg.device = cfg.env.device = "mps"
        cfg.logger.backend, cfg.logger.log_dir = "", str(tmp_path)
        mbrl = cfg.mbrl
        mbrl.actor_opt, mbrl.actor_residual, mbrl.bf16 = opt, residual, bf16
        mbrl.dynamics_structured = mbrl.reference_window = True
        mbrl.goal_table = mbrl.reference_body_table = True
        mbrl.actor_ema = 0.85
        mbrl.actor_hidden = mbrl.critic_hidden = mbrl.dynamics_hidden = [32, 32]
        mbrl.contact_reward = 0.25
        mbrl.imagine_batch, mbrl.horizon = 8, 3
        mbrl.actor_horizon = 2 if residual else 0
        mbrl.critic_epochs, mbrl.critic_minibatches = 2, 2
        agent = SuperMimic(env, cfg)
        agent.ensure_replay()
        rank = torch.arange(8, device="mps") % 2
        frame = torch.arange(8, device="mps") + 1
        state = task.library.ref_state(rank, frame)
        prev = torch.randn(8, 29, device="mps") * 0.1
        ctx = torch.zeros(8, 33, device="mps")
        ctx[:, 0] = 0.7
        prop = task.mdp.proprio(state, prev, ctx, rank, frame, False)[:, None].repeat(
            1, 10, 1
        )
        start = (state, prop, prev, ctx, rank, frame)
        agent._imagination_start = lambda *args, **kw: start
        # Exercise gradients through the fitted transition's hidden matrices.
        with torch.no_grad():
            agent.dynamics.net[-1].weight.normal_(std=0.002)
        return agent

    return build


def update(agent):
    torch.manual_seed(1234)  # identical per-step sensor draws and epoch permutations
    metrics = defaultdict(list)
    agent._update_actor_critic(metrics)
    return {k: v[0].item() for k, v in metrics.items()}


@pytest.mark.parametrize(
    ("residual", "opt", "bf16", "large_elu"),
    [
        (False, "adam", False, False),
        pytest.param(False, "adam", False, True, id="large-elu"),
        (True, "muon", False, False),
        (True, "adam", True, False),
        (False, "muon", True, False),
    ],
)
def test_update_and_native_resume(
    tmp_path, make_learner, residual, opt, bf16, large_elu, monkeypatch
):
    agent = make_learner(residual, opt, bf16)
    if large_elu:
        with torch.no_grad():
            for net in (agent.actor.net, agent.critic.net):
                net[0].weight[0].zero_()
                net[0].bias[0] = 128
                net[2].weight[:, 0].mul_(0.01)
    update(agent)
    initial, trained = tmp_path / "initial.pt", tmp_path / "trained.pt"
    agent.save_model(initial)
    # Between collections the live norm changes independently of its average.
    agent.actor.obs_norm.mean.add_(0.125)
    expected = update(agent)
    native = tmp_path / "native.pt"
    agent.save_model(native)
    agent.load_model(str(initial))
    agent.actor.obs_norm.mean.add_(0.125)
    agent.config.mbrl.ac_update_backend = "mlx"
    from imitationlab.algorithms.common.model_based.mlx.actor_critic import (
        MLXActorCritic,
    )

    compiled_update = MLXActorCritic.update

    def same_draws(ac, start, *args):
        b = len(start[0])
        noise = torch.stack(
            [
                2 * torch.rand((b, start[1].shape[-1]), device="mps") - 1
                for _ in range(ac.mbrl.horizon)
            ]
        )
        perms = torch.stack(
            [
                torch.randperm(b * ac.mbrl.horizon, device="mps")
                for _ in range(ac.mbrl.critic_epochs)
            ]
        )
        return compiled_update(ac, start, *args, noise=noise, perms=perms)

    monkeypatch.setattr(MLXActorCritic, "update", same_draws)
    actual = update(agent)
    agent.save_model(trained)
    for key, value in expected.items():
        assert actual[key] == pytest.approx(
            value, abs=0.02 if bf16 else 2e-4, rel=0.04 if bf16 else 0.002
        ), key
    checkpoint = torch.load(trained, map_location="cpu", weights_only=False)
    native = torch.load(native, map_location="cpu", weights_only=False)
    atol = 7e-4 if bf16 else 7e-5
    for key in ("critic_state_dict", "policy_live_state_dict", "policy_state_dict"):
        for name, value in checkpoint[key].items():
            expected_value = native[key][name]
            if key == "critic_state_dict" and name == "net.0.weight" and not bf16:
                # Column 3 is the lateral component of the heading-aligned forward
                # axis, analytically zero. Adam amplifies dot-product roundoff here.
                torch.testing.assert_close(
                    value[:, 3], expected_value[:, 3], atol=1.5e-4, rtol=0
                )
                value, expected_value = (
                    torch.cat((x[:, :3], x[:, 4:]), 1) for x in (value, expected_value)
                )
            torch.testing.assert_close(
                value, expected_value, atol=atol, rtol=0.02 if bf16 else 3e-4
            )
    for key in ("actor", "critic"):
        actual_opt, native_opt = (c["optimizers"][key] for c in (checkpoint, native))
        for part in actual_opt if "muon" in actual_opt else (None,):
            a, e = (
                o[part]["state"] if part else o["state"]
                for o in (actual_opt, native_opt)
            )
            torch.testing.assert_close(
                a, e, atol=4e-4 if bf16 else 2e-5, rtol=0.04 if bf16 else 0.002
            )
    assert agent.actor_avg.updates == 2
    torch.testing.assert_close(
        agent.actor_avg.module.obs_norm.mean,
        torch.full_like(agent.actor.obs_norm.mean, 0.125 * 0.15),
    )
    deployed = deployed_policy(agent.env, checkpoint, "mps")
    torch.testing.assert_close(
        deployed.state_dict(), agent.policy_avg.state_dict(), rtol=0, atol=0
    )
    assert set(checkpoint["optimizers"]) == {"dynamics", "actor", "critic"}
    assert all(
        int(s["step"]) == 8
        for s in checkpoint["optimizers"]["critic"]["state"].values()
    )
    agent.config.mbrl.ac_update_backend = "torch"
    agent.load_model(str(trained))
    assert torch.isfinite(torch.tensor(list(update(agent).values()))).all()


def test_nonfinite_gradient_skips_weights_and_moments(make_learner):
    agent = make_learner(False, "adam", False)
    agent.config.mbrl.ac_update_backend = "mlx"
    agent.config.mbrl.critic_fit = False
    update(agent)
    before = [p.detach().clone() for p in agent.actor.parameters()]
    agent._imagination_start()[1].fill_(float("nan"))
    out = update(agent)
    assert not torch.isfinite(torch.tensor(out["actor/grad_norm"]))
    for p, saved in zip(agent.actor.parameters(), before, strict=True):
        torch.testing.assert_close(p, saved, rtol=0, atol=0)
    agent._mlx_ac.export_optimizers()
    assert all(int(s["step"]) == 1 for s in agent.actor_optim.state.values())
    assert agent.actor_avg.updates == 2


def test_shared_dynamics_publish_at_checkpoint(make_learner, monkeypatch):
    from imitationlab.algorithms.common.model_based.mlx import (
        actor_critic as mlx_actor_critic,
    )
    from imitationlab.envs.steel_metal.tests.test_mlx_dynamics import _window

    agent = make_learner(True, "adam", False)
    mbrl = agent.config.mbrl
    mbrl.dynamics_update_backend = mbrl.ac_update_backend = "mlx"
    model = agent._mlx_dynamics_model()
    win = {k: v.to("mps") for k, v in _window(8, mbrl.dynamics_window).items()}
    before = agent.dynamics.net[-1].weight.detach().clone()
    model.step_many([win], publish=False)
    bridge = mlx_actor_critic._import

    def import_buffers(tensors):
        assert not any(k.startswith("net.") for k in tensors)
        return bridge(tensors)

    monkeypatch.setattr(mlx_actor_critic, "_import", import_buffers)
    assert torch.isfinite(torch.tensor(list(update(agent).values()))).all()
    torch.testing.assert_close(before, agent.dynamics.net[-1].weight, rtol=0, atol=0)
    payload = agent._checkpoint_payload(0)
    after = payload["dynamics_state_dict"]
    assert not torch.equal(before, after[f"net.{len(agent.dynamics.net) - 1}.weight"])
    for key, value in model.state["params"].items():
        torch.testing.assert_close(torch.from_dlpack(value), after[key], rtol=0, atol=0)


def test_elu_forward_and_gradient_match_torch():
    from imitationlab.algorithms.common.model_based.mlx.actor_critic import _activation

    x = torch.tensor([-1000.0, -1.0, 0.0, 1.0, 90.0, 1000.0], requires_grad=True)
    expected = torch.nn.functional.elu(x)
    expected.sum().backward()
    values = mx.array(x.detach().numpy())
    elu = _activation("elu")
    grad = mx.grad(lambda t: elu(t).sum())
    for actual, reference in (
        (elu(values), expected),
        (grad(values), x.grad),
        (mx.compile(grad)(values), x.grad),
    ):
        torch.testing.assert_close(torch.tensor(actual.tolist()), reference)


def test_nonfinite_critic_minibatch_preserves_adam_state(make_learner):
    agent = make_learner(False, "adam", False)
    agent.config.mbrl.ac_update_backend = "mlx"
    update(agent)
    ac = agent._mlx_ac
    before = ac.critic_state
    grads = {k: mx.full(p.shape, float("nan")) for k, p in before["params"].items()}
    after, norm = mx.compile(ac.critic_step)(
        before, grads, mx.array(0.001), mx.array(0.001)
    )
    assert not mx.isfinite(norm).item()
    for group in ("params", "adam_m", "adam_v", "adam_t"):
        for k, v in before[group].items():
            assert mx.array_equal(after[group][k], v).item()


def test_native_dynamics_eval_matches_published_model(make_learner, monkeypatch):
    agent = make_learner(True, "adam", True)
    mbrl = agent.config.mbrl
    mbrl.dynamics_update_backend = mbrl.ac_update_backend = "mlx"
    mbrl.eval_window, mbrl.eval_batch = 32, 32
    rp = agent.ensure_replay()
    state, _, action, ctx, rank, frame = agent._imagination_start()
    for j in range(70):
        rp.add(
            state,
            action,
            action,
            ctx,
            rank,
            frame + j,
            torch.full_like(rank, j),
            torch.zeros_like(rank, dtype=torch.bool),
        )
    agent._fit_dynamics(defaultdict(list))
    hybrid = agent._mlx_dynamics_model()
    with monkeypatch.context() as patch:
        patch.setattr(
            hybrid,
            "publish_to_torch",
            lambda: pytest.fail("evaluation published model weights"),
        )
        torch.manual_seed(31)
        actual = agent._dynamics_eval()
    hybrid.publish_to_torch()
    mbrl.dynamics_update_backend = "torch"
    torch.manual_seed(31)
    expected = agent._dynamics_eval()
    assert actual.keys() == expected.keys()
    assert "dynamics_eval/k32_windows" in actual
    for k in expected:
        assert actual[k] == pytest.approx(expected[k], rel=2e-3, abs=2e-4), k


@pytest.mark.parametrize("bf16", [False, True])
def test_prenormalized_critic_fit_matches_minibatch_normalization(make_learner, bf16):
    from imitationlab.algorithms.common.model_based.mlx.actor_critic import (
        MLXActorCritic,
    )
    from mlx.utils import tree_flatten

    ac = MLXActorCritic(make_learner(False, "adam", bf16))
    dim = ac.critic_norm["mean"].size
    x = mx.random.normal((24, dim), key=mx.random.key(1))
    norm = {"mean": x.mean(0), "var": x.var(0)}
    y = mx.random.normal((24,), key=mx.random.key(2))
    perms = mx.argsort(
        mx.random.uniform(shape=(3, 24), key=mx.random.key(3)), axis=-1
    ).reshape(3, 4, 6)
    lr = mx.array(0.001)

    @mx.compile
    def fit_reference(state, norm, x, y, perms, lr):
        def loss(params, indices):
            return ((ac._value(params, norm, x[indices]) - y[indices]) ** 2).mean()

        losses = []
        for epoch in perms:
            for indices in epoch:
                value, grads = mx.value_and_grad(loss)(state["params"], indices)
                state, _ = ac.critic_step(state, grads, lr, lr)
                losses.append(value)
        return state, mx.stack(losses).mean()

    args = ac.critic_state, norm, x, y, perms, lr
    expected = dict(tree_flatten(fit_reference(*args)))
    for key, v in tree_flatten(ac.fit_critic(*args)):
        assert mx.array_equal(v, expected[key]).item(), key


def test_nonfinite_imagined_obs_does_not_poison_critic_norm(make_learner):
    from imitationlab.algorithms.common.model_based.mlx.actor_critic import (
        MLXActorCritic,
    )

    ac = MLXActorCritic(make_learner(False, "adam", False))
    dim = ac.critic_norm["mean"].size
    cobs = mx.random.normal((4, 3, dim), key=mx.random.key(7))
    cobs_bad = mx.where(
        (mx.arange(4)[:, None, None] == 0) & (mx.arange(3)[None, :, None] == 1),
        mx.array(float("nan")),
        cobs,
    )
    r = mx.zeros((4, 2))
    d = mx.zeros((4, 2))
    cont = mx.ones((4, 2))
    norm, _, _ = ac.targets(
        ac.critic_state["params"], ac.critic_norm, cobs_bad, r, d, cont
    )
    mx.eval(norm)
    assert bool(mx.isfinite(norm["mean"]).all().item())
    assert bool(mx.isfinite(norm["var"]).all().item())
    assert int(norm["count"].item()) == 4 * 3 - 1
    # A following clean target/fit step succeeds with finite parameters.
    norm2, x, y = ac.targets(ac.critic_state["params"], norm, cobs, r, d, cont)
    perms = mx.arange(x.shape[0]).reshape(1, 2, x.shape[0] // 2)
    state, loss = ac.fit_critic(ac.critic_state, norm2, x, y, perms, mx.array(0.001))
    mx.eval(state, loss, norm2)
    assert bool(mx.isfinite(loss).item())
    assert all(bool(mx.isfinite(v).all().item()) for v in state["params"].values())
