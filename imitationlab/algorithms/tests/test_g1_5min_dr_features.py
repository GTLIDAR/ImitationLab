"""CPU unit tests for the upstreamed G1 5-minute end-to-end DR training features."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn


from imitationlab.algorithms.common.model_based.config import (
    ModelBasedConfig,
    ModelBasedTrainerConfig,
    validate_options,
)
from imitationlab.algorithms.common.model_based.learner import deployed_policy
from imitationlab.algorithms.common.model_based.networks import RunningNorm
from imitationlab.algorithms.common.model_based.paired import Paired
from imitationlab.algorithms.tests.mbrl_harness import frames_for, make_agent
from imitationlab.envs.isaaclab.motion.adaptive import AdaptiveResetSampler
from imitationlab.envs.isaaclab.task_model.g1_contact import FEET
from imitationlab.envs.isaaclab.task_model.g1_kinematics import quat_wxyz_to_matrix
from imitationlab.envs.isaaclab.task_model.g1_math import CONTROL_DT, G1Mirror, unpack
from imitationlab.envs.isaaclab.task_model.g1_task import G1TrackingTask


class _FlatActor(nn.Module):
    def __init__(self, in_dim: int = 1720, out_dim: int = 29) -> None:
        super().__init__()
        self.obs_norm = RunningNorm(1720)
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ELU(),
            nn.Linear(64, 64),
            nn.ELU(),
            nn.Linear(64, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.obs_norm(x)
        if z.shape[-1] < self.net[0].in_features:
            pad = torch.zeros(
                *z.shape[:-1],
                self.net[0].in_features - z.shape[-1],
                device=z.device,
                dtype=z.dtype,
            )
            z = torch.cat((z, pad), dim=-1)
        return self.net(z)[..., :29]


def test_paired_actor_exact_mirror_equivariance() -> None:
    torch.manual_seed(0)
    actor = _FlatActor(in_dim=1728, out_dim=32)
    paired = Paired(actor, G1Mirror("cpu").actor_reflection())

    x = torch.randn(16, 1720)
    actor.obs_norm.update(x)
    paired.normalize()

    p_in = paired.p[:1720]
    s_in = paired.s[:1720]
    q_out = paired.q[:29]
    t_out = paired.t[:29]

    x_m = x.index_select(-1, p_in) * s_in
    y = actor(x)
    y_m = actor(x_m)
    expected = y.index_select(-1, q_out) * t_out
    assert torch.allclose(y_m, expected, atol=1e-5, rtol=1e-5)

    # Gradient projection + hidden cleanup preserves equivariance after an optimizer step.
    opt = torch.optim.SGD(actor.net.parameters(), lr=0.05)
    loss = (actor(x) ** 2).mean()
    loss.backward()
    paired.gradients()
    opt.step()
    paired.hidden()

    y2 = actor(x)
    y2_m = actor(x_m)
    assert torch.allclose(
        y2_m, y2.index_select(-1, q_out) * t_out, atol=1e-5, rtol=1e-5
    )


def test_adaptive_sampler_custom_fail_decay() -> None:
    lengths = torch.tensor([100, 100], dtype=torch.long)
    sampler = AdaptiveResetSampler(
        lengths, num_envs=4, fail_share=0.15, fail_decay=0.996, uniform_bins=True
    )
    assert sampler.fail_decay == pytest.approx(0.996)

    with pytest.raises(ValueError, match="fail_decay"):
        AdaptiveResetSampler(lengths, num_envs=4, fail_share=0.15, fail_decay=0.0)


def test_config_validation_for_5min_dr_options() -> None:
    class _DummyTask:
        policy_goal_dim = 730
        policy_obs_dim = 1720

        def bind_mirror(self) -> None:
            pass

        def root_drift(self, *args, **kwargs):
            pass

        def actor_tracking_aux(self, *args, **kwargs):
            pass

        def build_leg_clearance(self, *args, **kwargs):
            pass

    cfg = ModelBasedConfig(
        actor_mirror_symmetry=True,
        actor_local_aux_weight=0.84,
        critic_local_aux=True,
        actor_drift_weight=0.32,
        actor_drift_mode="huber_regime",
    )
    validate_options(ModelBasedTrainerConfig(mbrl=cfg), _DummyTask())

    bad_critic_aux = ModelBasedConfig(critic_local_aux=True, actor_local_aux_weight=0.0)
    with pytest.raises(ValueError, match="critic_local_aux"):
        validate_options(ModelBasedTrainerConfig(mbrl=bad_critic_aux), _DummyTask())

    bad_mode = ModelBasedConfig(actor_drift_mode="invalid")
    with pytest.raises(ValueError, match="actor_drift_mode"):
        validate_options(ModelBasedTrainerConfig(mbrl=bad_mode), _DummyTask())

    bad_sym = ModelBasedConfig(actor_mirror_symmetry=True, actor_arch="enc_dec")
    with pytest.raises(ValueError, match="actor_mirror_symmetry"):
        validate_options(ModelBasedTrainerConfig(mbrl=bad_sym), _DummyTask())


def test_bones_5min_dr_recipe_enables_domain_randomization() -> None:
    recipe = Path("experiments/recipes/g1/bones_5min_dr.args")
    assert recipe.is_file()
    lines = {
        line.strip()
        for line in recipe.read_text().splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    assert "env.observation_noise=true" in lines
    assert "env.randomize_context=true" in lines
    assert "env.reset_noise=true" in lines
    assert "agent.mbrl.actor_mirror_symmetry=true" in lines
    assert "agent.mbrl.actor_local_aux_weight=0.84" in lines
    assert "agent.mbrl.actor_drift_mode=huber_regime" in lines
    assert "env.reset_kinematic_prior=true" in lines


def _perturbed_states(task, *shape: int) -> torch.Tensor:
    states = task.library.states[: torch.Size(shape).numel()].clone()
    states = states + 0.15 * torch.randn_like(states)
    states[:, 3:7] = nn.functional.normalize(states[:, 3:7], dim=-1)
    return states.reshape(*shape, -1)


@pytest.mark.parametrize("shape", [(24,), (6, 4)])
def test_foot_support_matches_batched_matmul(shape) -> None:
    """The elementwise contractions against the ``@`` formula they replaced."""
    torch.manual_seed(0)
    task = make_agent(dynamics_drive_error=True, dynamics_foot_support=True).task

    def original(self, state, sole):
        p, quat, v, w, q, qd = unpack(state)
        pos, rot, vel, omega = self.kin.forward_with_velocity(
            p, quat_wxyz_to_matrix(quat), q, v, w, qd, FEET
        )
        arm = sole @ rot.mT
        height = pos[..., 2:3] + arm[..., 2] - 0.005
        velocity = vel.unsqueeze(-2) + torch.linalg.cross(omega.unsqueeze(-2), arm)
        normal = velocity[..., 2]
        z = height + 0.5 * CONTROL_DT * normal
        contact = torch.sigmoid((0.003 - z) * 180.0)
        slip = (velocity @ rot)[..., :2].mean(-2)
        parts = (
            (z / 0.012).tanh(),
            contact * normal,
            (slip * contact.amax(-1, keepdim=True)).tanh(),
        )
        return torch.cat(parts, -1).flatten(-2)

    # float64 after the shared kinematics isolates the two contractions.
    def fk64(*args):
        return tuple(x.double() for x in task.kin.forward_with_velocity(*args))

    double = SimpleNamespace(kin=SimpleNamespace(forward_with_velocity=fk64))
    states = _perturbed_states(task, *shape)
    states[..., 2] -= task.body_states(states)["pos"][..., 2].amin(-1) - 0.03
    for owner, sole, tol, grad_tol in (
        (double, task._sole.double(), 1e-13, 1e-6),
        (task, task._sole, 2e-5, 1e-4),
    ):
        x, y = (states.clone().requires_grad_() for _ in range(2))
        new = G1TrackingTask._foot_support(owner, x, sole)
        old = original(owner, y, sole)
        assert new.shape == (*shape, 20)
        torch.testing.assert_close(new, old, atol=tol, rtol=tol)
        cotangent = torch.randn_like(old)
        (gx,) = torch.autograd.grad(new, x, cotangent)
        (gy,) = torch.autograd.grad(old, y, cotangent)
        assert gy.abs().max() > 0.1
        torch.testing.assert_close(
            gx, gy, atol=grad_tol * float(gy.abs().max()), rtol=0
        )


@pytest.mark.parametrize("window", [False, True])
def test_termination_risk_is_one_at_the_hard_threshold(window) -> None:
    torch.manual_seed(0)
    task = make_agent().task
    rank, frame = torch.tensor([1, 0]), torch.tensor([15, 28])
    frames = frame[:, None] + torch.arange(5)
    states = task.library.ref_state(rank, frames)
    if window:
        rank = task.library.open_window(rank, frame, 5)
    risk = task.termination_risk(states, rank, frame)
    torch.testing.assert_close(risk, torch.zeros(2, 5), atol=1e-6, rtol=0)

    states[0, 2, 2] += 0.125  # half the height threshold
    # Reference roots are upright, so a roll of 60 degrees changes R_22 by 0.5.
    states[1, 3, 3:7] = torch.tensor([3**0.5 / 2, 0.5, 0.0, 0.0])
    expected = torch.zeros(2, 5)
    expected[0, 2], expected[1, 3] = 0.5, 0.5 / 0.8
    risk = task.termination_risk(states, rank, frame)
    torch.testing.assert_close(risk, expected, atol=1e-5, rtol=0)

    noisy = states.clone()
    noisy[..., 2] += 0.3 * torch.randn(2, 5)
    noisy[..., 3:7] = nn.functional.normalize(torch.randn(2, 5, 4), dim=-1)
    failed = task.mdp.termination(noisy, rank[:, None].expand(2, 5), frames, hard=True)
    assert failed.any() and not failed.all()
    assert torch.equal(task.termination_risk(noisy, rank, frame) > 1, failed)


def test_risk_uses_same_quaternion_normalization_as_hard_termination() -> None:
    task = make_agent().task
    rank = torch.tensor([1, 0])
    frame = torch.tensor([15, 28])
    states = task.library.ref_state(rank, frame).clone()
    # Unit to within one float32 ULP. Skipping normalization reverses both decisions.
    states[:, 3:7] = torch.tensor(
        [
            [0.7745965719223022, 0.6324555277824402, 0, 0],
            [0.7745967507362366, 0.632455587387085, 0, 0],
        ]
    )
    failed = task.mdp.termination(states, rank, frame, hard=True)
    assert failed.tolist() == [True, False]
    risk = task.termination_risk(states[:, None], rank, frame)
    assert torch.equal(risk[:, 0] > 1, failed)


@pytest.mark.parametrize("primary", [0.9, 0.0])
def test_shadow_averages_track_save_deploy_and_resume(tmp_path, primary) -> None:
    settings = dict(actor_ema=primary, actor_ema_extra=[0.9, 0.5])
    agent = make_agent(frames=frames_for(6), log_dir=tmp_path, **settings)
    early = agent._checkpoint_payload(0)["extra_policy_state_dicts"]["0.5"]
    torch.testing.assert_close(early, agent.policy.state_dict(), rtol=0, atol=0)
    agent.train()
    path = tmp_path / "model.pt"
    agent.save_model(path)
    data = torch.load(path, weights_only=False)
    shadows = data["extra_policy_state_dicts"]
    assert list(shadows) == ["0.9", "0.5"]
    assert data["extra_policy_updates"] == {"0.9": 5, "0.5": 5}
    if primary:  # the same decay gives the same average, bit for bit
        assert data["actor_ema_updates"] == 5
        torch.testing.assert_close(
            shadows["0.9"], data["policy_state_dict"], rtol=0, atol=0
        )

    env = agent.task.isaac_env
    default = deployed_policy(env, data, "cpu").state_dict()
    torch.testing.assert_close(default, data["policy_state_dict"], rtol=0, atol=0)
    weight = "module.actor.net.0.weight"
    assert not torch.equal(shadows["0.9"][weight], shadows["0.5"][weight])
    for key in shadows:
        loaded = deployed_policy(env, data, "cpu", ema_key=key).state_dict()
        torch.testing.assert_close(loaded, shadows[key], rtol=0, atol=0)
    with pytest.raises(KeyError, match="0.999"):
        deployed_policy(env, data, "cpu", ema_key="0.999")

    light = {}
    writer = SimpleNamespace(submit=lambda payload, _path: light.update(payload))
    agent._write_light_checkpoint(writer)
    assert list(light["extra_policy_state_dicts"]) == ["0.9", "0.5"]

    resumed = make_agent(frames=frames_for(8), log_dir=tmp_path, **settings)
    resumed.load_model(str(path))
    torch.testing.assert_close(
        resumed._checkpoint_payload(0)["extra_policy_state_dicts"], shadows
    )
    resumed.train()
    assert [avg.updates for avg in resumed._averages()][-1] > 5
    with pytest.raises(ValueError, match="actor_ema_extra"):
        make_agent(actor_ema=primary).load_model(str(path))


def test_default_checkpoint_has_no_new_entries() -> None:
    payload = make_agent(actor_ema=0.9)._checkpoint_payload(0)
    assert not {"extra_policy_state_dicts", "extra_policy_updates"} & set(payload)
    assert not [key for key in payload["policy_meta"] if key.startswith("actor_res")]
    assert "actor_arch" not in payload["policy_meta"]


@pytest.mark.parametrize("extra", [[0.99, 1.0], [0.0], [0.9, 0.9]])
def test_invalid_shadow_average(extra):
    with pytest.raises(ValueError, match="actor_ema_extra"):
        make_agent(actor_ema_extra=extra)
