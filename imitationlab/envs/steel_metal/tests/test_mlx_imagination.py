"""Explicit imagined transitions, reference cursors and gradients against the Torch task."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from imitationlab.envs.isaaclab.task_model.g1_kinematics import (
    G1Kinematics,
    G1_TRACKED_BODY_NAMES,
)
from imitationlab.envs.isaaclab.task_model.g1_math import (
    G1ReferenceLibrary,
    G1MDP,
    joint_limits,
)
from imitationlab.envs.isaaclab.task_model.g1_task import G1TrackingTask

mx = pytest.importorskip("mlx.core")
from imitationlab.envs.isaaclab.task_model.mlx import task as m  # noqa: E402


def close(x, y, atol=2e-5):
    np.testing.assert_allclose(
        np.asarray(x), y.detach().cpu().numpy(), rtol=2e-4, atol=atol
    )


def arr(t):
    return mx.array(t.detach().cpu().numpy())


def fixture(lib=None):
    torch.manual_seed(42)
    qpos = torch.randn(60, 36) * 0.08
    qpos[:, 2] += 0.8
    qpos[:, 3] += 1
    qpos[:, 3:7] = torch.nn.functional.normalize(qpos[:, 3:7])
    if lib is None:
        lib = G1ReferenceLibrary.from_qpos(qpos, [41, 19], device="mps")
    q = joint_limits("mps").mean(-1)
    env = SimpleNamespace(
        g1_library=lib,
        g1_default_q=q,
        g1_action_scale=q * 0 + 0.25,
        step_dt=0.02,
        control_substeps=4,
        g1_mdp=G1MDP(lib, q, reward_heading_velocity=True, reward_kernel_scale=0.9),
    )
    task = G1TrackingTask(env, "mps", contact_reward=0.25, ref_contact_fix=True)
    task.bind_structured()
    task.bind_reference_setpoint()
    return task


def test_mlx_fk_cotangents():
    torch.manual_seed(11)
    fk, mfk = G1Kinematics(), m.MLXKinematics()
    args = [
        torch.randn(2, 3, *dims).requires_grad_()
        for dims in [(3,), (3, 3), (29,), (3,), (3,), (29,)]
    ]
    outs = fk.forward_with_velocity(*args, G1_TRACKED_BODY_NAMES)
    weights = [torch.randn_like(y) for y in outs]

    def objective(*xs):
        ys = mfk(*xs)
        return (
            sum((a * arr(b)).sum() for a, b in zip(ys, weights, strict=True))
            + (ys[0][..., 3, :] ** 2).sum()
        )

    loss = (
        sum((a * b).sum() for a, b in zip(outs, weights, strict=True))
        + outs[0][..., 3, :].square().sum()
    )
    grads = torch.autograd.grad(loss, args)
    xs = list(map(arr, args))
    for actual, expected in zip(mfk(*xs), outs, strict=True):
        close(actual, expected)
    for actual, expected in zip(
        mx.compile(mx.grad(objective, argnums=tuple(range(6))))(*xs), grads, strict=True
    ):
        close(actual, expected, 1e-4)
    assert mfk(*(x[:0] for x in xs))[0].shape == (0, 3, 14, 3)


@pytest.mark.parametrize("tables", [False, True])
def test_reference_observations_reward_and_gradients(tables):
    t = fixture()
    lib = t.library
    before = t.mlx_task()
    if tables:
        t.build_reference_tables(goal=True, bodies=True)
    mt = t.mlx_task()
    assert mt is t.mlx_task() and before.views["state"][0] is mt.views["state"][0]
    rank = torch.tensor([0, 1, 1], device="mps")
    frame = torch.tensor([17, 17, 18], device="mps")
    win = mt.prepare_reference(rank, frame, 3)
    s = lib.ref_state(rank, frame).clone()
    s[:, 2] -= 0.23
    ctx = torch.randn(3, 33, device="mps") * 0.01
    action = torch.randn(3, 29, device="mps")
    history = torch.randn(3, 10, 99, device="mps")
    noise = torch.rand(3, 99, device="mps") * 2 - 1
    bodies = mt.body_states(arr(s))
    for j in range(4):
        f = frame + j
        r = {k: v[:, j] for k, v in win.items()}
        ref = lib.gather(rank, f)
        for key, expected in zip(
            ("bp", "br", "bv", "bw"),
            (ref.body_pos, ref.body_rot, ref.body_lin_vel, ref.body_ang_vel),
            strict=True,
        ):
            close(r[key], expected)
        close(mt.clip_end(r), t.clip_end(rank, f))
        obs = mt.policy_obs(arr(history), r)
        expected = t.policy_obs_from_parts(history, s, rank, f)
        close(obs, expected)
        close(mt.reference_setpoint(obs), t.reference_setpoint(expected))
        prop = t.proprio_at(s, action, ctx, rank, f, False) + noise * t.mdp.noise_width
        close(mt.proprio(arr(s), arr(action), arr(ctx), r, arr(noise)), prop)
        close(
            mt.critic_obs(arr(s), arr(ctx), r, bodies[0]), t.critic_obs(s, ctx, rank, f)
        )
        reward, terms = mt.reward(arr(s), arr(action), -arr(action), r, bodies)
        total, parts = t.mdp.reward(
            s, action, -action, rank, f, ref=ref, contact=t._contact(rank, f)
        )
        close(reward, total)
        assert terms.keys() == parts.keys()
        for key in parts:
            close(terms[key], parts[key])
        close(mt.termination(arr(s), r), t.mdp.termination(s, rank, f))
        assert not mx.any(mt.termination(arr(s), r, imagine_termination=False)).item()
        assert not mx.any(
            mx.grad(lambda x: mt.termination(x, r, termination_gradient=False).sum())(
                arr(s)
            )
        ).item()

    # Short structured rollout with identical action-to-increment map, survival,
    # previous actions, and an endpoint bootstrap that reads predicted body positions.
    controls = torch.randn(3, 3, 29, device="mps").requires_grad_()
    mat = torch.randn(29, 70, device="mps") * 0.002
    state, prev, alive, total = s, action, 1, 0
    for j in range(3):
        a = controls[:, j]
        state = t.structured_integrate(state, a @ mat)
        reward, d = t.reward_and_termination(state, a, prev, ctx, rank, frame + j)
        total = total + 0.97**j * alive * reward
        alive = alive * (1 - d) * (~t.clip_end(rank, frame + j))
        prev = a
    total = total + 0.97**3 * alive * t.critic_obs(state, ctx, rank, frame + 3).mean(-1)
    (expected,) = torch.autograd.grad(total.sum(), controls)

    def value(actions):
        state, prev, alive, total = arr(s), arr(action), 1, 0
        for j in range(3):
            a = actions[:, j]
            state = mt.structured_integrate(state, a @ arr(mat))
            bodies = mt.body_states(state)
            r = {k: v[:, j + 1] for k, v in win.items()}
            reward, _ = mt.reward(state, a, prev, r, bodies)
            total = total + 0.97**j * alive * reward
            alive = alive * (1 - mt.termination(state, r)) * (~win["end"][:, j])
            prev = a
        return (
            total
            + 0.97**3 * alive * mt.critic_obs(state, arr(ctx), r, bodies[0]).mean(-1)
        ).sum()

    actual, grad = mx.compile(mx.value_and_grad(value))(arr(controls))
    close(actual, total.sum())
    close(grad, expected, 3e-6)


def test_shard_views_and_storage_replacement(tmp_path):
    import mmap

    from imitationlab.envs.steel_metal.tests.test_mapped import build, qpos

    lib = build(
        tmp_path,
        qpos()[:147],
        [40, 7, 100],
        goal_frames=10,
        max_shard_bytes=mmap.PAGESIZE,
    )
    t = fixture(lib)
    mt = t.mlx_task()
    assert len(mt.views["state"]) > 1 and len(mt.views["goal"]) > 1
    rank = torch.tensor([0, 1, 2, 2], device="mps")
    frame = torch.tensor([36, 6, 10, 95], device="mps")
    w = mx.compile(mt.reference_window)(arr(rank), arr(frame), 4)
    for j in range(5):
        close(w["goal"][:, j], lib.goal(rank, frame + j))
        close(w["bp"][:, j], lib.gather(rank, frame + j).body_pos)
    t._reference_contact = ~t._reference_contact
    new = t.mlx_task()
    assert new is not mt and new.views["state"] is mt.views["state"]
    np.testing.assert_array_equal(
        np.asarray(new.reference_window(arr(rank), arr(frame), 4)["contact"]),
        ~np.asarray(w["contact"]),
    )
