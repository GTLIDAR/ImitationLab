"""Parity of the Warp G1 terms with ``G1MDP`` and ``G1ReferenceLibrary``."""

# ruff: noqa: E402  (imports follow the optional-dependency skips)

from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest
import torch

mdp2 = pytest.importorskip("isaaclab_experimental.mdp2")
wp = pytest.importorskip("warp")

from isaaclab.actuators.actuator_collection import ActuatorTargetCommand
from isaaclab.utils.io import dump_yaml
from isaaclab.utils.warp import ProxyArray
from isaaclab_experimental.mdp2.mdp.rewards import value as scalar_value

from imitationlab.envs.isaaclab.contracts.tracking_metrics import mpjpe_local_global
from imitationlab.envs.isaaclab.envs.graph_step import counter_rng
from imitationlab.envs.isaaclab.task_model.g1_kinematics import (
    quat_wxyz_to_matrix,
)
from imitationlab.envs.isaaclab.task_model.g1_math import (
    CONTROL_DT,
    G1MDP,
    RESET_NOISE_WIDTHS,
    G1ReferenceLibrary,
    joint_limits,
    rotation_error_sq,
)
from imitationlab.envs.isaaclab.task_model.quat import quat_exp, quat_mul
from imitationlab.envs.isaaclab.task_model.rotations import mat_to_quat
from imitationlab.envs.isaaclab.tasks.common import warp as common
from imitationlab.envs.isaaclab.tests import clock_example
from imitationlab.envs.isaaclab.tests.warp_probes import (
    g1_goal_kernel,
    g1_critic_features_kernel,
)
from imitationlab.envs.isaaclab.tasks.locomotion.mdp.history import (
    STREAM_ANGULAR_VELOCITY,
    STREAM_JOINT,
    STREAM_LINEAR_VELOCITY,
    STREAM_OFFSET,
    STREAM_POSITION,
    STREAM_RESET_PROPRIO,
    STREAM_ROTATION,
    STREAM_STEP_PROPRIO,
    g1_masked_reset_kernel,
    reset_joint_offsets,
    append_history,
    shift_history,
)
from imitationlab.envs.isaaclab.tasks.locomotion.mdp.observations import (
    g1_critic_explicit_kernel,
    g1_critic_latent_kernel,
    g1_policy_explicit_kernel,
    g1_policy_latent_kernel,
)
from imitationlab.envs.isaaclab.tasks.locomotion.mdp.rewards import (
    ERROR_NAMES,
)
from imitationlab.envs.isaaclab.tasks.locomotion.mdp.kinematics import (
    g1_body_link_velocity_kernel,
    make_chain,
    make_reference,
)
from imitationlab.envs.isaaclab.task_model.g1_math import REWARD_STDS, REWARD_WEIGHTS
from imitationlab.envs.isaaclab.tasks.locomotion.mdp.actions import (
    g1_action_target,
    g1_action_target_kernel,
)
from imitationlab.envs.isaaclab.tasks.locomotion.mdp.terminations import (
    g1_tracking_failed,
    g1_tracking_failed_kernel,
)
from imitationlab.envs.isaaclab.tasks.locomotion.config.g1.g1_env_cfg import (
    ImitationG1EnvCfg,
)
from imitationlab.envs.isaaclab.tasks.locomotion.interface import G1Interface
from imitationlab.envs.isaaclab.tasks.locomotion.task import CriticCfg, G1TaskCfg
from imitationlab.envs.isaaclab.tasks.locomotion.mdp.commands.motion_reference import (
    G1Reference,
)
from isaaclab.utils import configclass

LENGTHS = (15, 25, 40)
WORLDS = 9
JOINTS = 31  # two more solver joints than the task drives
BODIES = 17
SEED = 1234


def close(actual, expected, tol=1e-5):
    if isinstance(actual, wp.array):
        actual = wp.to_torch(actual)
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)


def f32(t):
    return wp.from_torch(t.contiguous(), dtype=wp.float32)


def i32(t):
    return wp.from_torch(t.int().contiguous(), dtype=wp.int32)


def typed(t, dtype):
    return wp.from_torch(t.contiguous(), dtype=dtype)


def launch(kernel, dim, device, *inputs):
    wp.launch(kernel, dim=dim, inputs=list(inputs), device=device)


@pytest.fixture(
    scope="module",
    params=["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)],
)
def bank(request):
    device = request.param
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("No CUDA device")
    gen = torch.Generator().manual_seed(0)

    def rand(*shape):
        return 2 * torch.rand(*shape, generator=gen) - 1

    clips = []
    for length in LENGTHS:
        t = torch.linspace(0, 1, length)[:, None]
        pos = torch.tensor([0.0, 0.0, 0.8]) + t * rand(3) * 0.3
        quat = quat_exp(rand(3) * 0.3 + t * rand(3))
        joints = rand(29) * 0.2 + t * rand(29) * 0.5
        clips.append(torch.cat((pos, quat, joints), -1))
    qpos = torch.cat(clips).to(device)
    library = G1ReferenceLibrary.from_qpos(qpos, list(LENGTHS), device=device)
    default_q = (rand(29) * 0.3).to(device)
    mdp = G1MDP(library, default_q)

    rank = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2], device=device)
    # The start, the middle and the last or near-last frame of each clip.
    frame = torch.tensor([0, 7, 14, 3, 20, 23, 1, 30, 38], device=device)
    state = library.ref_state(rank, frame).clone()
    noise = rand(WORLDS, 71).to(device) * 0.15
    state += noise
    state[:, 3:7] = torch.nn.functional.normalize(state[:, 3:7], dim=-1)
    context = rand(WORLDS, 33).to(device)
    context[:, 1:30] *= 0.01
    joint_ids = torch.randperm(JOINTS, generator=gen)[:29].to(device)
    body_ids = torch.randperm(BODIES, generator=gen)[:14].to(device)
    origins = (rand(WORLDS, 3) * 3).to(device)
    return SimpleNamespace(
        device=device,
        rand=lambda *shape: rand(*shape).to(device),
        library=library,
        mdp=mdp,
        ref=make_reference(library),
        chain=make_chain(library.kin, library.body_names, device),
        rank=rank,
        frame=frame,
        wrank=f32(rank.float()),
        wframe=f32(frame.float()),
        state=state,
        context=context,
        default_q=default_q,
        joint_ids=joint_ids,
        body_ids=body_ids,
        origins=origins,
    )


def zeros(bank, *shape, dtype=torch.float32):
    return torch.zeros(shape, dtype=dtype, device=bank.device)


def xyzw(quat):
    return torch.cat((quat[..., 1:], quat[..., :1]), -1)


def test_rng_is_counter_rng(bank):
    @wp.kernel
    def draw(
        seed: wp.uint64,
        counter: wp.array(dtype=wp.int32),
        out: wp.array2d(dtype=wp.float32),
    ):
        w, c = wp.tid()
        out[w, c] = common.uniform_f32(common.rng_key(seed, 13, w, counter[w]), c)

    index = torch.arange(64, device=bank.device)
    counter = index * 7 % 11
    out = zeros(bank, 64, 29)
    launch(draw, (64, 29), bank.device, wp.uint64(SEED), i32(counter), f32(out))
    expected = counter_rng.uniform(SEED, 13, index, counter, width=29)
    assert torch.equal(out, expected)


def test_quaternions(bank):
    @wp.kernel
    def apply(
        q: wp.array(dtype=wp.vec4),
        p: wp.array(dtype=wp.vec4),
        v: wp.array(dtype=wp.vec3),
        product: wp.array(dtype=wp.vec4),
        rotated: wp.array(dtype=wp.vec3),
        back: wp.array(dtype=wp.vec3),
        six: wp.array(dtype=common.Vec6),
        exp: wp.array(dtype=wp.vec4),
    ):
        i = wp.tid()
        product[i] = common.quat_mul(q[i], p[i])
        rotated[i] = common.quat_apply(q[i], v[i])
        back[i] = common.quat_inv_apply(q[i], rotated[i])
        six[i] = common.quat_to_rot6d(q[i])
        exp[i] = common.quat_exp(v[i])

    q, p, v = bank.rand(8, 4), bank.rand(8, 4), bank.rand(8, 3)
    v[0] = 0.0
    product, exp = zeros(bank, 8, 4), zeros(bank, 8, 4)
    rotated, back, six = zeros(bank, 8, 3), zeros(bank, 8, 3), zeros(bank, 8, 6)
    launch(
        apply, 8, bank.device,
        typed(q, wp.vec4), typed(p, wp.vec4), typed(v, wp.vec3), typed(product, wp.vec4),
        typed(rotated, wp.vec3), typed(back, wp.vec3), typed(six, common.Vec6), typed(exp, wp.vec4),
    )  # fmt: skip
    matrix = quat_wxyz_to_matrix(q)
    close(product, quat_mul(q, p))
    close(rotated, (matrix @ v[..., None])[..., 0])
    close(back, v)
    close(six, matrix[:, :, :2].reshape(8, 6))
    close(exp, quat_exp(v))


def test_action_target(bank):
    action, scale = bank.rand(WORLDS, 29), bank.rand(29).abs()
    target = bank.rand(WORLDS, JOINTS)
    before = target.clone()
    offset = bank.context[:, 1:30]
    launch(
        g1_action_target_kernel, WORLDS, bank.device,
        f32(action), i32(bank.joint_ids), f32(bank.default_q), f32(offset), f32(scale), f32(target),
    )  # fmt: skip
    before[:, bank.joint_ids] = bank.default_q + offset + scale * action
    close(target, before)

    # Manual controls stage the same targets, in the same joint order.
    command = create_autospec(ActuatorTargetCommand, instance=True)
    env = _unbound_env()
    env.scene = {
        "robot": SimpleNamespace(actuators=SimpleNamespace(target_command=command))
    }
    env.joint_ids = bank.joint_ids
    env.history.action = torch.empty_like(action)
    env.g1_default_q = bank.default_q
    env.g1_context = bank.context
    env.g1_action_scale = scale
    env.g1_apply_action(action)
    command.set_position_index.assert_called_once()
    args = command.set_position_index.call_args.kwargs
    assert torch.equal(env.history.action, action)
    assert torch.equal(args["joint_ids"], bank.joint_ids)
    close(args["value"], target[:, bank.joint_ids])


def _unbound_env(*, state_only=False, command_dim=None):
    env = G1Interface.__new__(G1Interface)
    env.env = SimpleNamespace()
    env.cfg = ImitationG1EnvCfg(
        state_only_observations=state_only, episode_length_s=5 * CONTROL_DT
    )
    env.cfg.resolve()
    if command_dim is not None:
        env.cfg.task.observations.policy.features.params["width"] = 990 + command_dim
        env.cfg.task.observations.critic.features.params["width"] = 184 + command_dim
    env.history = SimpleNamespace()
    env.reference = G1Reference.__new__(G1Reference)
    return env


def test_live_state(bank):
    s = bank.state
    pose = torch.cat((s[:, :3] + bank.origins, xyzw(s[:, 3:7])), -1)
    q, qd = bank.rand(WORLDS, JOINTS), bank.rand(WORLDS, JOINTS)
    com_b = bank.rand(WORLDS, 2, 3) * 0.1
    omega = s[:, 10:13]
    lever = (quat_wxyz_to_matrix(s[:, 3:7]) @ com_b[:, 0, :, None])[..., 0]
    com_vel = torch.cat((s[:, 7:10] + torch.linalg.cross(omega, lever), omega), -1)
    env = _unbound_env()
    cache = {
        "root_lin": zeros(bank, WORLDS, 3),
        "root_ang": zeros(bank, WORLDS, 3),
        "state": zeros(bank, WORLDS, 71),
        "calibration": {
            "com_pos_b": typed(com_b, wp.vec3),
            "joint_ids": i32(bank.joint_ids),
        },
    }
    args = dict(
        pose=pose, com_vel=com_vel, q=q, qd=qd, origins=bank.origins, cache=cache
    )
    env.state = SimpleNamespace(arguments={"quantities.live": args})
    out = env.cfg.task.quantities.live.term.torch.compute(**args)
    close(cache["root_lin"], s[:, 7:10])
    expected = s.clone()
    expected[:, 13:42] = q[:, bank.joint_ids]
    expected[:, 42:] = qd[:, bank.joint_ids]
    close(out, expected)
    close(env.g1_state(), expected)


@pytest.mark.parametrize("noisy", [False, True])
def test_proprio_and_rings(bank, noisy):
    action = bank.rand(WORLDS, 29)
    rings = [bank.rand(WORLDS, 10, d) for d in (71, 29, 99)]
    old = [r.clone() for r in rings]
    counter = torch.arange(WORLDS, device=bank.device)

    def run(buffers, count):
        launch(shift_history, (WORLDS, 99), bank.device, *(f32(b) for b in buffers))
        launch(
            append_history, WORLDS, bank.device,
            f32(bank.state), f32(action), f32(bank.context), bank.wrank, bank.wframe, bank.ref,
            f32(bank.default_q), f32(bank.mdp.noise_width), noisy, wp.uint64(SEED), i32(count),
            *(f32(b) for b in buffers),
        )  # fmt: skip

    run(rings, counter)
    expected = bank.mdp.proprio(bank.state, action, bank.context, bank.rank, bank.frame)
    if noisy:
        u = counter_rng.uniform(
            SEED, STREAM_STEP_PROPRIO,
            torch.arange(WORLDS, device=bank.device), counter, width=99,
        )  # fmt: skip
        noise = (2 * u - 1) * bank.mdp.noise_width
        assert (noise.abs() <= bank.mdp.noise_width).all() and noise.abs().sum() > 0
        expected = expected + noise
    close(rings[2][:, -1], expected)
    for new, previous, latest in zip(rings, old, (bank.state, action, None)):
        assert torch.equal(new[:, :-1], previous[:, 1:])
        if latest is not None:
            assert torch.equal(new[:, -1], latest)
    again = [r.clone() for r in old]
    run(again, counter)
    assert all(torch.equal(a, b) for a, b in zip(again, rings))
    run(again, counter + 1)
    assert torch.equal(again[2][:, -1], rings[2][:, -1]) is not noisy


@pytest.mark.parametrize("noisy", [False, True])
@pytest.mark.parametrize("guard", [False, True])
def test_masked_reset(bank, noisy, guard):
    n, device = WORLDS, bank.device
    mask = torch.tensor([1, 0, 1, 1, 0, 1, 1, 0, 1], device=device).bool()
    hard = joint_limits(device) * 0.3  # tight enough that the clamp acts
    ref = make_reference(bank.library, body_table=False)
    table = bank.library.states.clone()
    if guard:
        hard[11:17] = joint_limits(device)[11:17]
        table[:, 13 + 15] = -1.1
        table[:, 13 + 16] = 0.9
        table[::2, 13 + 11] = -2.55
        table[1::2, 13 + 12] = 2.52
        table[0, 13 + 15] = -0.5
        table[0, 13 + 12] = 2.35
        ref.states = f32(table)
    snapshot = table.clone()
    com_b = bank.rand(n, 2, 3) * 0.1
    counter = torch.arange(n, device=device).int()
    start_counter = counter.clone()
    context = bank.context.clone()
    pose, com_vel = bank.rand(n, 7), bank.rand(n, 6)
    q, qd, target = (bank.rand(n, JOINTS) for _ in range(3))
    states, actions, proprio = (bank.rand(n, 10, d) for d in (71, 29, 99))
    buffers = (
        context,
        pose,
        com_vel,
        q,
        qd,
        target,
        states,
        actions,
        proprio,
    )
    before = [b.clone() for b in buffers]
    if noisy:
        launch(
            reset_joint_offsets,
            n,
            device,
            typed(mask, wp.bool),
            wp.uint64(SEED),
            wp.from_torch(counter),
            f32(context),
        )
    launch(
        g1_masked_reset_kernel, n, device,
        typed(mask, wp.bool), bank.wrank, bank.wframe, ref,
        f32(bank.default_q), f32(bank.mdp.noise_width), f32(hard[:, 0]), f32(hard[:, 1]),
        i32(bank.joint_ids), typed(bank.origins, wp.vec3), typed(com_b, wp.vec3),
        noisy, noisy, guard, wp.uint64(SEED), wp.from_torch(counter, dtype=wp.int32),
        f32(context), typed(pose, wp.transformf), typed(com_vel, wp.spatial_vectorf),
        f32(q), f32(qd), f32(target), f32(states), f32(actions), f32(proprio),
    )  # fmt: skip
    for new, old in zip(buffers, before):
        assert torch.equal(new[~mask], old[~mask])
    assert torch.equal(counter, start_counter + mask.int())

    env = torch.arange(n, device=device)

    def uniform(stream, width):
        return counter_rng.uniform(SEED, stream, env, start_counter, width=width)

    assert torch.equal(table, snapshot)
    state = table[bank.library.start[bank.rank] + bank.frame].clone()
    expected_context = bank.context.clone()
    if noisy:

        def symmetric(stream, name):
            width = state.new_tensor(RESET_NOISE_WIDTHS[name])
            return (2 * uniform(stream, 3) - 1) * width

        state[:, :3] += symmetric(STREAM_POSITION, "position")
        rotvec = symmetric(STREAM_ROTATION, "rotation")
        state[:, 3:7] = quat_mul(quat_exp(rotvec), state[:, 3:7])
        state[:, 7:10] += symmetric(STREAM_LINEAR_VELOCITY, "linear_velocity")
        state[:, 10:13] += symmetric(STREAM_ANGULAR_VELOCITY, "angular_velocity")
        state[:, 13:42] += -0.1 + 0.2 * uniform(STREAM_JOINT, 29)
        expected_context[:, 1:30] = -0.01 + 0.02 * uniform(STREAM_OFFSET, 29)
    state[:, 13:42] = state[:, 13:42].clamp(hard[:, 0], hard[:, 1])
    if guard:
        sign = state.new_tensor([1.0, -1.0])
        roll = state[:, 28:30]
        replacement = torch.where(state[:, 24:26].abs() > 2.35, 0.42, 0.10)
        roll.copy_(torch.where(roll * sign < -0.50, replacement * sign, roll))
    proprio_row = bank.mdp.proprio(
        state, zeros(bank, n, 29), expected_context, bank.rank, bank.frame
    )
    if noisy:
        u = uniform(STREAM_RESET_PROPRIO, 99)
        proprio_row = proprio_row + (2 * u - 1) * bank.mdp.noise_width

    m = mask
    close(context[m], expected_context[m])
    close(states[m], state[:, None].expand(-1, 10, -1)[m])
    close(proprio[m], proprio_row[:, None].expand(-1, 10, -1)[m])
    assert not actions[m].any()
    close(pose[m], torch.cat((state[:, :3] + bank.origins, xyzw(state[:, 3:7])), -1)[m])
    omega = state[:, 10:13]
    lever = (quat_wxyz_to_matrix(state[:, 3:7]) @ com_b[:, 0, :, None])[..., 0]
    linear = state[:, 7:10] + torch.linalg.cross(omega, lever)
    close(com_vel[m], torch.cat((linear, omega), -1)[m])
    for new, old, value in (
        (q, before[3], state[:, 13:42]),
        (qd, before[4], state[:, 42:]),
        (target, before[5], state[:, 13:42]),
    ):
        old[:, bank.joint_ids] = value
        close(new[m], old[m])


def live_bodies(bank):
    """Perturbed simulator bodies, and their ``G1MDP`` body state."""
    pos, rot, lin, ang = bank.mdp.body_states(bank.state)
    n, ids = WORLDS, bank.body_ids
    pos = pos + 0.05 * bank.rand(n, 14, 3)
    rot = quat_wxyz_to_matrix(quat_exp(0.1 * bank.rand(n, 14, 3))) @ rot
    lin = lin + 0.2 * bank.rand(n, 14, 3)
    ang = ang + 0.3 * bank.rand(n, 14, 3)
    quat = mat_to_quat(rot)
    pose = zeros(bank, n, BODIES, 7)
    pose[..., 6] = 1.0
    pose[:, ids] = torch.cat((pos + bank.origins[:, None], xyzw(quat)), -1)
    full_lin, full_ang = zeros(bank, n, BODIES, 3), zeros(bank, n, BODIES, 3)
    full_lin[:, ids], full_ang[:, ids] = lin, ang
    # The same rounding as the simulator path: world positions minus origins.
    body = (
        pose[:, ids, :3] - bank.origins[:, None],
        quat_wxyz_to_matrix(quat),
        lin,
        ang,
    )
    return pose, full_lin, full_ang, body


def test_body_link_velocity(bank):
    pose, lin, ang, _ = live_bodies(bank)
    com_b = bank.rand(WORLDS, BODIES, 3) * 0.1
    rot = quat_wxyz_to_matrix(torch.roll(pose[..., 3:], 1, -1))
    com = lin + torch.linalg.cross(ang, (rot @ com_b[..., None])[..., 0])
    out_lin, out_ang = zeros(bank, WORLDS, BODIES, 3), zeros(bank, WORLDS, BODIES, 3)
    launch(
        g1_body_link_velocity_kernel, (WORLDS, BODIES), bank.device,
        typed(pose, wp.transformf), typed(torch.cat((com, ang), -1), wp.spatial_vectorf),
        typed(com_b, wp.vec3), typed(out_lin, wp.vec3), typed(out_ang, wp.vec3),
    )  # fmt: skip
    close(out_lin, lin)
    close(out_ang, ang)


@pytest.mark.parametrize(("scale", "heading_velocity"), [(1.0, False), (1.7, True)])
@pytest.mark.parametrize("custom", [False, True])
def test_reward_and_metrics(bank, scale, heading_velocity, custom):
    from imitationlab.envs.isaaclab.task_model.g1_task import G1TrackingTask
    from imitationlab.envs.isaaclab.tasks.locomotion.mdp.metrics import (
        G1TrackingMetrics,
    )

    cfg = ImitationG1EnvCfg(
        reward_kernel_scale=scale, reward_heading_velocity=heading_velocity
    )
    if custom:
        for i, name in enumerate(REWARD_WEIGHTS):
            getattr(cfg.task.rewards, name).weight *= i + 2
        cfg.task.rewards.root_ori = None
        cfg.task.rewards.body_pos.params["std"] = 0.2
    cfg.resolve()
    env = SimpleNamespace(
        cfg=cfg,
        g1_default_q=bank.default_q,
        g1_library=bank.library,
        step_dt=CONTROL_DT,
    )
    task = G1TrackingTask(env, bank.device)
    mdp = task.mdp
    assert task.describe()["reward_terms"] == cfg.task.rewards.weights()
    assert ("reward_stds" in task.describe()) == custom
    assert mdp.reward_heading_velocity == heading_velocity
    assert mdp.reward_kernel_scale == scale

    pose, lin, ang, body = live_bodies(bank)
    action = bank.rand(WORLDS, 29)
    history = bank.rand(WORLDS, 10, 29)
    old_history = history.clone()
    tracker = G1TrackingMetrics(WORLDS, bank.device, 10)
    cache = dict(
        calibration={
            "body_ids": i32(bank.body_ids),
            "soft_lower": f32(mdp.soft_lo),
            "soft_upper": f32(mdp.soft_hi),
        },
        body_lin=lin,
        body_ang=ang,
        metrics=tracker,
        reference=SimpleNamespace(table=bank.ref, table_indices=lambda rank: rank),
    )
    from imitationlab.envs.isaaclab.tasks.locomotion.mdp import metrics as measures

    # The COM conversion is tested separately with nonzero offsets.
    cache["calibration"]["com_pos_b"] = typed(torch.zeros_like(lin), wp.vec3)
    arguments = (
        bank.state,
        action,
        history,
        bank.rank.float()[:, None],
        bank.frame.float(),
        pose,
        torch.cat((lin, ang), dim=-1),
        bank.origins,
        heading_velocity,
        cache,
    )
    errors = measures.tracking_errors(*arguments)
    first = errors.clone()
    measures.tracking_errors(*arguments)
    assert torch.equal(first, errors)
    assert torch.equal(history, old_history)
    metrics = tracker.metrics

    total, expected = mdp.reward(
        bank.state, action, old_history[:, -1], bank.rank, bank.frame, body_state=body
    )
    assert expected.keys() == REWARD_WEIGHTS.keys()
    terms = {
        name: term
        for name, term in cfg.task.to_task_cfg().rewards.items()
        if term is not None
    }
    assert ("root_ori" in terms) is not custom
    live = torch.zeros_like(total)
    for name, term in terms.items():
        ((argument, source),) = term.inputs.items()
        measured = errors[:, ERROR_NAMES.index(source.field)]
        value = term.term.torch.compute(**{argument: measured}, **term.params)
        part = value * term.weight * CONTROL_DT
        close(part, expected[name])
        live += part
    close(live, total)
    if custom:
        assert not expected["root_ori"].any()
        assert mdp.reward_weights["action_rate"] == -0.8

    ref = bank.library.gather(bank.rank, bank.frame)
    local, global_ = mpjpe_local_global(
        body[0], bank.state[:, :3], ref.body_pos, ref.root_pos
    )
    close(metrics[:, 0], local * 1000, 1e-3)  # millimetres
    close(metrics[:, 1], global_ * 1000, 1e-3)
    close(metrics[:, 2], (ref.root_pos - bank.state[:, :3]).norm(dim=-1))
    rotation = quat_wxyz_to_matrix(bank.state[:, 3:7])
    close(metrics[:, 3], rotation_error_sq(ref.root_rot, rotation).sqrt())


def test_tracking_risk_at_failure_boundary(bank):
    ref = zeros(bank, 1, 7)
    ref[:, 3] = 1
    state = ref.repeat(9, 1)
    state[0, 2] = 0.25
    state[1, 2] = torch.nextafter(state[0, 2], state[0, 3])
    # One-ulp changes in normalization or fused arithmetic can flip these tilts.
    state[2:5, 3:7] = ref.new_tensor(
        [
            [0.77459657, 0.63245553, 0, 0],
            [0.77459675, 0.63245559, 0, 0],
            [0.77459669, 0.1003, 0.62445170, 0],
        ]
    )
    state[5, 3:7] = ref.new_tensor([3**0.5, 1, 0, 0])  # scaled 60-degree roll
    state[6, 2] = torch.nan
    state[7, 4] = torch.nan
    state[8, 3] = torch.inf
    n = len(state)
    cursor = f32(zeros(bank, n))
    failed = zeros(bank, n, dtype=torch.bool)
    risk = zeros(bank, n)
    launch(
        g1_tracking_failed_kernel, n, bank.device, f32(state), cursor, cursor,
        f32(ref), i32(zeros(bank, 1)), i32(zeros(bank, 1) + 1),
        typed(failed, wp.bool), f32(risk),
    )  # fmt: skip
    assert failed[:2].tolist() == [False, True]
    assert risk[0] == 1
    close(risk[2:6], ref.new_tensor([1, 1, 1, 0.625]), tol=5e-7)
    assert torch.equal(risk[:6] > 1, failed[:6])
    assert not torch.isfinite(risk[6:]).any()


def test_termination_and_finished(bank):
    state = bank.library.ref_state(bank.rank, bank.frame).clone()
    state[1, 2] += 0.3
    state[2, 2] += 0.2
    state[4, 3:7] = quat_mul(quat_exp(state.new_tensor([2.5, 0.0, 0.0])), state[4, 3:7])
    failed = zeros(bank, WORLDS, dtype=torch.bool)
    launch(
        g1_tracking_failed_kernel, WORLDS, bank.device,
        f32(state), bank.wrank, bank.wframe, bank.ref.states, bank.ref.start, bank.ref.length,
        typed(failed, wp.bool), None,
    )  # fmt: skip
    expected = bank.mdp.termination(state, bank.rank, bank.frame, hard=True)
    assert expected.any() and not expected.all()
    assert torch.equal(failed, expected)

    @wp.kernel
    def finished(
        frame: wp.array(dtype=wp.float32),
        rank: wp.array(dtype=wp.float32),
        lengths: wp.array(dtype=wp.int32),
        out: wp.array(dtype=wp.bool),
    ):
        w = wp.tid()
        out[w] = clock_example.is_reference_finished(w, frame, rank, lengths)

    out = zeros(bank, WORLDS, dtype=torch.bool)
    launch(
        finished,
        WORLDS,
        bank.device,
        bank.wframe,
        bank.wrank,
        bank.ref.length,
        typed(out, wp.bool),
    )
    assert torch.equal(out, bank.frame >= bank.library.length[bank.rank] - 1)
    assert out.any() and not out.all()


def test_critic_features_and_goal(bank):
    features = bank.mdp.critic_features(bank.state, bank.context, bank.rank, bank.frame)
    goal = bank.library.goal(bank.rank, bank.frame, 10)
    common_args = (
        f32(bank.state),
        f32(bank.context),
        bank.wrank,
        bank.wframe,
        bank.ref,
        bank.chain,
    )
    out = zeros(bank, WORLDS, 184)
    launch(
        g1_critic_features_kernel,
        WORLDS,
        bank.device,
        *common_args,
        f32(out),
    )
    close(out, features)
    goals = zeros(bank, WORLDS, 730)
    launch(
        g1_goal_kernel,
        (WORLDS, 10),
        bank.device,
        bank.wrank,
        bank.wframe,
        bank.ref,
        f32(goals),
    )
    close(goals, goal)
    critic = zeros(bank, WORLDS, 914)
    launch(
        g1_critic_explicit_kernel,
        (WORLDS, 10),
        bank.device,
        *common_args,
        f32(critic),
    )
    close(critic, torch.cat((features, goal), -1))

    proprio = bank.rand(WORLDS, 10, 99)
    policy = zeros(bank, WORLDS, 1720)
    launch(
        g1_policy_explicit_kernel, (WORLDS, 10), bank.device,
        f32(proprio), bank.wrank, bank.wframe, bank.ref, f32(policy),
    )  # fmt: skip
    close(policy, torch.cat((proprio.flatten(1), goal), -1))

    command = bank.rand(WORLDS, 16)
    latent = zeros(bank, WORLDS, 1006)
    launch(
        g1_policy_latent_kernel,
        (WORLDS, 1006),
        bank.device,
        f32(proprio),
        f32(command),
        f32(latent),
    )
    assert torch.equal(latent, torch.cat((proprio.flatten(1), command), -1))
    latent_critic = zeros(bank, WORLDS, 200)
    launch(
        g1_critic_latent_kernel,
        WORLDS,
        bank.device,
        *common_args,
        f32(command),
        f32(latent_critic),
    )
    close(latent_critic, torch.cat((features, command), -1))


def _compile_task(task, backend="warp"):
    fields = {
        "body_link_pose_w": mdp2.FieldSchema(("bodies",), dtype=wp.transformf),
        "body_com_vel_w": mdp2.FieldSchema(("bodies",), dtype=wp.spatial_vectorf),
        "root_link_pose_w": mdp2.FieldSchema(dtype=wp.transformf, writable=True),
        "root_com_vel_w": mdp2.FieldSchema(dtype=wp.spatial_vectorf, writable=True),
        **{
            name: mdp2.FieldSchema(("joints",), writable=True)
            for name in ("joint_pos", "joint_vel", "joint_pos_target")
        },
    }
    robot = mdp2.EntitySchema(
        {
            "joints": tuple(f"joint{i}" for i in range(29)),
            "bodies": tuple(f"body{i}" for i in range(14)),
        },
        fields,
    )
    scene = mdp2.EntitySchema({}, {"env_origins": mdp2.FieldSchema(dtype=wp.vec3)})
    schema = mdp2.SceneSchema(
        num_worlds=4, step_dt=CONTROL_DT, entities={"robot": robot, "scene": scene}
    )
    builder = mdp2.MDPBuilder(schema)
    builder.add_task(task)
    return builder.finalize(
        device="cpu", backend=backend, diagnostics=True, final_observations=True
    )


@pytest.mark.parametrize(
    "state_only,command_dim", [(True, None), (False, None), (False, 16)]
)
def test_g1_native_task_builds_without_physics(state_only, command_dim):
    env = _unbound_env(state_only=state_only, command_dim=command_dim)
    mdp = _compile_task(env.cfg.task)
    assert mdp.action_dim == 29
    outputs = mdp.observation_layouts
    if state_only:
        assert all(name.startswith("state/") for name in outputs)
    else:
        dim = command_dim or 730
        assert outputs["policy/features"][0] == (990 + dim,)
        assert outputs["critic/features"][0] == (184 + dim,)


@configclass
class FrameCritic(CriticCfg):
    frame = mdp2.Observation(scalar_value, inputs={"value": mdp2.quantities.frame})


@pytest.mark.parametrize("state_only", [False, True])
def test_configured_critic_extension(state_only, tmp_path):
    cfg = ImitationG1EnvCfg(state_only_observations=state_only)
    cfg.task.observations.critic = FrameCritic()
    cfg.resolve()
    cfg.resolve()
    outputs = _compile_task(cfg.task).observation_layouts
    if state_only:
        assert all(name.startswith("state/") for name in outputs)
    else:
        assert outputs["policy/features"][0] == (1720,)
        assert outputs["critic/features"][0] == (914,)
        assert "critic/frame" in outputs
    path = tmp_path / "env.yaml"
    dump_yaml(str(path), cfg)
    assert "task: null" not in path.read_text()


def test_state_observations(bank):
    """Every named state term can be read first, with exactly the checkpoint layout."""
    env = _unbound_env(state_only=True)
    states, actions, proprio = (bank.rand(WORLDS, 10, d) for d in (71, 29, 99))
    length = torch.arange(WORLDS, device=bank.device, dtype=torch.int32)
    task = env.cfg.task.to_task_cfg()
    assert tuple(task.observations) == ("state",)
    terms = task.observations["state"].terms
    expected = {
        "root_state": states[..., :13].flatten(1),
        "joint_state": states[..., 13:].flatten(1),
        "last_action": actions.flatten(1),
        "reference_cursor": torch.stack((bank.rank, bank.frame, length), -1).float(),
        "sim_context": bank.context,
        "push_flag": zeros(bank, WORLDS, 1),
        "proprio_history": proprio.flatten(1),
    }
    assert tuple(terms) == tuple(expected)
    inputs = {
        mdp2.quantities.frame: bank.frame.float(),
        mdp2.episode_length: length,
        mdp2.commands.reference: bank.rank.float()[:, None],
        mdp2.term_state("events.reference", "context"): bank.context,
        **{
            mdp2.term_state("events.history", key): value
            for key, value in dict(
                states=states,
                actions=actions,
                proprio=proprio,
                push_flag=expected["push_flag"],
            ).items()
        },
    }
    for name in reversed(terms):
        term = terms[name]
        args = {key: inputs[value] for key, value in term.inputs.items()}
        actual = term.term.torch.compute(**args, **term.params)
        assert torch.equal(actual, expected[name])


@pytest.mark.parametrize("backend", ["torch", "warp"])
def test_critic_frame_reader_does_not_advance_the_clock(backend):
    """Use the native clock and mixed clip endings with an extra critic observation."""
    env = _unbound_env()
    env.cfg.task.observations.critic = FrameCritic()
    env.reference.start = torch.tensor([2.0, 3.0, 4.0, 5.0])
    env.reference.rank = torch.tensor([0.0, 1.0, 0.0, 1.0])
    env.reference.length = torch.tensor([6, 12])
    extended = env.cfg.task.to_task_cfg()
    assert tuple(extended.observations["critic"].terms) == ("features", "frame")
    # Isolate the real cursor readers and terminations from the solver and history writes.
    task = mdp2.TaskCfg(
        commands=extended.commands,
        events={
            "reference": mdp2.Event(
                mdp2.Term(
                    torch=lambda mask: None,
                    state=extended.events["reference"].term.state,
                )
            )
        },
        quantities={"frame": extended.quantities["frame"]},
        terminations={
            name: extended.terminations[name]
            for name in ("time_out", "reference_finished")
        },
        observations={
            group: mdp2.ObservationGroup(
                {name: extended.observations[group].terms[name]},
                concatenate=False,
            )
            for group, name in (("critic", "frame"), ("state", "reference_cursor"))
        },
    )
    schema = mdp2.SceneSchema(num_worlds=4, step_dt=CONTROL_DT, entities={})
    builder = mdp2.MDPBuilder(schema)
    builder.add_task(task)
    mdp = builder.finalize(device="cpu", backend=backend, final_observations=True)
    env.state = state = mdp.state(SimpleNamespace(schema=schema))
    env.episode_length_buf = state.episode_length.torch
    for name in ("rank", "start"):
        buf = state.arrays[mdp2.term_state("events.reference", name)].torch
        buf.copy_(getattr(env.reference, name))
        setattr(env.reference, name, buf)
    for name in ("quantities.frame", "terminations.reference_finished"):
        state.caches[name]["reference"] = env.reference
    transition = mdp.transition()
    full = ProxyArray(wp.ones(4, dtype=wp.bool, device="cpu"))
    mdp2.startup(mdp, state)

    def observe(mask, frames, steps):
        mdp2.reset(mdp, state, mask)
        for _ in range(2):
            mdp2.observe(mdp, state, transition.observations, mask)
            assert (
                transition.observations["critic/frame"].torch.reshape(-1).tolist()
                == frames
            )
            cursor = transition.observations["state/reference_cursor"].torch
            assert cursor[:, 1].tolist() == frames
            assert cursor[:, 2].tolist() == steps
            assert env.g1_cursor()[1].tolist() == frames
            assert env.episode_length_buf.tolist() == steps

    observe(full, [2, 3, 4, 5], [0, 0, 0, 0])
    mdp2.evaluate(mdp, state, transition)
    assert transition.truncated.torch.tolist() == [False, False, True, False]
    final = transition.final_observations["state/reference_cursor"].torch
    assert final[2].tolist() == [0, 5, 1]
    observe(transition.done, [3, 4, 4, 6], [1, 1, 0, 1])
    env.g1_set_cursor(
        torch.tensor([0, 1, 0, 1]),
        torch.tensor([1, 8, 2, 3]),
        torch.tensor([0, 4, 0, 0]),
    )
    assert env.g1_cursor()[1].tolist() == [1, 8, 2, 3]
    assert state.arrays[mdp2.quantities.frame].torch.tolist() == [1, 8, 2, 3]
    mdp2.evaluate(mdp, state, transition)
    assert transition.truncated.torch.tolist() == [False, True, False, False]
    assert final[1].tolist() == [1, 9, 5]
    observe(transition.done, [2, 4, 3, 4], [1, 0, 1, 1])


@pytest.mark.parametrize("backend", ["torch", "warp"])
def test_multiclip_clock_in_mdp2(backend, tmp_path):
    """The clock commands and ``frame`` quantity, built and run by MDP2 on CPU."""
    commands, quantities = clock_example.multiclip_reference_clock(lambda: [4, 6], 1)
    params = quantities["frame"].params

    def finished_torch(frame, clip_rank, clip_lengths):
        return frame.int() >= wp.to_torch(clip_lengths)[clip_rank.long()] - 1

    task = mdp2.TaskCfg(
        commands=commands,
        quantities=quantities,
        terminations={
            "finished": mdp2.Termination(
                mdp2.Term(
                    torch=finished_torch, warp=clock_example.is_reference_finished
                ),
                inputs={
                    "frame": mdp2.quantities.frame,
                    "clip_rank": mdp2.commands.clip_rank,
                },
                params=params,
                time_out=True,
            )
        },
    )
    dump_yaml(str(tmp_path / "task.yaml"), task)
    assert "- 4\n" in (tmp_path / "task.yaml").read_text()
    schema = mdp2.SceneSchema(num_worlds=4, step_dt=CONTROL_DT, entities={})
    builder = mdp2.MDPBuilder(schema)
    builder.add_task(task)
    mdp = builder.finalize(device="cpu", backend=backend)
    state = mdp.state(SimpleNamespace(schema=schema))
    transition = mdp.transition()
    mask = ProxyArray(wp.ones(4, dtype=wp.bool, device="cpu"))
    mdp2.startup(mdp, state)
    mdp2.reset(mdp, state, mask)
    frames, done = [], []
    for _ in range(4):
        mdp2.evaluate(mdp, state, transition)
        frames.append(state.arrays[mdp2.quantities.frame].torch.tolist())
        done.append(transition.truncated.torch.tolist())
    # Start 1; clips of 4 and 6 frames end at frames 3 and 5.
    assert frames == [[2, 2, 2, 2], [3, 3, 3, 3], [3, 4, 3, 4], [3, 5, 3, 5]]
    assert done == [
        [False] * 4,
        [True, False, True, False],
        [True, False, True, False],
        [True] * 4,
    ]


def test_funcs_fuse_as_mdp2_terms(bank, tmp_path):
    """``g1_action_target`` and ``g1_tracking_failed`` as MDP2 Warp hooks."""
    if bank.device != "cpu":
        pytest.skip("The binding is device independent")
    state = bank.library.ref_state(bank.rank, bank.frame).clone()
    state[1, 2] += 0.3
    target = zeros(bank, WORLDS, JOINTS)
    offset, scale = bank.context[:, 1:30].contiguous(), bank.rand(29).abs()
    fields = {
        "state": f32(state),
        "rank": bank.wrank,
        "frame": bank.wframe,
        "offset": f32(offset),
        "joint_pos_target": f32(target),
    }
    dims = {
        "state": ("state",),
        "rank": (),
        "frame": (),
        "offset": ("action",),
        "joint_pos_target": ("joints",),
    }
    sizes = {"state": 71, "action": 29, "joints": JOINTS}
    entity = mdp2.EntitySchema(
        names={k: tuple(f"{k}{i}" for i in range(n)) for k, n in sizes.items()},
        fields={
            k: mdp2.FieldSchema(d, writable=k == "joint_pos_target")
            for k, d in dims.items()
        },
    )
    schema = mdp2.SceneSchema(
        num_worlds=WORLDS, step_dt=CONTROL_DT, entities={"robot": entity}
    )
    robot = mdp2.Entity("robot")
    task = mdp2.TaskCfg(
        actions={
            "joint_pos": mdp2.Action(
                mdp2.Term(warp=g1_action_target, shape=("worlds", 29)),
                inputs={"joint_offset": robot.offset},
                params={
                    "joint_ids": clock_example.serializable(i32(bank.joint_ids)),
                    "default_q": clock_example.serializable(f32(bank.default_q)),
                    "action_scale": clock_example.serializable(f32(scale)),
                },
                outputs={"target": robot.joint_pos_target},
            )
        },
        terminations={
            "failed": mdp2.Termination(
                mdp2.Term(warp=g1_tracking_failed),
                inputs={"state": robot.state, "rank": robot.rank, "frame": robot.frame},
                params={
                    "ref_states": clock_example.serializable(bank.ref.states),
                    "clip_starts": clock_example.serializable(bank.ref.start),
                    "clip_lengths": clock_example.serializable(bank.ref.length),
                },
            )
        },
    )
    dump_yaml(str(tmp_path / "task.yaml"), task)
    builder = mdp2.MDPBuilder(schema)
    builder.add_task(task)
    mdp = builder.finalize(device="cpu", backend="warp")
    scene = SimpleNamespace(
        schema=schema, data=lambda entity, field: ProxyArray(fields[field])
    )
    runtime = mdp.state(scene)
    action = bank.rand(WORLDS, 29)
    mdp2.process_actions(mdp, runtime, ProxyArray(f32(action)))
    mdp2.apply_actions(mdp, runtime, ProxyArray(f32(action)))
    expected = zeros(bank, WORLDS, JOINTS)
    expected[:, bank.joint_ids] = bank.default_q + offset + scale * action
    close(target, expected)
    transition = mdp.transition()
    mdp2.evaluate(mdp, runtime, transition)
    assert torch.equal(
        transition.terminated.torch,
        bank.mdp.termination(state, bank.rank, bank.frame, hard=True),
    )


def test_independent_reward_and_limit_recipes():
    baseline = _unbound_env()
    variant = _unbound_env()
    variant.cfg.task.rewards.action_rate.weight *= 0.5
    variant.cfg.task.terminations.tracking_failed = None
    for env in (baseline, variant):
        env.cfg.resolve()
    original = baseline.cfg.task.to_task_cfg()
    modified = variant.cfg.task.to_task_cfg()
    assert original.rewards["action_rate"].weight == -0.1
    assert modified.rewards["action_rate"].weight == -0.05
    assert baseline.cfg.task.rewards.action_rate.weight == -0.1
    assert variant.cfg.task.rewards.action_rate.weight == -0.05
    assert "tracking_failed" in original.terminations
    assert {k for k, v in modified.terminations.items() if v is not None} == {
        "reference_finished",
        "time_out",
    }
    assert all(
        term.time_out for term in modified.terminations.values() if term is not None
    )
    _compile_task(modified)


def test_replacing_sampler_changes_only_reset_worlds(bank):
    from imitationlab.envs.isaaclab.motion.adaptive import AdaptiveResetSampler

    class SecondClip(AdaptiveResetSampler):
        def sample_masked(self, u_bin, u_frame, gate):
            ranks = torch.ones_like(u_bin, dtype=torch.long)
            starts = ranks * 3
            return ranks, starts, self.bin_ids(ranks, starts)

    cfg = ImitationG1EnvCfg(sampler=SecondClip)
    cfg.resolve()
    loaded = SimpleNamespace(library=bank.library, motion_names=("a", "b", "c"))
    ref = G1Reference(
        loaded,
        cfg,
        WORLDS,
        bank.device,
        seed=SEED,
    )
    sampler = ref.make_sampler(cfg)
    mask = torch.arange(WORLDS, device=bank.device) % 2 == 0
    rank, start = zeros(bank, WORLDS), zeros(bank, WORLDS)
    cfg.task.events.reference.term.torch.compute(
        mask=mask,
        cache={"reference": ref, "sampler": sampler},
        terminated=torch.zeros_like(mask),
        rank=rank,
        start=start,
        context=bank.context,
        randomize_context=False,
    )
    assert torch.equal(rank, mask.float())
    assert torch.equal(start, mask.float() * 3)


def test_probe_respects_selected_terminations(bank):
    env = _unbound_env()
    env.cfg.task.terminations.tracking_failed = None
    env.reference.rank = bank.rank.float()
    env.reference.start = bank.frame.float()
    env.reference.length = bank.library.length.long()
    length = torch.zeros_like(bank.frame)
    env.episode_length_buf = length
    env.state = SimpleNamespace(
        arrays={mdp2.quantities.frame: SimpleNamespace(torch=bank.frame.float())},
        arguments={
            "terminations.time_out": dict(length=length, limit=5, enabled=True),
            "terminations.reference_finished": dict(
                frame=bank.frame,
                reference=env.reference.rank[:, None],
                enabled=True,
                cache={"reference": env.reference},
            ),
        },
    )
    env.g1_state = lambda: bank.state
    terminated, truncated = env.g1_evaluate_terminations()
    assert not terminated.any()
    assert torch.equal(truncated, bank.frame == env.reference.length[bank.rank] - 1)
    env.cfg.task.terminations.reference_finished = None
    assert not env.g1_evaluate_terminations()[1].any()
    assert not length.any()


def test_native_history_update(bank):
    env = _unbound_env()
    calibration = {
        "default_q": f32(bank.default_q),
        "noise_width": f32(bank.mdp.noise_width),
    }
    env.reference.rank = bank.rank.float()
    env.reference.table = bank.ref
    env.g1_context = bank.context
    env.reference.seed = SEED
    env.cfg.observation_noise = False
    env.history = SimpleNamespace(
        states=zeros(bank, WORLDS, 10, 71),
        actions=zeros(bank, WORLDS, 10, 29),
        proprio=zeros(bank, WORLDS, 10, 99),
        action=zeros(bank, WORLDS, 29),
        noise_counter=zeros(bank, WORLDS, dtype=torch.int32),
    )
    env.history.action.fill_(0.5)
    env.history.actions[:, -1].fill_(1)
    event = env.cfg.task.events.history
    event.term.torch.update(
        live=bank.state,
        frame=bank.frame.float(),
        rank=env.reference.rank,
        action=env.history.action,
        states=env.history.states,
        actions=env.history.actions,
        proprio=env.history.proprio,
        context=env.g1_context,
        observation_noise=False,
        cache=dict(
            reference=env.reference,
            calibration=calibration,
            noise_counter=env.history.noise_counter,
        ),
    )
    assert (env.history.noise_counter == 1).all()
    assert (env.history.actions[:, -2] == 1).all()
    assert torch.equal(env.history.actions[:, -1], env.history.action)
    assert torch.equal(env.history.states[:, -1], bank.state)
    close(
        env.history.proprio[:, -1],
        bank.mdp.proprio(
            bank.state, env.history.action, bank.context, bank.rank, bank.frame
        ),
    )


def test_inherited_g1_term_groups():
    from imitationlab.envs.isaaclab.tasks.locomotion.config.g1.agents.mbrl_cfg import (
        G1MBRLConfig,
    )
    from isaaclab.utils import configclass
    from imitationlab.envs.isaaclab.tasks.locomotion.task import (
        EventsCfg,
        QuantitiesCfg,
    )
    from imitationlab.envs.isaaclab.tasks.locomotion.motion_tracking_env_cfg import (
        G1TrackingRewards,
    )

    @configclass
    class Measurements(QuantitiesCfg):
        cursor = mdp2.Quantity(scalar_value, inputs={"value": mdp2.quantities.frame})

    @configclass
    class Resets(EventsCfg):
        extra = mdp2.Event(mdp2.Term(torch=lambda mask: None))

    @configclass
    class Scores(G1TrackingRewards):
        body_pos: mdp2.Reward | None = None
        root_ori: mdp2.Reward | None = mdp2.Reward(
            scalar_value, inputs={"value": mdp2.quantities.cursor}, weight=0.75
        )
        bonus = mdp2.Reward(scalar_value, inputs={"value": mdp2.quantities.frame})

    @configclass
    class Variant(G1TaskCfg):
        quantities: Measurements = Measurements()
        events: Resets = Resets()
        rewards: Scores = Scores()

    env = _unbound_env()
    original = env.cfg
    env.cfg = ImitationG1EnvCfg(task=Variant())
    env.cfg.task.rewards.action_rate.weight = -0.05
    task = env.cfg.task.to_task_cfg()
    assert {k for k, v in task.rewards.items() if v is not None} == (
        REWARD_WEIGHTS.keys() - {"body_pos"}
    ) | {"bonus"}
    assert set(task.events) == {"reference", "history", "extra"}
    assert task.rewards["root_ori"].weight == 0.75
    assert env.cfg.task.rewards.weights()["root_ori"] == 0
    assert env.cfg.task.rewards.weights()["body_pos"] == 0
    assert env.cfg.task.rewards.weights()["action_rate"] == -0.05
    assert original.task.rewards.weights() == REWARD_WEIGHTS
    assert original.task.rewards.stds() == REWARD_STDS
    assert Variant().rewards.action_rate.weight == -0.1
    with pytest.raises(ValueError, match="root_ori.*bonus"):
        G1MBRLConfig().bind_env_config(env.cfg)
    _compile_task(task)


@pytest.mark.parametrize("backend", ["torch", "warp"])
@pytest.mark.parametrize(
    ("bin_exit", "custom_failure"), [(False, False), (True, False), (True, True)]
)
def test_bound_g1_reset_and_final_observations(
    bank, backend, monkeypatch, bin_exit, custom_failure
):
    """Exercise every live term on native CPU scene buffers, with one clip ending."""
    if bank.device != "cpu":
        pytest.skip("CPU scene")
    from dataclasses import replace
    from imitationlab.envs.isaaclab.tasks.locomotion import interface
    from imitationlab.envs.isaaclab.tasks.locomotion.mdp.events import record_transition

    n = 4
    cfg = ImitationG1EnvCfg(
        pinned_reset=not bin_exit,
        pinned_ranks=[0, 1, 2, 1],
        pinned_start_frame=13,
        reset_fail_share=0.15 if bin_exit else 0.0,
        reset_fail_at_bin_exit=bin_exit,
        reset_noise=False,
        randomize_context=False,
    )
    if custom_failure:
        # A replacement under the same name would leave the live risk unwritten.
        cfg.task.terminations.tracking_failed.term = mdp2.Term(
            torch=lambda live, reference, frame, cache, enabled: (frame > 20) & enabled
        )
    cfg.resolve()
    # The only simulator-specific setup is the model friction and COM write.
    event = cfg.task.events.reference
    event.term = replace(
        event.term, init=lambda ctx, **kw: ctx.state["context"][:, 0].fill_(1)
    )
    mdp = _compile_task(cfg.task, backend)

    def array(*shape, dtype=wp.float32):
        return ProxyArray(wp.zeros(shape, dtype=dtype, device="cpu"))

    fields = {
        "root_link_pose_w": array(n, dtype=wp.transformf),
        "root_com_vel_w": array(n, dtype=wp.spatial_vectorf),
        "body_link_pose_w": array(n, 14, dtype=wp.transformf),
        "body_com_vel_w": array(n, 14, dtype=wp.spatial_vectorf),
        "env_origins": array(n, dtype=wp.vec3),
        **{key: array(n, 29) for key in ("joint_pos", "joint_vel", "joint_pos_target")},
    }
    fields["body_link_pose_w"].torch[..., 6] = 1
    limits = torch.stack((-torch.ones(29) * 4, torch.ones(29) * 4), -1)
    robot = SimpleNamespace(
        find_joints=lambda *a, **kw: (list(range(29)), None),
        find_bodies=lambda *a, **kw: (list(range(14)), None),
        data=SimpleNamespace(
            default_joint_pos=array(n, 29),
            body_com_pos_b=array(n, 14, dtype=wp.vec3),
            joint_pos_limits=SimpleNamespace(torch=limits[None]),
        ),
    )
    scene = SimpleNamespace(
        schema=mdp.schema,
        data=lambda entity, key: fields[key],
        entity=lambda name: robot,
    )
    state = mdp.state(scene)
    mdp2.startup(mdp, state)
    monkeypatch.setattr(
        interface,
        "load_bank",
        lambda *a: SimpleNamespace(library=bank.library, motion_names=("a", "b", "c")),
    )
    transition = mdp.transition()
    env = SimpleNamespace(
        cfg=cfg,
        scene={"robot": robot},
        num_envs=n,
        device="cpu",
        step_dt=CONTROL_DT,
        _seed=SEED,
        state=state,
        transition=transition,
        _reward_names=list(REWARD_WEIGHTS),
        episode_length_buf=state.episode_length.torch,
    )
    g1 = env.imitation_interface = cfg.bind(env)
    if bin_exit:
        g1.reference.explicit = (torch.tensor(cfg.pinned_ranks), torch.full((n,), 13))
    mask = ProxyArray(wp.ones(n, dtype=wp.bool, device="cpu"))
    mdp2.reset(mdp, state, mask)
    mdp2.observe(mdp, state, transition.observations, mask)
    anchor = state.arrays[mdp2.commands.reference].torch
    assert anchor.tolist() == [[0, 13], [1, 13], [2, 13], [1, 13]]
    close(g1.g1_state(), g1.history.states[:, -1])

    def check_history(obs, rows):
        expected = {
            "root_state": g1.history.states[..., :13],
            "joint_state": g1.history.states[..., 13:],
            "last_action": g1.history.actions,
            "proprio_history": g1.history.proprio,
        }
        for name, value in expected.items():
            assert torch.equal(obs[f"state/{name}"].torch[rows], value.flatten(1)[rows])

    check_history(transition.observations, slice(None))
    action = ProxyArray(f32(bank.rand(n, 29)))
    mdp2.process_actions(mdp, state, action)
    mdp2.apply_actions(mdp, state, action)
    close(fields["joint_pos_target"].torch, g1.g1_action_target(action.torch))
    if bin_exit:
        # A near failure on the exact step the first reference ends.
        fields["root_link_pose_w"].torch[0, 2] = bank.library.states[14, 2] + 0.1875
    mdp2.evaluate(mdp, state, transition)
    if bin_exit and not custom_failure:
        assert g1.tracking_risk[0] == pytest.approx(0.75)
        assert torch.equal(g1.tracking_risk > 1, transition.terminated.torch)
        monkeypatch.setattr(g1.g1_task, "termination_risk", None)
    else:
        assert g1.tracking_risk is None
    record_transition(env)
    assert transition.done.torch.tolist() == [True, False, False, False]
    close(g1.g1_reset_sampler.ep_ret, transition.rewards.torch)
    assert transition.final_observations["state/reference_cursor"].torch[
        0
    ].tolist() == [0, 14, 1]
    close(
        transition.final_observations["policy/features"].torch[0, :990],
        g1.history.proprio[0].flatten(),
    )
    check_history(transition.final_observations, transition.done.torch.bool())
    before = g1.history.proprio.clone()
    mdp2.reset(mdp, state, transition.done)
    if bin_exit:
        sampler = g1.g1_reset_sampler
        assert sampler.boundary_counts.tolist() == [4, 1, 0, 1, 1, 0, 0]
        close(sampler.bin_fail, torch.tensor([0.125, 0.0, 0.0]))
    mdp2.observe(mdp, state, transition.observations, transition.done)
    check_history(transition.observations, slice(None))
    assert g1.reference.reset_counter.tolist() == [2, 1, 1, 1]
    assert g1.history.noise_counter.tolist() == [1, 1, 1, 1]
    assert g1.g1_cursor()[1].tolist() == [13, 14, 14, 14]
    close(g1.history.proprio[1:], before[1:])
    close(
        transition.observations["policy/features"].torch[:, :990],
        g1.history.proprio.flatten(1),
    )
    close(
        transition.observations["state/proprio_history"].torch,
        g1.history.proprio.flatten(1),
    )
