"""Parity of the Warp G1 terms with ``G1MDP`` and ``G1ReferenceLibrary``."""

# ruff: noqa: E402  (imports follow the optional-dependency skips)

from types import SimpleNamespace

import pytest
import torch

mdp2 = pytest.importorskip("isaaclab_experimental.mdp2")
wp = pytest.importorskip("warp")

from isaaclab.utils.io import dump_yaml
from isaaclab.utils.warp import ProxyArray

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
from imitationlab.envs.isaaclab.tasks.mdp2 import common
from imitationlab.envs.isaaclab.tasks.mdp2.g1 import warp_terms as wt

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
        ref=wt.make_reference(library),
        chain=wt.make_chain(library.kin, library.body_names, device),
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
        wt.g1_action_target_kernel, WORLDS, bank.device,
        f32(action), i32(bank.joint_ids), f32(bank.default_q), f32(offset), f32(scale), f32(target),
    )  # fmt: skip
    before[:, bank.joint_ids] = bank.default_q + offset + scale * action
    close(target, before)


def test_live_state(bank):
    s = bank.state
    pose = torch.cat((s[:, :3] + bank.origins, xyzw(s[:, 3:7])), -1)
    q, qd = bank.rand(WORLDS, JOINTS), bank.rand(WORLDS, JOINTS)
    com_b = bank.rand(WORLDS, 2, 3) * 0.1
    omega = s[:, 10:13]
    lever = (quat_wxyz_to_matrix(s[:, 3:7]) @ com_b[:, 0, :, None])[..., 0]
    com_vel = torch.cat((s[:, 7:10] + torch.linalg.cross(omega, lever), omega), -1)
    lin, ang = zeros(bank, WORLDS, 3), zeros(bank, WORLDS, 3)
    launch(
        wt.g1_root_link_velocity_kernel, WORLDS, bank.device,
        typed(pose, wp.transformf), typed(com_vel, wp.spatial_vectorf), typed(com_b, wp.vec3),
        typed(lin, wp.vec3), typed(ang, wp.vec3),
    )  # fmt: skip
    close(lin, s[:, 7:10])
    out = zeros(bank, WORLDS, 71)
    launch(
        wt.g1_extract_live_state_kernel, WORLDS, bank.device,
        typed(pose, wp.transformf), typed(lin, wp.vec3), typed(ang, wp.vec3), f32(q), f32(qd),
        typed(bank.origins, wp.vec3), i32(bank.joint_ids), f32(out),
    )  # fmt: skip
    expected = s.clone()
    expected[:, 13:42] = q[:, bank.joint_ids]
    expected[:, 42:] = qd[:, bank.joint_ids]
    close(out, expected)


@pytest.mark.parametrize("noisy", [False, True])
def test_proprio_and_rings(bank, noisy):
    action = bank.rand(WORLDS, 29)
    rings = [bank.rand(WORLDS, 10, d) for d in (71, 29, 99)]
    old = [r.clone() for r in rings]
    counter = torch.arange(WORLDS, device=bank.device)

    def run(buffers, count):
        launch(
            wt.g1_proprio_and_shift_rings_kernel, WORLDS, bank.device,
            f32(bank.state), f32(action), f32(bank.context), bank.wrank, bank.wframe, bank.ref,
            f32(bank.default_q), f32(bank.mdp.noise_width), noisy, wp.uint64(SEED), i32(count),
            *(f32(b) for b in buffers),
        )  # fmt: skip

    run(rings, counter)
    expected = bank.mdp.proprio(bank.state, action, bank.context, bank.rank, bank.frame)
    if noisy:
        u = counter_rng.uniform(
            SEED, wt.STREAM_STEP_PROPRIO,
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
def test_masked_reset(bank, noisy):
    n, device = WORLDS, bank.device
    mask = torch.tensor([1, 0, 1, 1, 0, 1, 1, 0, 1], device=device).bool()
    hard = joint_limits(device) * 0.3  # tight enough that the clamp acts
    com_b = bank.rand(n, 2, 3) * 0.1
    counter = torch.arange(n, device=device).int()
    start_counter = counter.clone()
    context = bank.context.clone()
    pose, com_vel = bank.rand(n, 7), bank.rand(n, 6)
    q, qd, target = (bank.rand(n, JOINTS) for _ in range(3))
    states, actions, proprio = (bank.rand(n, 10, d) for d in (71, 29, 99))
    previous = bank.rand(n, 29)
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
        previous,
    )
    before = [b.clone() for b in buffers]
    launch(
        wt.g1_masked_reset_kernel, n, device,
        typed(mask, wp.bool), bank.wrank, bank.wframe, bank.ref,
        f32(bank.default_q), f32(bank.mdp.noise_width), f32(hard[:, 0]), f32(hard[:, 1]),
        i32(bank.joint_ids), typed(bank.origins, wp.vec3), typed(com_b, wp.vec3),
        noisy, noisy, noisy, wp.uint64(SEED), wp.from_torch(counter, dtype=wp.int32),
        f32(context), typed(pose, wp.transformf), typed(com_vel, wp.spatial_vectorf),
        f32(q), f32(qd), f32(target), f32(states), f32(actions), f32(proprio), f32(previous),
    )  # fmt: skip
    for new, old in zip(buffers, before):
        assert torch.equal(new[~mask], old[~mask])
    assert torch.equal(counter, start_counter + mask.int())

    env = torch.arange(n, device=device)

    def uniform(stream, width):
        return counter_rng.uniform(SEED, stream, env, start_counter, width=width)

    state = bank.library.ref_state(bank.rank, bank.frame).clone()
    expected_context = bank.context.clone()
    if noisy:

        def symmetric(stream, name):
            width = state.new_tensor(RESET_NOISE_WIDTHS[name])
            return (2 * uniform(stream, 3) - 1) * width

        state[:, :3] += symmetric(wt.STREAM_POSITION, "position")
        rotvec = symmetric(wt.STREAM_ROTATION, "rotation")
        state[:, 3:7] = quat_mul(quat_exp(rotvec), state[:, 3:7])
        state[:, 7:10] += symmetric(wt.STREAM_LINEAR_VELOCITY, "linear_velocity")
        state[:, 10:13] += symmetric(wt.STREAM_ANGULAR_VELOCITY, "angular_velocity")
        state[:, 13:42] += -0.1 + 0.2 * uniform(wt.STREAM_JOINT, 29)
        expected_context[:, 1:30] = -0.01 + 0.02 * uniform(wt.STREAM_OFFSET, 29)
    state[:, 13:42] = state[:, 13:42].clamp(hard[:, 0], hard[:, 1])
    proprio_row = bank.mdp.proprio(
        state, zeros(bank, n, 29), expected_context, bank.rank, bank.frame
    )
    if noisy:
        u = uniform(wt.STREAM_RESET_PROPRIO, 99)
        proprio_row = proprio_row + (2 * u - 1) * bank.mdp.noise_width

    m = mask
    close(context[m], expected_context[m])
    close(states[m], state[:, None].expand(-1, 10, -1)[m])
    close(proprio[m], proprio_row[:, None].expand(-1, 10, -1)[m])
    assert not actions[m].any() and not previous[m].any()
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
        wt.g1_body_link_velocity_kernel, (WORLDS, BODIES), bank.device,
        typed(pose, wp.transformf), typed(torch.cat((com, ang), -1), wp.spatial_vectorf),
        typed(com_b, wp.vec3), typed(out_lin, wp.vec3), typed(out_ang, wp.vec3),
    )  # fmt: skip
    close(out_lin, lin)
    close(out_ang, ang)


@pytest.mark.parametrize(("scale", "heading_velocity"), [(1.0, False), (1.7, True)])
def test_reward_and_metrics(bank, scale, heading_velocity):
    mdp = G1MDP(
        bank.library,
        bank.default_q,
        reward_kernel_scale=scale,
        reward_heading_velocity=heading_velocity,
    )
    pose, lin, ang, body = live_bodies(bank)
    action, previous = bank.rand(WORLDS, 29), bank.rand(WORLDS, 29)
    old_previous = previous.clone()
    parts, reward = zeros(bank, WORLDS, 8), zeros(bank, WORLDS)
    metrics = zeros(bank, WORLDS, 4)
    launch(
        wt.g1_reward_and_metrics_kernel, WORLDS, bank.device,
        f32(bank.state), f32(action), bank.wrank, bank.wframe, bank.ref,
        typed(pose, wp.transformf), typed(lin, wp.vec3), typed(ang, wp.vec3),
        typed(bank.origins, wp.vec3), i32(bank.body_ids), f32(mdp.soft_lo), f32(mdp.soft_hi),
        scale, heading_velocity, f32(previous), f32(parts), f32(reward), f32(metrics),
    )  # fmt: skip
    total, expected = mdp.reward(
        bank.state, action, old_previous, bank.rank, bank.frame, body_state=body
    )
    assert tuple(expected) == wt.REWARD_NAMES
    for i, name in enumerate(wt.REWARD_NAMES):
        close(parts[:, i], expected[name])
    close(reward, total / CONTROL_DT)
    assert torch.equal(previous, action)

    ref = bank.library.gather(bank.rank, bank.frame)
    local, global_ = mpjpe_local_global(
        body[0], bank.state[:, :3], ref.body_pos, ref.root_pos
    )
    close(metrics[:, 0], local * 1000, 1e-3)  # millimetres
    close(metrics[:, 1], global_ * 1000, 1e-3)
    close(metrics[:, 2], (ref.root_pos - bank.state[:, :3]).norm(dim=-1))
    rotation = quat_wxyz_to_matrix(bank.state[:, 3:7])
    close(metrics[:, 3], rotation_error_sq(ref.root_rot, rotation).sqrt())


def test_termination_and_finished(bank):
    state = bank.library.ref_state(bank.rank, bank.frame).clone()
    state[1, 2] += 0.3
    state[2, 2] += 0.2
    state[4, 3:7] = quat_mul(quat_exp(state.new_tensor([2.5, 0.0, 0.0])), state[4, 3:7])
    failed = zeros(bank, WORLDS, dtype=torch.bool)
    launch(
        wt.g1_tracking_failed_kernel, WORLDS, bank.device,
        f32(state), bank.wrank, bank.wframe, bank.ref.states, bank.ref.start, bank.ref.length,
        typed(failed, wp.bool),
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
        out[w] = common.is_reference_finished(w, frame, rank, lengths)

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
    launch(wt.g1_critic_features_kernel, WORLDS, bank.device, *common_args, f32(out))
    close(out, features)
    goals = zeros(bank, WORLDS, 730)
    launch(
        wt.g1_goal_kernel,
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
        wt.g1_critic_explicit_kernel,
        (WORLDS, 10),
        bank.device,
        *common_args,
        f32(critic),
    )
    close(critic, torch.cat((features, goal), -1))

    proprio = bank.rand(WORLDS, 10, 99)
    policy = zeros(bank, WORLDS, 1720)
    launch(
        wt.g1_policy_explicit_kernel, (WORLDS, 10), bank.device,
        f32(proprio), bank.wrank, bank.wframe, bank.ref, f32(policy),
    )  # fmt: skip
    close(policy, torch.cat((proprio.flatten(1), goal), -1))

    command = bank.rand(WORLDS, 16)
    latent = zeros(bank, WORLDS, 1006)
    launch(
        wt.g1_policy_latent_kernel,
        (WORLDS, 1006),
        bank.device,
        f32(proprio),
        f32(command),
        f32(latent),
    )
    assert torch.equal(latent, torch.cat((proprio.flatten(1), command), -1))
    latent_critic = zeros(bank, WORLDS, 200)
    launch(
        wt.g1_critic_latent_kernel,
        WORLDS,
        bank.device,
        *common_args,
        f32(command),
        f32(latent_critic),
    )
    close(latent_critic, torch.cat((features, command), -1))


def test_state_observations(bank):
    states, actions, proprio = (bank.rand(WORLDS, 10, d) for d in (71, 29, 99))
    length = torch.arange(WORLDS, device=bank.device)
    widths = (130, 580, 290, 3, 33, 1, 990)
    out = [bank.rand(WORLDS, width) for width in widths]
    launch(
        wt.g1_state_obs_kernel, (WORLDS, 10), bank.device,
        f32(states), f32(actions), f32(proprio), bank.wrank, bank.wframe, i32(length),
        f32(bank.context), *(f32(o) for o in out),
    )  # fmt: skip
    expected = (
        states[..., :13].flatten(1),
        states[..., 13:].flatten(1),
        actions.flatten(1),
        torch.stack((bank.rank, bank.frame, length), -1).float(),
        bank.context,
        zeros(bank, WORLDS, 1),
        proprio.flatten(1),
    )
    for actual, value in zip(out, expected):
        assert torch.equal(actual, value)


@pytest.mark.parametrize("backend", ["torch", "warp"])
def test_multiclip_clock_in_mdp2(backend, tmp_path):
    """The clock commands and ``frame`` quantity, built and run by MDP2 on CPU."""
    commands, quantities = common.multiclip_reference_clock(lambda: [4, 6], 1)
    params = quantities["frame"].params

    def finished_torch(frame, clip_rank, clip_lengths):
        return frame.int() >= wp.to_torch(clip_lengths)[clip_rank.long()] - 1

    task = mdp2.TaskCfg(
        commands=commands,
        quantities=quantities,
        terminations={
            "finished": mdp2.Termination(
                mdp2.Term(torch=finished_torch, warp=common.is_reference_finished),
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
                mdp2.Term(warp=wt.g1_action_target, shape=("worlds", 29)),
                inputs={"joint_offset": robot.offset},
                params={
                    "joint_ids": common.serializable(i32(bank.joint_ids)),
                    "default_q": common.serializable(f32(bank.default_q)),
                    "action_scale": common.serializable(f32(scale)),
                },
                outputs={"target": robot.joint_pos_target},
            )
        },
        terminations={
            "failed": mdp2.Termination(
                mdp2.Term(warp=wt.g1_tracking_failed),
                inputs={"state": robot.state, "rank": robot.rank, "frame": robot.frame},
                params={
                    "ref_states": common.serializable(bank.ref.states),
                    "clip_starts": common.serializable(bank.ref.start),
                    "clip_lengths": common.serializable(bank.ref.length),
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
