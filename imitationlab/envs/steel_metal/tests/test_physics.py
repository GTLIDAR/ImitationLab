"""Real G1 state and actuation checks on the local Apple GPU."""

import os
import pytest
import torch

from imitationlab.envs.isaaclab.task_model.g1_kinematics import (
    G1Kinematics,
    G1_TRACKED_BODY_NAMES,
    quat_wxyz_to_matrix,
)
from imitationlab.envs.isaaclab.task_model.quat import quat_exp
from imitationlab.envs.steel_metal.physics import SteelG1Physics


requires_steel = pytest.mark.skipif(
    not os.getenv("STEEL_METAL_LIB") or not torch.backends.mps.is_available(),
    reason="requires local SteelC and Metal",
)


@requires_steel
def test_named_poses_velocity_roundtrip_and_isolated_reset():
    torch.manual_seed(42)
    physics = SteelG1Physics(4, "cpu")
    try:
        initial = physics.state()
        reset = initial.clone()
        reset[:, 2] = 1.5
        reset[:, 3:7] = quat_exp(torch.randn(4, 3) * 0.4)
        reset[:, 7:13] = torch.randn(4, 6)
        reset[:, 13:42] = physics.default_q + torch.randn(4, 29) * 0.1
        reset[:, 42:] = torch.randn(4, 29)
        physics.reset(torch.arange(4), reset)
        torch.testing.assert_close(physics.state(), reset, atol=1e-6, rtol=1e-6)
        fk = G1Kinematics()
        predicted = fk(
            reset[:, :3],
            quat_wxyz_to_matrix(reset[:, 3:7]),
            reset[:, 13:42],
            G1_TRACKED_BODY_NAMES,
        )[0]
        torch.testing.assert_close(
            physics.body_positions(), predicted, atol=2e-5, rtol=1e-5
        )
        action = torch.ones(4, 29) * 0.1
        physics.step(action, 0)
        observed = physics.state()
        assert torch.isfinite(observed).all() and not torch.equal(observed, reset)
        targets = torch.tensor(
            physics.sim.target_pos.numpy()[:, physics.d_index].copy()
        )
        torch.testing.assert_close(
            targets, physics.default_q + action * physics.action_scale
        )
        ids = torch.tensor([0, 2])
        physics.reset(ids, reset[ids])
        torch.testing.assert_close(physics.state()[[1, 3]], observed[[1, 3]])
    finally:
        physics.close()


@requires_steel
def test_shared_buffers_match_host_copies_and_keep_earlier_reads():
    physics = SteelG1Physics(4, "mps")
    try:
        action = torch.full((4, 29), 0.1, device="mps")
        physics.step(action, 0)
        state, bodies = physics.state(), physics.body_positions()
        physics._shared = False
        host_state, host_bodies = physics.state(), physics.body_positions()
        physics._shared = True
        torch.testing.assert_close(state, host_state, atol=0, rtol=0)
        torch.testing.assert_close(bodies, host_bodies, atol=0, rtol=0)
        targets = torch.tensor(
            physics.sim.target_pos.numpy()[:, physics.d_index].copy()
        )
        torch.testing.assert_close(
            targets, (physics.default_q + action * physics.action_scale).cpu()
        )
        # A read queued before the next step or reset keeps the earlier values.
        earlier = physics.state()
        physics.step(action, 0)
        physics.reset(torch.tensor([1], device="mps"), host_state[[1]])
        torch.testing.assert_close(earlier, host_state, atol=0, rtol=0)
        torch.testing.assert_close(physics.state()[1], host_state[1], atol=1e-6, rtol=0)
    finally:
        physics.close()


@requires_steel
def test_a_step_in_two_halves_matches_one_call_with_other_work_between():
    whole, halves = SteelG1Physics(4, "mps"), SteelG1Physics(4, "mps")
    try:
        action = torch.linspace(-0.3, 0.3, 4 * 29, device="mps").reshape(4, 29)
        x = torch.eye(64, device="mps") * 0.5
        for _ in range(5):
            whole.step(action, 0)
            halves.begin_step(action, 0)
            x = x @ x + x  # a learner's work while the solver steps
            halves.finish_step()
            torch.testing.assert_close(halves.state(), whole.state(), atol=0, rtol=0)
        assert torch.isfinite(x).all()
    finally:
        whole.close()
        halves.close()


def test_collision_meshes_and_capsule_extents():
    from xml.etree import ElementTree

    from imitationlab.envs.isaaclab.task_model.g1_kinematics import G1_URDF_PATH
    from imitationlab.envs.steel_metal.physics import _prepare_colliders

    tree = ElementTree.parse(G1_URDF_PATH.with_suffix(".xml"))
    cylinders = tree.findall('.//geom[@type="cylinder"]')
    original = [dict(geom.attrib) for geom in cylinders]
    urdf = ElementTree.parse(G1_URDF_PATH)
    source_dims = [
        (float(c.get("radius")), float(c.get("length")))
        for c in urdf.findall(".//collision/geometry/cylinder")
    ]
    _prepare_colliders(tree)
    assert len(cylinders) == len(source_dims) == 4
    for geom, old, dims in zip(cylinders, original, source_dims, strict=True):
        assert geom.attrib == {**old, "type": "capsule", "friction": "1.0"}
        radius, half_length = map(float, geom.get("size").split())
        assert (radius, 2 * half_length) == dims
        assert 2 * (half_length + radius) == pytest.approx(dims[1] + 2 * dims[0])
    meshes = tree.findall('.//geom[@type="mesh"]')
    assert all(g.get("contype") != "0" or g.get("conaffinity") != "0" for g in meshes)
    assert {m.get("name") for m in tree.findall("asset/mesh")} == {
        g.get("mesh") for g in meshes
    }
    assert len(tree.findall('.//geom[@mesh="logo_link"]')) == 1


@requires_steel
def test_gpu_indexed_reset_preserves_time_and_other_worlds():
    physics = SteelG1Physics(4, "mps")
    try:
        ids = torch.arange(4, device="mps")
        initial = physics.state()
        physics.begin_step(torch.zeros(4, 29, device="mps"), 0)
        with pytest.raises(RuntimeError, match="in flight"):
            physics.begin_step(torch.zeros(4, 29, device="mps"), 0)
        physics.reset(ids, initial)  # drains the step; indexed reset keeps the clock
        time = physics.sim.time
        assert time > 0
        torch.testing.assert_close(physics.state(), initial)
        some = ids[[3, 1]]
        changed = initial[some].clone()
        changed[:, 0] += torch.tensor([0.1, 0.2], device="mps")
        physics.reset(some, changed)
        physics.reset(ids[:0], initial[:0])
        expected = initial.clone()
        expected[some] = changed
        torch.testing.assert_close(physics.state(), expected)
        assert physics.sim.time == time
        with pytest.raises(RuntimeError, match="No Steel step"):
            physics.finish_step()
        physics.begin_step(torch.zeros(4, 29, device="mps"), 0)
    finally:
        physics.close()


@requires_steel
def test_isolated_overflow_and_randomized_context(monkeypatch):
    import steel_metal as sm
    from imitationlab.envs.isaaclab.task_model.g1_math import (
        G1ReferenceLibrary,
        joint_limits,
    )
    from imitationlab.envs.steel_metal.g1 import SteelG1Env

    native_sim = sm.Sim
    material = {}

    def create(model, worlds, **kw):
        material["links"] = torch.from_numpy(kw["world_parameters"].link_friction)
        kw["max_contact_pairs_per_world"] = 8
        return native_sim(model, worlds, **kw)

    set_material = native_sim.update_shape_material

    def configure(sim, link, slot, *, friction):
        assert (link, slot) == (-1, 0)
        material["ground"] = friction
        return set_material(sim, link, slot, friction=friction)

    monkeypatch.setattr(native_sim, "update_shape_material", configure)
    monkeypatch.setattr(sm, "Sim", create)
    rows = torch.zeros(30, 36)
    rows[:, 2:4] = torch.tensor([2.0, 1])
    rows[:, 7:] = joint_limits("cpu")[:, 1]
    env = SteelG1Env(
        G1ReferenceLibrary.from_qpos(rows, [30]),
        3,
        training=True,
        randomize_context=True,
    )
    try:
        env.reset(ranks=torch.zeros(3, dtype=torch.long))
        mu = env.context[:, 0].clone()
        assert ((mu >= 0.3) & (mu <= 1.2)).all()
        torch.testing.assert_close(
            (material["links"] + material["ground"]) / 2,
            mu[:, None].expand_as(material["links"]),
        )
        assert material["ground"] == 0.6 and not env.context[:, 30:].any()
        offsets = env.context[:, 1:30].clone()
        assert offsets.abs().max() <= 0.01
        lo, hi = joint_limits("cpu").T
        bound = (lo + hi) / 2 + 0.45 * (hi - lo)
        assert (env.states[:, -1, 13:42] <= bound + 1e-6).all()
        # Submerge just world 0. Its floor contacts exceed the reduced pair budget.
        state = torch.zeros(3, 71)
        state[:, 2:4] = torch.tensor([2.0, 1])
        state[:, 13:42] = env.physics.default_q
        state[0, 2] = -0.5
        env.physics.reset(env.ids, state)
        obs, rew, term, trunc, extras = env.step(torch.zeros(3, 29))
        assert term.tolist() == [True, False, False] and not trunc.any()
        final = extras["final_obs"]
        assert final["_env_ids"].tolist() == [0] and final["valid"].tolist() == [False]
        assert rew[0] == 0 and torch.isfinite(rew).all()
        for group in (obs, final["obs"]):
            assert all(torch.isfinite(v).all() for v in group["state"].values())
        torch.testing.assert_close(env.context[:, 0], mu)
        assert not torch.equal(env.context[0, 1:30], offsets[0])
        torch.testing.assert_close(env.context[1:, 1:30], offsets[1:])
        assert not env.physics.sim.failed.any()
    finally:
        env.close()


@requires_steel
def test_nonfinite_step_rows_are_safe_in_final_observations(monkeypatch):
    from imitationlab.envs.isaaclab.task_model.g1_math import G1ReferenceLibrary
    from imitationlab.envs.steel_metal.g1 import SteelG1Env

    rows = torch.zeros(20, 36)
    rows[:, 2:4] = torch.tensor([2.0, 1.0])
    env = SteelG1Env(G1ReferenceLibrary.from_qpos(rows, [20]), 4, training=True)
    try:
        env.reset(ranks=torch.zeros(4, dtype=torch.long))
        assert torch.all(env.context[:, 0] == 1) and not env.context[:, 1:].any()
        actual_state = env.physics.state
        actual_reward = env.g1_mdp.reward
        actual_prop = env.g1_mdp.proprio

        def state():
            s = actual_state()
            s[0, 1] = torch.nan
            return s

        def reward(*args, **kw):
            r, terms = actual_reward(*args, **kw)
            r[1] = torch.inf
            return r, terms

        def proprio(*args, **kw):
            p = actual_prop(*args, **kw)
            p[2, 0] = torch.nan
            monkeypatch.setattr(env.g1_mdp, "proprio", actual_prop)
            return p

        monkeypatch.setattr(env.physics, "state", state)
        monkeypatch.setattr(env.g1_mdp, "reward", reward)
        monkeypatch.setattr(env.g1_mdp, "proprio", proprio)
        env.frame.fill_(18)
        obs, r, term, trunc, extras = env.step(torch.zeros(4, 29))
        final = extras["final_obs"]
        assert final["valid"].tolist() == [False, False, False, True]
        assert term[:3].all() and not trunc[:3].any() and trunc[3]
        assert not r[:3].any() and torch.isfinite(r).all()
        for group in (obs, final["obs"]):
            assert all(torch.isfinite(v).all() for v in group["state"].values())
    finally:
        env.close()


@requires_steel
@pytest.mark.parametrize("training", [True, False])
def test_reset_sampler_uses_training_discount_and_failure_share(training):
    from imitationlab.envs.isaaclab.task_model.g1_math import G1ReferenceLibrary
    from imitationlab.envs.steel_metal.g1 import SteelG1Env

    rows = torch.zeros(20, 36)
    rows[:, 3] = 1
    env = SteelG1Env(
        G1ReferenceLibrary.from_qpos(rows, [20]),
        2,
        training=training,
        discount=0.97,
        reset_fail_share=0.42,
    )
    try:
        assert env.g1_reset_sampler.discount == 0.97
        assert env.g1_reset_sampler.fail_share == (0.42 if training else 0)
    finally:
        env.close()
