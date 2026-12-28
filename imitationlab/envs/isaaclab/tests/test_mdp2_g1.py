"""The native MDP2 ``imitation-g1-v1`` env against the task model's Torch math."""

import contextlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("isaaclab_experimental.mdp2")

TASK = "imitation-g1-v1"
LENGTHS = (16, 24, 90)  # clip rows; the bank keeps one less per clip


@pytest.fixture(scope="module")
def manifest(tmp_path_factory) -> str:
    """Three short upright clips with distinct motion."""
    from imitationlab.envs.isaaclab.task_model.g1_kinematics import (
        G1_ISAACLAB_JOINT_NAMES,
    )

    root = tmp_path_factory.mktemp("g1_clips")
    entries = []
    for clip, frames in enumerate(LENGTHS):
        time = np.arange(frames, dtype=np.float32) / 50.0
        qpos = np.zeros((frames, 36), np.float32)
        qpos[:, 0] = 0.1 * clip + 0.2 * time
        qpos[:, 2] = 0.79
        yaw = 0.2 * clip + 0.5 * time
        qpos[:, 3], qpos[:, 6] = np.cos(yaw / 2), np.sin(yaw / 2)
        phase = np.linspace(0, 2, len(G1_ISAACLAB_JOINT_NAMES), dtype=np.float32)
        # Below the narrowest joint limit (ankle roll, 0.26 rad).
        qpos[:, 7:] = 0.08 * (clip + 1) * np.sin(3 * time[:, None] + phase)
        np.savez(root / f"clip{clip}.npz", qpos=qpos, fps=50)
        entries.append(
            {"name": f"clip{clip}", "path": f"clip{clip}.npz", "input_fps": 50}
        )
    path = root / "manifest.json"
    path.write_text(json.dumps({"dataset": {"trajectories": {"lafan1_csv": entries}}}))
    return str(path)


def _cfg(manifest, num_envs=4, **fields):
    from imitationlab.envs.isaaclab.tasks.locomotion.config.g1.g1_env_cfg import (
        ImitationG1EnvCfg,
    )

    cfg = ImitationG1EnvCfg()
    cfg.scene.num_envs = num_envs
    cfg.data.manifest = manifest
    cfg.seed = 3
    for name, value in fields.items():
        assert hasattr(cfg, name), name
        setattr(cfg, name, value)
    return cfg


@contextlib.contextmanager
def _env(cfg):
    import gymnasium as gym

    import imitationlab.envs.isaaclab.tasks.locomotion.config.g1  # noqa: F401

    env = gym.make(TASK, cfg=cfg).unwrapped
    try:
        yield env.imitation_interface
    finally:
        env.close()


def _actions(env, step):
    generator = torch.Generator().manual_seed(100 + step)
    return 0.2 * torch.randn(env.num_envs, 29, generator=generator).to(env.device)


def _rotmat(quat):
    from imitationlab.envs.isaaclab.task_model.g1_kinematics import quat_wxyz_to_matrix

    return quat_wxyz_to_matrix(quat)


def _close(actual, expected, atol=1e-4):
    torch.testing.assert_close(actual, expected, atol=atol, rtol=1e-5)


def test_config_resolves_and_serializes(tmp_path, manifest):
    from isaaclab.utils.io import dump_yaml

    cfg = _cfg(manifest, library_env_window=64)
    cfg.resolve()
    assert cfg.capture and cfg.max_episode_length == 500
    assert cfg.resolved_data is not None and cfg.task.commands.reference is not None
    assert cfg.scene.robot.spawn.usd_path.endswith((".usd", ".usda"))
    dump_yaml(str(tmp_path / "env.yaml"), cfg)
    assert "step_mode: graph" in (tmp_path / "env.yaml").read_text()
    for fields, match in (
        ({"step_mode": "fast"}, "step_mode"),
        ({"pinned_reset": True, "reset_fail_share": 0.3}, "reset_fail_share"),
        ({"reward_kernel_scale": 0.0}, "reward_kernel_scale"),
    ):
        with pytest.raises(ValueError, match=match):
            _cfg(manifest, **fields).resolve()


def test_capture_follows_step_mode_and_encoder(manifest, frozen_encoder):
    cfg = _cfg(manifest, capture=False)
    cfg.resolve()
    assert not cfg.capture
    for mode in ("eager", "masked", "graph"):
        cfg = _cfg(manifest, step_mode=mode)
        cfg.resolve()
        assert cfg.capture == (mode == "graph")
    cfg = _cfg(manifest, step_mode="graph", skill_encoder_path=str(frozen_encoder))
    cfg.resolve()
    assert cfg.skill_encoder_sha256 and not cfg.capture


def test_native_termination_logs_and_g1_metrics_are_step_snapshots(manifest):
    """Supply the ending flags directly and run the native episode logger on CPU."""
    from isaaclab_experimental import mdp2

    from imitationlab.envs.isaaclab.contracts import REQUIRED_ENV_LOG_ENTRIES
    from imitationlab.envs.isaaclab.envs.mdp2 import MDP2Env
    from imitationlab.envs.isaaclab.tasks.locomotion.interface import G1Interface
    from imitationlab.envs.isaaclab.tasks.locomotion.mdp.metrics import (
        G1TrackingMetrics,
    )

    env = MDP2Env.__new__(MDP2Env)
    interface = env.imitation_interface = G1Interface.__new__(G1Interface)
    interface.env = env
    env.cfg = _cfg(manifest)
    env.scene = SimpleNamespace(num_envs=4)
    env.sim = SimpleNamespace(device="cpu")
    env.cfg.task = mdp2.TaskCfg(
        terminations={
            name: mdp2.Termination(
                mdp2.Term(torch=lambda: torch.zeros(4, dtype=torch.bool)),
                time_out=term.time_out,
            )
            for name, term in env.cfg.task.to_task_cfg().terminations.items()
        }
    )
    schema = mdp2.SceneSchema(num_worlds=4, step_dt=env.step_dt, entities={})
    builder = mdp2.MDPBuilder(schema)
    builder.add_task(env.cfg.task)
    env.mdp = builder.finalize(
        device="cpu", backend="warp", diagnostics=True, final_observations=True
    )
    env.transition = env.mdp.transition()
    env._episode_rewards = None
    env._observations, env.extras = {}, {}
    env._bind()
    env.metrics = G1TrackingMetrics(4, "cpu", 10)
    env._log_rewards = torch.zeros(len(env._reward_names))
    env.metrics.log_metrics.fill_(12.0)
    env._step_or_replay = lambda action: MDP2Env._after_evaluate(env)

    def log(*reasons):
        flags = env.transition.termination_terms.torch
        flags.zero_()
        for row, name in enumerate(reasons):
            flags[row, env._termination_names.index(name)] = True
        env.transition.done.torch.copy_(flags.any(dim=1))
        return env.step(torch.empty(4, 0))[-1]["log"]

    first = log("tracking_failed", "time_out", "reference_finished")
    assert set(REQUIRED_ENV_LOG_ENTRIES) <= first.keys()
    assert first["Episode_Termination/time_out"] == 0.25
    assert first["Episode_Termination/reference_finished"] == 0.25
    env.metrics.log_metrics.fill_(18.0)
    second = log("tracking_failed", "tracking_failed")
    # The third world's latest episode still ended at the clip boundary.
    assert second["Episode_Termination/reference_finished"] == 0.25
    assert second["Episode_Termination/time_out"] == 0
    assert second["Episode_Termination/tracking_failed"] == 0.5
    assert second["Metrics/reference/mpjpe_l_mm"] == 18
    assert first["Episode_Termination/tracking_failed"] == 0.25
    assert first["Metrics/reference/mpjpe_l_mm"] == 12


@pytest.mark.gpu
@pytest.mark.parametrize("custom_weights", [False, True])
def test_observations_and_rewards_match_the_task_model(manifest, custom_weights):
    cfg = _cfg(
        manifest,
        pinned_reset=True,
        pinned_ranks=[2],
        reset_noise=False,
        observation_noise=False,
    )
    if custom_weights:
        cfg.task.rewards.action_rate.weight *= 0.5
        cfg.task.rewards.root_ori.weight = 0.75
        cfg.task.rewards.body_ang_vel = None
    with _env(cfg) as env:
        assert env.g1_library.num_trajectories == 3
        assert env.expert_trajectory_motion_names() == ("clip0", "clip1", "clip2")
        library, mdp = env.g1_library, env.g1_mdp
        obs, _ = env.reset()
        rank, frame = env.g1_cursor()
        assert rank.tolist() == [2] * 4 and frame.tolist() == [0] * 4
        # An exact reset: the live bodies are the reference bodies.
        live, ref = env.g1_body_state_w(), env.g1_reference_body_state_w()
        _close(live[0], ref[0])
        _close(_rotmat(live[1]), _rotmat(ref[1]))
        _close(live[2], ref[2], atol=2e-3)
        _close(live[3], ref[3], atol=2e-3)

        previous = torch.zeros(4, 29, device=env.device)
        history = env.history.proprio.clone()
        for step in range(1, 5):
            action = _actions(env, step)
            obs, reward, terminated, truncated, extras = env.step(action)
            assert not (terminated | truncated).any()
            rank, frame = env.g1_cursor()
            assert frame.tolist() == [step] * 4
            state, context = env.g1_state(), env.g1_context
            body_p, body_q, body_v, body_w = env.g1_body_state_w()
            total, parts = mdp.reward(
                state,
                action,
                previous,
                rank,
                frame,
                body_state=(body_p, _rotmat(body_q), body_v, body_w),
            )
            _close(reward, total, atol=1e-5)
            for name, value in parts.items():
                _close(env.g1_reward_parts[name], value, atol=1e-5)
                _close(extras["log"][f"Reward/{name}"], value.mean(), atol=1e-5)
            previous = action

            proprio = mdp.proprio(state, action, context, rank, frame)
            _close(env.history.proprio[:, -1], proprio)
            _close(env.history.proprio[:, :-1], history[:, 1:])
            history = env.history.proprio.clone()
            goal = library.goal(rank, frame, 10)
            _close(obs["policy"]["features"], torch.cat((history.flatten(1), goal), -1))
            critic = mdp.critic_features(state, context, rank, frame)
            _close(obs["critic"]["features"], torch.cat((critic, goal), -1))
            rows = env.g1_task.read_obs(obs["state"])
            _close(rows["hist_states"], env.history.states)
            _close(rows["state"], state)
            _close(rows["hist_actions"], env.history.actions)
            _close(rows["context"], context)
            assert torch.equal(rows["rank"], rank) and torch.equal(rows["frame"], frame)
            assert (
                rows["episode_step"].tolist() == [step] * 4 and not rows["push"].any()
            )
            _close(obs["state"]["proprio_history"], history.flatten(1))
            # The written targets are those of the public action mapping.
            ids = env.robot.find_joints(
                list(env.robot.joint_names), preserve_order=True
            )[0]
            assert len(ids) == 29
            _close(
                env.robot.data.joint_pos_target.torch[:, env.joint_ids],
                env.g1_action_target(action),
            )
        assert env.is_captured and env.num_graphs == 1
        assert set(env.required_log_entries) <= set(extras["log"])


@pytest.mark.gpu
def test_clip_end_publishes_the_old_episode_then_resets(manifest):
    last = LENGTHS[0] - 2
    cfg = _cfg(
        manifest,
        num_envs=2,
        pinned_reset=True,
        pinned_ranks=[0],
        pinned_start_frame=last - 2,
        observation_noise=False,
    )
    with _env(cfg) as env:
        env.reset()
        for step in (1, 2):
            action = _actions(env, step)
            obs, _, terminated, truncated, extras = env.step(action)
            assert truncated.tolist() == [step == 2] * 2 and not terminated.any()
        terms = env.last_termination_terms()
        assert terms["reference_finished"].all()
        assert not terms["time_out"].any() and not terms["tracking_failed"].any()
        final = env.g1_task.read_obs(extras["final_obs"]["state"])
        assert final["frame"].tolist() == [last] * 2
        assert final["episode_step"].tolist() == [2] * 2
        _close(final["hist_actions"][:, -1], action)
        after = env.g1_task.read_obs(obs["state"])
        assert after["frame"].tolist() == [last - 2] * 2
        assert after["episode_step"].tolist() == [0] * 2
        assert not after["hist_actions"].any()
        _close(
            env.history.proprio,
            env.history.proprio[:, -1:].expand_as(env.history.proprio),
            0.0,
        )
        # The ended episode is logged: the share per termination and the MPJPE.
        log = extras["log"]
        assert log["Episode_Termination/reference_finished"] == 1
        assert log["Metrics/reference/mpjpe_l_mm"] > 0


@pytest.mark.gpu
def test_time_limit_truncates_on_its_own_step(manifest):
    cfg = _cfg(manifest, pinned_reset=True, pinned_ranks=[2], episode_length_s=0.1)
    with _env(cfg) as env:
        env.reset()
        assert env.max_episode_length == 5
        for step in range(1, 13):
            _, _, terminated, truncated, extras = env.step(_actions(env, step) * 0)
            assert not terminated.any()
            assert truncated.tolist() == [step % 5 == 0] * 4, step
            assert env.episode_length_buf.tolist() == [step % 5] * 4
            assert env.g1_cursor()[1].tolist() == [step % 5] * 4
            if step % 5 == 0:
                final = env.g1_task.read_obs(extras["final_obs"]["state"])
                assert final["frame"].tolist() == [5] * 4
                assert extras["log"]["Episode_Termination/time_out"] == 1


@pytest.mark.gpu
def test_shoulder_guard_only_changes_sampled_starts(manifest, tmp_path):
    path = tmp_path / "manifest.json"
    path.write_bytes(Path(manifest).read_bytes())
    for source in Path(manifest).parent.glob("clip*.npz"):
        with np.load(source) as data:
            qpos = data["qpos"]
        qpos[:, 22:24] = [-1.1, 0.9]
        np.savez(tmp_path / source.name, qpos=qpos, fps=50)

    cfg = _cfg(
        str(path),
        self_collision_enabled=True,
        reset_shoulder_guard=True,
        start_gap=0.01,
        reset_noise=False,
        observation_noise=False,
        randomize_context=False,
        episode_length_s=0.02,
    )
    with _env(cfg) as env:
        obs, _ = env.reset()
        library = env.g1_library
        zeros = torch.zeros(env.num_envs, 29, device=env.device)
        for _ in range(3):
            rank, frame = env.g1_cursor()
            state = env.g1_state()
            ref = library.ref_state(rank, frame)
            _close(ref[:, 28:30], state.new_tensor([[-1.1, 0.9]]).expand(len(rank), 2))
            _close(
                state[:, 28:30], state.new_tensor([[0.1, -0.1]]).expand(len(rank), 2)
            )
            _close(
                env.robot.data.joint_pos_target.torch[:, env.joint_ids], state[:, 13:42]
            )
            _close(env.history.states, state[:, None].expand(-1, 10, -1))
            mdp, context = env.g1_mdp, env.g1_context
            history = mdp.proprio(state, zeros, context, rank, frame).repeat(1, 10)
            goal = library.goal(rank, frame, 10)
            _close(obs["policy"]["features"], torch.cat((history, goal), -1))
            critic = mdp.critic_features(state, context, rank, frame)
            _close(obs["critic"]["features"], torch.cat((critic, goal), -1))
            obs, _, terminated, truncated, _ = env.step(zeros)
            assert (terminated | truncated).all()
        assert env.is_captured
        # The same environment also serves explicit replay and pinned readouts.
        env.reset_to_reference(rank.clone(), torch.ones_like(rank))
        _close(env.g1_state()[:, 28:30], ref[:, 28:30])
        env.set_pinned_selection([0], start_frame=1)
        env.reset()
        _close(env.g1_state()[:, 28:30], ref[:, 28:30])


@pytest.mark.gpu
def test_capture_and_eager_agree_across_resets(manifest):
    runs = {}
    for mode in ("eager", "graph"):
        with _env(_cfg(manifest, num_envs=8, step_mode=mode)) as env:
            obs, _ = env.reset()
            records = [obs["policy"]["features"]]
            dones = 0
            for step in range(30):
                obs, reward, terminated, truncated, extras = env.step(
                    _actions(env, step)
                )
                dones += int((terminated | truncated).sum())
                records += [
                    obs["policy"]["features"],
                    obs["critic"]["features"],
                    extras["final_obs"]["policy"]["features"].clone(),
                    reward,
                    terminated,
                    truncated,
                ]
            assert dones > 0
            assert env.is_captured == (mode == "graph")
            assert env.num_graphs == int(mode == "graph")
            runs[mode] = [value.cpu() for value in records]
    for eager, graph in zip(runs["eager"], runs["graph"], strict=True):
        if eager.dtype == torch.bool:
            assert torch.equal(eager, graph)
        else:
            _close(graph, eager, atol=2e-3)


@pytest.mark.gpu
def test_startup_and_reset_randomization(manifest):
    with _env(_cfg(manifest, num_envs=64)) as env:
        context = env.g1_context
        friction, com = context[:, 0].clone(), context[:, 30:33].clone()
        assert friction.min() >= 0.3 and friction.max() <= 1.2 and friction.std() > 0.1
        width = com.new_tensor([0.025, 0.05, 0.05])
        assert (com.abs() <= width).all() and com.std() > 0.005
        torso = env.robot.find_bodies("torso_link")[0][0]
        live = env.robot.data.body_com_pos_b.torch[:, torso]
        _close(live - com, (live - com)[:1].expand_as(live), atol=1e-6)
        env.reset()
        first = context[:, 1:30].clone()
        assert (first.abs() <= 0.01).all() and first.std() > 0.001
        starts = set()
        for _ in range(3):
            env.reset()
            rank, frame = env.g1_cursor()
            assert (frame <= env.g1_library.length[rank] - 2).all()
            starts |= set(zip(rank.tolist(), frame.tolist(), strict=True))
        assert len({rank for rank, _ in starts}) == 3 and len(starts) > 20
        assert not torch.equal(first, context[:, 1:30])
        assert torch.equal(friction, context[:, 0])
        assert torch.equal(com, context[:, 30:33])
        # Reset noise moves the state off the reference; sensor noise is on.
        rank, frame = env.g1_cursor()
        state = env.g1_state()
        assert (
            state[:, :2] - env.g1_library.ref_state(rank, frame)[:, :2]
        ).std() > 0.01
        clean = env.g1_mdp.proprio(state, torch.zeros_like(first), context, rank, frame)
        noise = (env.history.proprio[:, -1] - clean).abs()
        assert (noise <= env.g1_mdp.noise_width + 2e-5).all() and noise.max() > 0.01

        env.reset(seed=11)
        seeded = env.g1_state(), env.history.proprio.clone(), env.g1_cursor()[1].clone()
        env.reset(seed=11)
        _close(env.history.proprio, seeded[1], 1e-5)
        assert torch.equal(env.g1_cursor()[1], seeded[2])


@pytest.mark.gpu
def test_clean_context(manifest):
    cfg = _cfg(manifest, randomize_context=False, clean_friction=0.8)
    with _env(cfg) as env:
        env.reset()
        assert (env.g1_context[:, 0] == 0.8).all()
        assert not env.g1_context[:, 1:].any()


@pytest.mark.gpu
def test_sampler_options_and_explicit_starts(manifest, tmp_path):
    names = tmp_path / "exclude.txt"
    names.write_text("clip1  # not sampled\n")
    cfg = _cfg(
        manifest,
        num_envs=32,
        reset_exclude_names_file=str(names),
        reset_fail_share=0.3,
    )
    with _env(cfg) as env:
        sampler = env.g1_reset_sampler
        assert sampler.fail_share == 0.3
        # As the evaluation probe does: a focus before the first captured step.
        assert not env.is_captured
        sampler.enable_focus()
        env.reset()
        for step in range(40):
            env.step(_actions(env, step))
            assert (env.g1_cursor()[0] != 1).all()
        assert env.is_captured
        assert sampler.bin_G.abs().sum() > 0 and sampler.bin_fail.sum() >= 0

        ranks = torch.arange(32) % 3
        frames = torch.arange(32) % 5
        obs, _ = env.reset_to_reference(ranks, frames)
        assert env.g1_cursor()[0].tolist() == ranks.tolist()
        assert env.g1_cursor()[1].tolist() == frames.tolist()
        _close(obs["state"]["reference_cursor"][:, 1].cpu(), frames.float())
        with pytest.raises(ValueError, match="following frame"):
            env.reset_to_reference(ranks, torch.full((32,), 1000))
        with pytest.raises(ValueError, match="outside the bank"):
            env.reset_to_reference(ranks + 3)

        env.set_pinned_selection([2, 0], start_frame=4)
        env.reset()
        assert env.g1_cursor()[0].tolist() == [2, 0] * 16
        assert env.g1_cursor()[1].tolist() == [4] * 32


@pytest.mark.gpu
def test_disabled_terminations_and_state_only(manifest):
    cfg = _cfg(
        manifest,
        terminations_enabled=False,
        state_only_observations=True,
        episode_length_s=0.1,
    )
    with _env(cfg) as env:
        obs, _ = env.reset()
        assert set(obs) == {"state"}
        for step in range(25):
            obs, _, terminated, truncated, extras = env.step(
                torch.full((4, 29), 3.0, device=env.device)
            )
            assert not (terminated | truncated).any()
        assert env.episode_length_buf.tolist() == [25] * 4
        rank, frame = env.g1_cursor()
        assert (frame <= env.g1_library.length[rank] - 1).all()
        assert set(extras["final_obs"]) == {"state"}
        with pytest.raises(ValueError, match="state_only_observations"):
            _ = env.terminal_observation_is_post_step


@pytest.mark.gpu
def test_validation_surface(manifest):
    cfg = _cfg(manifest, pinned_reset=True, pinned_ranks=[2], reset_noise=False)
    with _env(cfg) as env:
        env.reset()
        rank = env.g1_cursor()[0]
        frame = torch.full_like(rank, 7)
        env.g1_set_cursor(rank, frame, torch.full_like(rank, 3))
        assert env.g1_cursor()[1].tolist() == [7] * 4
        assert env.episode_length_buf.tolist() == [3] * 4
        # The frame-0 pose is within both failure thresholds of frame 7.
        terminated, truncated = env.g1_evaluate_terminations()
        assert not terminated.any() and not truncated.any()
        pose = env.robot.data.root_link_pose_w.torch.clone()
        pose[:2, 2] -= 0.5
        env.robot.write_root_link_pose_to_sim_index(root_pose=pose)
        terminated, _ = env.g1_evaluate_terminations()
        assert terminated.tolist() == [True, True, False, False]
        action = torch.linspace(-2, 2, 29, device=env.device).expand(4, -1).clone()
        env.g1_apply_action(action)
        _close(
            env.robot.data.joint_pos_target.torch[:, env.joint_ids],
            env.g1_action_target(action),
            atol=1e-6,
        )
        with pytest.raises(ValueError, match="pinned_reset"):
            env.make_eval_probe(None, Path("."))


@pytest.mark.gpu
def test_forward_kinematics_bank_matches_the_body_table(manifest, monkeypatch):
    from imitationlab.envs.isaaclab.tasks.locomotion.mdp.commands import (
        motion_reference as reference,
    )

    records = {}
    for rows, fields in (
        (reference.MAX_BODY_TABLE_ROWS, {}),
        (0, {}),
        (reference.MAX_BODY_TABLE_ROWS, {"library_host_mapped": True}),
    ):
        monkeypatch.setattr(reference, "MAX_BODY_TABLE_ROWS", rows)
        cfg = _cfg(manifest, pinned_reset=True, **fields)
        with _env(cfg) as env:
            assert env.reference.table.has_bodies == (rows > 0 and not fields)
            env.reset()
            values = []
            for step in range(6):
                obs, reward, *_ = env.step(_actions(env, step))
                values += [reward.cpu(), obs["critic"]["features"].cpu()]
            records[(rows, bool(fields))] = values
    table, *others = records.values()
    for other in others:
        for expected, actual in zip(table, other, strict=True):
            _close(actual, expected, atol=1e-3)


@pytest.fixture
def frozen_encoder(tmp_path):
    from imitationlab.encoders.diffsr.pretrain import HighLevelSkillDiffSRConfig
    from imitationlab.encoders.skill_encoder import build_skill_encoder

    encoder_cfg = HighLevelSkillDiffSRConfig(
        horizon_steps=4,
        z_dim=8,
        encoder_hidden_dims=(16,),
        encoder_window_mode="intermediate",
        macro_anchor_mode="robot_heading",
        macro_frame_stride=1,
        source_anchor="current",
    )
    encoder = build_skill_encoder(
        state_dim=38,
        window_steps=3,
        z_dim=8,
        hidden_dims=(16,),
        spec=encoder_cfg.latent_spec(),
        activation=encoder_cfg.encoder_activation,
        layer_norm=encoder_cfg.encoder_layer_norm,
    )
    path = tmp_path / "encoder.pt"
    torch.save(
        {
            "config": encoder_cfg.to_dict(),
            "skill_encoder_state_dict": encoder.state_dict(),
        },
        path,
    )
    return path


@pytest.mark.gpu
def test_frozen_encoder_command(manifest, frozen_encoder):
    cfg = _cfg(
        manifest, skill_encoder_path=str(frozen_encoder), observation_noise=False
    )
    with _env(cfg) as env:
        assert not cfg.capture and env.cfg.skill_encoder_sha256
        env.reset()
        for step in range(3):
            obs, *_ = env.step(_actions(env, step))
        state = env.g1_state()
        rank, frame = env.g1_cursor()
        command = env.g1_task.goal(state, rank, frame)
        _close(obs["policy"]["features"][:, 990:], command)
        assert obs["policy"]["features"].shape == (4, 1000)
        critic = env.g1_mdp.critic_features(state, env.g1_context, rank, frame)
        _close(obs["critic"]["features"], torch.cat((critic, command), -1))


@pytest.mark.gpu
def test_real_clip_manifest():
    manifest = os.environ.get("IMITATIONLAB_G1_MANIFEST")
    if not manifest:
        pytest.skip("Set IMITATIONLAB_G1_MANIFEST to a 50 Hz manifest or packed bank")
    with _env(_cfg(manifest, num_envs=16)) as env:
        obs, _ = env.reset()
        for step in range(20):
            obs, reward, *_, extras = env.step(_actions(env, step))
            assert torch.isfinite(reward).all()
            for group in obs.values():
                assert all(torch.isfinite(value).all() for value in group.values())
        assert env.num_graphs == 1
        assert set(env.required_log_entries) <= set(extras["log"])
