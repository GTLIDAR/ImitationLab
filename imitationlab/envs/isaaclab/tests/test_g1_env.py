"""imitation-g1-v1 protocol pins without starting the simulator.

Stepping, resets and terminal observations are checked on the live env in
``test_mdp2_g1.py``.
"""

import re
from types import SimpleNamespace

import gymnasium as gym
import pytest

pytest.importorskip("isaaclab_experimental.mdp2")

import imitationlab.envs.isaaclab.tasks  # noqa: E402,F401  (registers the gym tasks)
from imitationlab.envs.isaaclab.assets.unitree_g1.config import (  # noqa: E402
    UNITREE_G1_29DOF_MIMIC_ACTION_SCALE,
)
from imitationlab.envs.isaaclab.task_model.g1_kinematics import (  # noqa: E402
    G1_ISAACLAB_JOINT_NAMES,
)
from imitationlab.envs.isaaclab.tasks.locomotion.interface import G1Interface  # noqa: E402
from imitationlab.envs.isaaclab.tasks.locomotion.config.g1.g1_env_cfg import (
    ImitationG1EnvCfg,
)  # noqa: E402


def _readout_cfg() -> ImitationG1EnvCfg:
    """The settings ``imitationlab evaluate`` applies: pinned clips, clean physics."""
    return ImitationG1EnvCfg(
        pinned_reset=True,
        reset_noise=False,
        observation_noise=False,
        randomize_context=False,
    )


@pytest.mark.parametrize("encoder", ["", "encoder.pt"])
def test_public_g1_task_binds_mbrl_to_the_configured_interface(encoder):
    from imitationlab.envs.isaaclab.tasks.locomotion.config.g1.agents.mbrl_cfg import (
        EXPLICIT_TASK,
        LATENT_TASK,
        G1MBRLConfig,
    )

    spec = gym.spec("imitation-g1-v1")
    assert spec.kwargs["env_cfg_entry_point"].endswith(":ImitationG1EnvCfg")
    cfg = ImitationG1EnvCfg(skill_encoder_path=encoder)
    agent = G1MBRLConfig()
    agent.bind_env_config(cfg)
    expected = (LATENT_TASK, "z") if encoder else (EXPLICIT_TASK, "explicit")
    assert (agent.mbrl.task_model, agent.mbrl.goal) == expected


def test_robot_and_physics_are_the_replica_contract():
    cfg = ImitationG1EnvCfg()
    cfg.resolve()
    assert cfg.sim.dt == 0.02 and cfg.decimation == 1
    assert cfg.sim.physics.num_substeps == 4
    solver = cfg.sim.physics.solver_cfg
    assert (solver.njmax, solver.nconmax, solver.cone, solver.integrator) == (
        500,
        128,
        "pyramidal",
        "implicitfast",
    )
    assert solver.use_mujoco_contacts
    (articulation,) = cfg.scene.robot.spawn.articulation_props
    assert not articulation.self_collision_enabled
    assert cfg.scene.robot.soft_joint_pos_limit_factor == 0.9
    assert cfg.clean_friction == 1.0 and cfg.randomize_context
    assert cfg.episode_length_s == 10 and not cfg.is_finite_horizon
    assert cfg.command_interface.reference.anchor_body_name == "pelvis"
    assert cfg.data.resolved_reference_prefetch_mode() == "next"
    assert cfg.terminations_enabled and cfg.max_episode_length == 500
    # Independently specified motor table from the replica, by anatomical group.
    motors = {
        "hip_pitch": (88, 32, 0.010177520),
        "hip_roll": (139, 20, 0.025101925),
        "hip_yaw": (88, 32, 0.010177520),
        "knee": (139, 20, 0.025101925),
        "ankle_pitch": (50, 37, 0.007219450),
        "ankle_roll": (50, 37, 0.007219450),
        "waist_yaw": (88, 32, 0.010177520),
        "waist_roll": (50, 37, 0.007219450),
        "waist_pitch": (50, 37, 0.007219450),
        "shoulder_pitch": (25, 37, 0.003609725),
        "shoulder_roll": (25, 37, 0.003609725),
        "shoulder_yaw": (25, 37, 0.003609725),
        "elbow": (25, 37, 0.003609725),
        "wrist_roll": (25, 37, 0.003609725),
        "wrist_pitch": (5, 22, 0.00425),
        "wrist_yaw": (5, 22, 0.00425),
    }
    natural_frequency = 10 * 2 * 3.1415926535

    def value_for(value, name):
        if not isinstance(value, dict):
            return value
        return next(v for pat, v in value.items() if re.fullmatch(pat, name))

    for name in G1_ISAACLAB_JOINT_NAMES:
        key = name.replace("left_", "").replace("right_", "").replace("_joint", "")
        effort, velocity, armature = motors[key]
        actuator = next(
            a
            for a in cfg.scene.robot.actuators.values()
            if any(re.fullmatch(pat, name) for pat in a.joint_names_expr)
        )
        assert value_for(actuator.joint_effort_limit, name) == effort
        assert value_for(actuator.joint_velocity_limit, name) == velocity
        assert value_for(actuator.actuator_velocity_limit, name) == velocity
        assert value_for(actuator.armature, name) == pytest.approx(armature)
        assert value_for(actuator.stiffness, name) == pytest.approx(
            armature * natural_frequency**2
        )
        assert value_for(actuator.damping, name) == pytest.approx(
            4 * armature * natural_frequency
        )
        assert value_for(UNITREE_G1_29DOF_MIMIC_ACTION_SCALE, name) == pytest.approx(
            0.25 * effort / (armature * natural_frequency**2)
        )


def test_shoulder_guard_requires_sampled_self_contact_resets():
    assert not ImitationG1EnvCfg().reset_shoulder_guard
    cfg = ImitationG1EnvCfg(reset_shoulder_guard=True)
    with pytest.raises(ValueError, match="self-collision"):
        cfg.resolve()
    cfg.self_collision_enabled = True
    cfg.resolve()
    assert cfg.task.events.history.params["reset_shoulder_guard"] is True
    readout = _readout_cfg()
    readout.self_collision_enabled = True
    readout.reset_shoulder_guard = True
    with pytest.raises(ValueError, match="pinned_reset"):
        readout.resolve()


def test_g1_self_collision_override_updates_the_spawned_articulation():
    cfg = ImitationG1EnvCfg()
    assert not cfg.self_collision_enabled
    cfg.self_collision_enabled = True
    cfg.resolve()
    (articulation,) = cfg.scene.robot.spawn.articulation_props
    assert articulation.self_collision_enabled is True
    articulation.self_collision_enabled = False
    assert cfg.self_collision_enabled is False
    with pytest.raises(ValueError, match="boolean"):
        cfg.self_collision_enabled = "false"


@pytest.mark.parametrize("slots", [-1, 1.5, True, 129])
def test_g1_rejects_invalid_ccd_capacity(slots):
    cfg = ImitationG1EnvCfg(ccd_slots_per_world=slots)
    cfg.self_collision_enabled = True
    with pytest.raises(ValueError, match="ccd_slots_per_world"):
        cfg.resolve()


def test_g1_compact_collision_workspace_requires_guard(monkeypatch):
    from isaaclab_newton.physics.monitor_cfg import MJWarpOverflowMonitorCfg

    cfg = ImitationG1EnvCfg(ccd_slots_per_world=8)
    with pytest.raises(ValueError, match="self-collision"):
        cfg.resolve()
    cfg = ImitationG1EnvCfg(ccd_slots_per_world=8)
    cfg.self_collision_enabled = True
    cfg.resolve()
    (guard,) = cfg.sim.physics.monitors
    assert isinstance(guard, MJWarpOverflowMonitorCfg) and guard.action == "raise"
    d = SimpleNamespace(naccdmax=8192, naconmax=8192, njmax=500, nworld=64)
    backend = SimpleNamespace(solver=SimpleNamespace(mjw_data=d), monitors=[])
    env = SimpleNamespace(
        sim=SimpleNamespace(backend_manager=SimpleNamespace(backend=backend))
    )
    with pytest.raises(RuntimeError, match="overflow monitor"):
        cfg.bind(env)
    assert d.naccdmax == 8192
    backend.monitors.append(SimpleNamespace(cfg=guard))
    monkeypatch.setattr(G1Interface, "__init__", lambda self, env: None)
    cfg.bind(env)
    assert (d.naccdmax, d.naconmax, d.njmax) == (512, 8192, 500)


def test_the_task_rejects_a_changed_control_rate():
    cfg = ImitationG1EnvCfg()
    cfg.sim.dt = 0.01
    with pytest.raises(ValueError, match="0.02"):
        cfg.resolve()


def test_the_task_reads_the_next_reference_prefetch_setting():
    cfg = ImitationG1EnvCfg()
    cfg.resolve()
    assert cfg.data.resolved_reference_prefetch_mode() == "next"


def _state_only_env() -> G1Interface:
    env = G1Interface.__new__(G1Interface)
    env.env = SimpleNamespace(cfg=SimpleNamespace(state_only_observations=True))
    return env


def test_state_only_observations_defaults_off():
    assert ImitationG1EnvCfg().state_only_observations is False
    assert _readout_cfg().state_only_observations is False


def test_qualification_tools_refuse_state_only_observations():
    from imitationlab.evaluation.dynamics.g1_env_validation import (
        qualify_g1_environment,
    )

    with pytest.raises(ValueError, match="state_only_observations"):
        qualify_g1_environment(_state_only_env())


def test_torchrl_wrapper_refuses_a_step_without_the_policy_groups():
    from imitationlab.envs.isaaclab.envs.torchrl_adapter import IsaacLabWrapper

    wrapper = SimpleNamespace(_base_isaac_env=_state_only_env)
    with pytest.raises(ValueError, match="MBRL-only"):
        IsaacLabWrapper._step(wrapper, None)


def test_reset_fail_share_defaults_off_and_rejects_a_useless_setting():
    assert ImitationG1EnvCfg().reset_fail_share == 0.0
    cfg = ImitationG1EnvCfg()
    cfg.reset_fail_share = 0.3
    cfg.resolve()
    for share in (1.0, -0.1):
        cfg.reset_fail_share = share
        with pytest.raises(ValueError, match="reset_fail_share"):
            cfg.resolve()
    readout = _readout_cfg()
    readout.reset_fail_share = 0.3
    with pytest.raises(ValueError, match="pinned_reset"):
        readout.resolve()


def test_reward_kernel_scale_defaults_to_one_and_must_be_positive():
    assert ImitationG1EnvCfg().reward_kernel_scale == 1.0
    cfg = ImitationG1EnvCfg()
    cfg.reward_kernel_scale = 0.7
    cfg.resolve()
    for scale in (0.0, -0.7, float("nan")):
        cfg.reward_kernel_scale = scale
        with pytest.raises(ValueError, match="reward_kernel_scale"):
            cfg.resolve()


def test_a_pinned_readout_keeps_the_task_kernels():
    """The replica readout is `pinned_reset` on the task, scored with its own kernels."""
    cfg = _readout_cfg()
    cfg.resolve()
    cfg.reward_kernel_scale = 0.7
    with pytest.raises(ValueError, match="own kernels"):
        cfg.resolve()


def test_heading_velocity_reward_is_off_by_default():
    assert ImitationG1EnvCfg().reward_heading_velocity is False


def test_a_pinned_readout_keeps_world_frame_velocity_targets():
    cfg = _readout_cfg()
    cfg.resolve()
    cfg.reward_heading_velocity = True
    with pytest.raises(ValueError, match="reward_heading_velocity"):
        cfg.resolve()


def test_persist_reset_stats_defaults_off_and_rejects_a_useless_setting():
    assert ImitationG1EnvCfg().persist_reset_stats is False
    readout = _readout_cfg()
    readout.persist_reset_stats = True
    with pytest.raises(ValueError, match="persist_reset_stats"):
        readout.resolve()
    cfg = ImitationG1EnvCfg()
    cfg.persist_reset_stats = True
    cfg.resolve()


def test_reset_noise_widths_are_the_replica_table():
    from imitationlab.envs.isaaclab.task_model.g1_math import RESET_NOISE_WIDTHS

    assert RESET_NOISE_WIDTHS == {
        "position": (0.05, 0.05, 0.01),
        "rotation": (0.1, 0.1, 0.2),
        "linear_velocity": (0.5, 0.5, 0.2),
        "angular_velocity": (0.52, 0.52, 0.78),
    }


def test_the_newton_selector_keeps_the_replica_solver_and_rejects_drift():
    cfg = ImitationG1EnvCfg()
    cfg.sim.physics = cfg.sim.physics.newton_mjwarp
    cfg.resolve()
    assert cfg.sim.physics.solver_cfg.njmax == 500
    assert cfg.sim.physics.solver_cfg.nconmax == 128
    assert cfg.sim.physics.solver_cfg.tolerance == 1e-6
    cfg.sim.physics.solver_cfg.nconmax = 200
    with pytest.raises(ValueError, match="nconmax=128"):
        cfg.resolve()


def test_the_agent_uses_the_replica_action_clip_and_persistent_proprio_history():
    from imitationlab.envs.isaaclab.tasks.locomotion.config.g1.agents.mbrl_cfg import (
        G1MBRLConfig,
    )

    cfg = G1MBRLConfig()
    assert cfg.mbrl.action_clip == 20.0
    assert cfg.mbrl.goal == "explicit"
    assert cfg.policy.input_keys[-1] == ("state", "proprio_history")
    assert cfg.mbrl.task_model.endswith(":G1TrackingTask")


def test_ppo_reads_the_flat_feature_groups():
    from imitationlab.envs.isaaclab.tasks.locomotion.config.g1.agents.ppo_cfg import (
        G1PPOConfig,
    )

    cfg = G1PPOConfig()
    assert cfg.policy.input_keys == [("policy", "features")]
    assert cfg.value_function.input_keys == [("critic", "features")]
    # The packed-data recipe (experiments/recipes/g1/ppo.args) adds normalization.
    assert not cfg.policy.normalize_input
    assert cfg.policy.num_cells == [512, 256, 128]
    assert cfg.ppo.actor_learning_rate is None
    assert cfg.loss.gamma == ImitationG1EnvCfg().reset_discount


def test_a_frozen_encoder_selects_the_latent_rollout_task(monkeypatch):
    from imitationlab.envs.isaaclab.tasks.locomotion.config.g1.agents.ppo_cfg import (
        G1PPOConfig,
    )
    from imitationlab.envs.isaaclab.tasks.locomotion.config.g1.agents.mbrl_cfg import (
        G1MBRLConfig,
    )

    # The encoder file is read only to pin its hash; the switch is the path.
    monkeypatch.setattr(ImitationG1EnvCfg, "_bind_skill_encoder", lambda self: 256)
    cfg = ImitationG1EnvCfg(skill_encoder_path="encoder.pt")
    cfg.resolve()
    assert cfg.data.resolved_reference_prefetch_mode() == "next"
    assert cfg.sim.physics.num_substeps == 4
    ppo = G1PPOConfig()
    agent = G1MBRLConfig()
    agent.bind_env_config(cfg)
    assert ppo.policy.input_keys == [("policy", "features")]
    assert ppo.value_function.input_keys == [("critic", "features")]
    assert agent.mbrl.goal == "z"
    assert agent.mbrl.task_model.endswith(":G1LatentTrackingTask")


def test_the_readout_settings_leave_training_alone():
    readout = _readout_cfg()
    assert readout.pinned_reset
    assert not (
        readout.reset_noise or readout.observation_noise or readout.randomize_context
    )
    training = ImitationG1EnvCfg()
    assert training.reset_noise and training.observation_noise
    assert training.randomize_context and not training.pinned_reset
    assert training.terminations_enabled


def test_the_action_term_pins_the_canonical_joint_order():
    """Newton and PhysX enumerate joints differently; the config pins the order."""
    assert list(ImitationG1EnvCfg().target_joint_names) == list(G1_ISAACLAB_JOINT_NAMES)


def test_default_rewards_remain_native_warp_and_capturable():
    from isaaclab_experimental import mdp2
    from imitationlab.envs.isaaclab.tests.test_mdp2_g1_warp_parity import _compile_task

    cfg = ImitationG1EnvCfg()
    cfg.resolve()
    mdp = _compile_task(cfg.task)
    ops = mdp.ops[mdp2.Phase.REWARDS]
    assert mdp.is_fully_capturable
    assert len(ops) == 8
    assert all(not op.torch_hooks for op in ops)
    assert all(
        use.term.warp is not None for use in cfg.task.to_task_cfg().rewards.values()
    )


def test_earlier_failure_resets_require_enabled_failure_sampling():
    with pytest.raises(ValueError, match="requires reset_fail_share"):
        ImitationG1EnvCfg(reset_fail_early_share=0.5).resolve()
    with pytest.raises(ValueError, match="reset_fail_early_share"):
        ImitationG1EnvCfg(reset_fail_share=0.15, reset_fail_early_share=1.1).resolve()
    ImitationG1EnvCfg(reset_fail_share=0.15, reset_fail_early_share=0.5).resolve()


def test_bin_exit_resets_need_active_failure_sampling_and_live_terminations():
    with pytest.raises(ValueError, match="requires reset_fail_share"):
        ImitationG1EnvCfg(reset_fail_at_bin_exit=True).resolve()
    cfg = ImitationG1EnvCfg(reset_fail_share=0.15, reset_fail_at_bin_exit=True)
    cfg.task.terminations.reference_finished = None
    with pytest.raises(ValueError, match="requires reference_finished"):
        cfg.resolve()
