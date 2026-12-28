"""Configuration of ``imitation-g1-v1`` on the native MDP2 runtime.

The MDP is reimplemented from zita-ch/supermimic_vibed 0525a23 (MIT): rewards
and terminations score the next reference frame, the explicit goal contains
velocities, and resets use the return-normalized distribution of
:class:`~imitationlab.envs.isaaclab.motion.adaptive.AdaptiveResetSampler`.

Fields are selections: a class default, a Hydra ``env.*`` override, or a
launcher argument. ``__post_init__`` declares the fixed protocol and performs no
IO. :meth:`ImitationG1EnvCfg.resolve` derives everything that follows from the
final field values and is called once by the environment constructor.

Importing this module imports Isaac Lab; the package ``__init__`` does not.
"""

from __future__ import annotations

import math
from typing import Any

import isaaclab.sim as sim_utils
from isaaclab.utils import configclass
from isaaclab_experimental.envs import Stage, Step
from isaaclab_ov.sim.schemas import PhysxRigidBodyCfg
from isaaclab_newton.physics import NewtonCfg
from isaaclab_newton.physics.monitor_cfg import MJWarpOverflowMonitorCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg

from imitationlab.envs.isaaclab.assets.unitree_g1.config import (
    UNITREE_G1_29DOF_MIMIC_CFG,
    unitree_g1_29dof_usd_articulation_cfg,
)
from imitationlab.envs.isaaclab.envs.mdp2 import MDP2EnvCfg
from imitationlab.envs.isaaclab.motion import storage_options
from imitationlab.envs.isaaclab.motion.adaptive import AdaptiveResetSampler

from ....common.config import coerce_declared_types
from isaaclab_tasks.utils.hydra import resolve_presets
from ...mdp.commands.command_interface import (
    CommandInterfaceCfg,
    ReferenceChannelCfg,
    ReferenceSelectionPreset,
)
from ...mdp.commands.motion_data import MotionDataCfg, ResolvedMotionData
from ...mdp.events import record_transition
from ...mdp.kinematics import CRITIC_FEATURE_DIM, GOAL_DIM, PROPRIO_HISTORY_DIM
from ...motion_tracking_env_cfg import (
    CONTROL_STEP_DT,
    G1PhysicsCfg,
    G1SceneCfg,
    g1_physics,
)
from ...task import G1TaskCfg
from .constants import (
    G1_29DOF_DATASET_BODY_NAMES,
    G1_29DOF_ISAACLAB_JOINT_NAMES,
    G1_EE_BODY_NAMES,
    G1_KEYPOINT5_BODY_NAMES,
    G1_TRACKED_BODY_NAMES,
)


STEP_MODES = ("graph", "masked", "eager")


@configclass
class ImitationG1EnvCfg(MDP2EnvCfg):
    """``imitation-g1-v1``: explicit or frozen-encoder commands on one MDP."""

    scene: G1SceneCfg = G1SceneCfg(num_envs=4096, env_spacing=0.0)
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=CONTROL_STEP_DT, physics=G1PhysicsCfg()
    )
    sampler: type[AdaptiveResetSampler] = AdaptiveResetSampler
    task: G1TaskCfg = G1TaskCfg()
    step: list[Step | Stage] = [
        Step.PHYSICS,
        Step.EVALUATE,
        Stage(record_transition),
        Step.RESET,
        Step.RENDER,
        Step.OBSERVE,
    ]
    decimation: int = 1
    episode_length_s: float = 10.0
    is_finite_horizon: bool = False
    seed: int | None = None
    log_dir: str | None = None
    compute_final_obs: bool = True

    # -- control step --
    # "graph" replays the step as CUDA graphs. "masked" and "eager" run the same
    # kernels eagerly; the random numbers are the same in all three.
    step_mode: str = "graph"
    ccd_slots_per_world: int = 0
    """Pooled convex collision workspace. Zero keeps MJWarp's native capacity."""

    # -- motion data --
    data: MotionDataCfg = MotionDataCfg()
    reference_joint_names: list[str] = G1_29DOF_ISAACLAB_JOINT_NAMES.copy()
    target_joint_names: list[str] = G1_29DOF_ISAACLAB_JOINT_NAMES.copy()
    reference_body_names: list[str] = G1_29DOF_DATASET_BODY_NAMES.copy()
    mpjpe_metric_body_names: list[str] = G1_TRACKED_BODY_NAMES.copy()
    resolved_data: ResolvedMotionData | None = None
    """The concrete dataset layout. An OUTPUT: never configure this."""

    # -- declared reference interface (the env and the pretrainer read it) --
    command_interface: CommandInterfaceCfg = CommandInterfaceCfg(
        reference=ReferenceChannelCfg(
            anchor_body_name="pelvis",
            joint_names=G1_29DOF_ISAACLAB_JOINT_NAMES.copy(),
            mpjpe_body_names=G1_TRACKED_BODY_NAMES.copy(),
            ee_body_names=G1_EE_BODY_NAMES.copy(),
            keypoint_body_names=G1_KEYPOINT5_BODY_NAMES.copy(),
            selection=ReferenceSelectionPreset(),
        )
    )

    # -- expert macro window (skill-encoder pretraining) --
    expert_macro_state_terms: list[str] | None = [
        "expert_motion_qpos",
        "expert_anchor_pos_b",
        "expert_anchor_ori_b",
    ]
    expert_macro_frame_stride: int = 1
    expert_macro_anchor_mode: str = "robot"
    expert_macro_rollout_anchor_mode: str = "inherit"
    expert_macro_origin: str = "xy"
    expert_macro_heading: str = "twist"
    skill_rollout_anchor: str = "robot"
    expert_macro_anchor_walk_std: float = 0.0
    expert_macro_anchor_walk_max: float = 0.1
    expert_macro_anchor_jitter: float = 0.0
    expert_macro_anchor_jump_prob: float = 0.0
    expert_macro_anchor_jump: float = 0.0
    achieved_ring_capacity: int = 0

    # -- distributed --
    distributed_reference_sampling: bool = False
    data_parallel_world_size: int = 1

    # -- reset and randomization --
    pinned_reset: bool = False
    """Start where ``pinned_ranks`` and ``pinned_start_frame`` say, not where the
    return-based sampler draws."""
    pinned_ranks: list[int] | None = None
    """Env ``i`` plays ``ranks[i % len]``; None plays clip ``i % num_trajectories``."""
    pinned_start_frame: int = 0
    terminations_enabled: bool = True
    """Off: nothing terminates, times out or auto-resets (full-horizon evaluation)."""
    reset_noise: bool = True
    reset_shoulder_guard: bool = False
    """Move deeply adducted upper arms out of the torso at sampled self-contact resets."""
    start_gap: float = 0.0
    """Minimum predicted inter-leg gap in metres for frame-zero resets (MimicNow uses 0.01)."""
    observation_noise: bool = True
    randomize_context: bool = True
    clean_friction: float = 1.0
    state_only_observations: bool = False
    """Compute only the ``state`` group. MBRL reads nothing else."""
    reset_discount: float = 0.99
    reset_uniform_bins: bool = False
    """Use a uniform base over eligible bins before mixing failure and focus shares."""
    reset_fail_share: float = 0.0
    reset_fail_early_share: float = 0.0
    """Fraction of failure resets drawn two bins before failure instead of one."""
    reset_fail_decay: float = 0.999
    """Decay per step with completed episodes, or every step for bin exit statistics."""
    reset_fail_at_bin_exit: bool = False
    """Estimate failure priority from tracking risk at each bin exit and episode end."""
    reset_kinematic_prior: bool = False
    """Install a one-time reference-only kinematic reset prior before graph capture."""
    reset_focus_share: float = 0.0
    """Fraction of resets drawn from failures in a fixed raw-start screen."""
    reset_focus_start: str = "previous"
    """Vote for the bin before failure (previous) or the motion's first bin (first)."""
    reset_risk_path: str | None = None
    reset_focus_file: str | None = None
    """NPZ with packed bank ID, manifest digest and equal trials per screened rank."""
    reset_exclude_names_file: str | None = None
    persist_reset_stats: bool = False
    """Keep the reset sampler's statistics in PPO and MBRL resume checkpoints."""
    reward_kernel_scale: float = 1.0
    """Multiplies the ``std`` of every built-in tracking reward."""
    reward_heading_velocity: bool = False
    """Turn the reference velocities by the robot's heading error before comparing."""

    # -- reference bank storage --
    motion_storage: str | None = None
    """Explicit placement overrides packed recipe flags. None infers from library_*."""
    library_host_mapped: bool = False
    library_managed: bool = False
    library_host_shared: bool = False
    library_shared_file: str | None = None
    library_env_window: int = 0
    """Per-world chunk size for live Warp reads. Zero disables chunking unless windowed."""
    graph_reference_source: str = "library"
    """Accepted for recipe compatibility; reference rows always come from the library."""

    # -- frozen command encoder (fsq and spectral interfaces) --
    skill_encoder_path: str | None = None
    skill_encoder_mode: str = "deterministic"
    skill_encoder_sha256: str | None = None

    def __post_init__(self):
        robot = unitree_g1_29dof_usd_articulation_cfg(UNITREE_G1_29DOF_MIMIC_CFG)
        robot.prim_path = "{ENV_REGEX_NS}/Robot"
        robot.spawn.activate_contact_sensors = False
        robot.spawn.articulation_props = [
            NewtonArticulationCfg(self_collision_enabled=False)
        ]
        robot.spawn.rigid_props = {
            "/.*": [
                PhysxRigidBodyCfg(
                    disable_gravity=False, linear_damping=0.0, angular_damping=0.0
                )
            ]
        }
        self.scene.robot = robot
        self.scene.env_spacing = 0.0
        self.sim.render_interval = self.decimation
        self.data.reference_prefetch_mode = "next"

    def play_mode(self) -> None:
        """At most 50 worlds, without observation noise."""
        self.scene.num_envs = min(self.scene.num_envs, 50)
        self.observation_noise = False

    @property
    def self_collision_enabled(self) -> bool:
        """Expose the Newton articulation setting to scalar launcher overrides."""
        (articulation,) = self.scene.robot.spawn.articulation_props
        return articulation.self_collision_enabled

    @self_collision_enabled.setter
    def self_collision_enabled(self, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise ValueError("self_collision_enabled must be a boolean")
        (articulation,) = self.scene.robot.spawn.articulation_props
        articulation.self_collision_enabled = enabled

    def bind(self, env):
        from ...interface import G1Interface

        if self.ccd_slots_per_world:
            # Newton exposes the contact capacity but not MJWarp's independent
            # convex scratch size. MJWarp allocates scratch at step capture.
            backend = env.sim.backend_manager.backend
            data = backend.solver.mjw_data
            if not any(
                isinstance(m.cfg, MJWarpOverflowMonitorCfg) and m.cfg.action == "raise"
                for m in backend.monitors
            ):
                raise RuntimeError("Compact CCD workspace requires an overflow monitor")
            data.naccdmax = self.ccd_slots_per_world * data.nworld
        return G1Interface(env)

    @property
    def max_episode_length(self) -> int:
        """Control steps until a time-out."""
        step_dt = float(self.sim.dt) * int(self.decimation)
        # The tolerance keeps 10 s / 0.02 s at 500 despite float division.
        return int(-(-(float(self.episode_length_s) / step_dt - 1e-6) // 1))

    def resolve(self) -> None:
        """Derive every override-dependent field; called by the env constructor.

        Fails on a bad data source, a setting the fixed protocol does not accept
        or a skill encoder that differs from the pinned weights.
        """
        resolve_presets(self)
        coerce_declared_types(self)
        if self.motion_storage is not None:
            if self.library_managed:
                raise ValueError(
                    "Explicit motion_storage conflicts with library_managed"
                )
            self.library_host_mapped, self.library_env_window = storage_options(
                self.motion_storage,
                self.library_env_window if self.motion_storage == "windowed" else 0,
            )
        if self.step_mode not in STEP_MODES:
            raise ValueError(f"step_mode must be one of {STEP_MODES}.")
        # The frozen encoder runs in eager Torch, outside CUDA graphs.
        self.capture = (
            self.capture and self.step_mode == "graph" and not self.skill_encoder_path
        )
        if self.distributed_reference_sampling:
            import torch.distributed as dist

            if not dist.is_initialized():
                raise ValueError(
                    "distributed_reference_sampling requires an initialized process group"
                )
            self.capture = self.capture and dist.get_backend() == "nccl"
        self.sim.render_interval = int(self.decimation)
        self.resolved_data = self.data.resolve(
            sim_dt=float(self.sim.dt),
            decimation=int(self.decimation),
            joint_names=list(self.reference_joint_names),
            canonical_joint_names=list(self.target_joint_names),
        )
        interface = self.command_interface
        interface.reference.joint_names = list(self.target_joint_names)
        interface.reference.mpjpe_body_names = list(self.mpjpe_metric_body_names)
        interface.resolve()
        self._check_protocol()
        if self.ccd_slots_per_world:
            physics = self.sim.physics
            if not any(
                isinstance(m, MJWarpOverflowMonitorCfg) and m.action == "raise"
                for m in physics.monitors
            ):
                physics.monitors.append(MJWarpOverflowMonitorCfg(action="raise"))
        command_dim = (
            self._bind_skill_encoder() if self.skill_encoder_path else GOAL_DIM
        )
        groups = self.task.observations
        if self.state_only_observations:
            groups.policy = groups.critic = None
        for group, prefix in (
            (groups.policy, PROPRIO_HISTORY_DIM),
            (groups.critic, CRITIC_FEATURE_DIM),
        ):
            if group is not None:
                group.features.params["width"] = prefix + command_dim
        self.task.events.history.params.update(
            reset_noise=self.reset_noise,
            reset_shoulder_guard=self.reset_shoulder_guard,
            observation_noise=self.observation_noise,
        )
        self.task.events.reference.params.update(
            randomize_context=self.randomize_context,
            clean_friction=self.clean_friction,
        )
        if self.reward_heading_velocity:
            self.task.quantities.tracking_errors.params["heading_velocity"] = True
        rewards = self.task.rewards
        spec = self.task.to_task_cfg()
        for name, reward in spec.rewards.items():
            if reward is None:
                continue
            if (
                self.reward_kernel_scale != 1.0
                and rewards._is_builtin(name)
                and "std" in reward.params
            ):
                reward.params["scale"] = self.reward_kernel_scale
        for term in spec.terminations.values():
            if term is None:
                continue
            if not self.terminations_enabled and "enabled" in term.params:
                term.params["enabled"] = False
        if self.task.terminations.time_out is not None:
            self.task.terminations.time_out.params["limit"] = self.max_episode_length

    def _check_protocol(self) -> None:
        physics: Any = self.sim.physics
        if not isinstance(physics, NewtonCfg):
            raise ValueError(
                "imitation-g1-v1 requires the Newton/MJWarp physics protocol."
            )
        if abs(self.sim.dt - CONTROL_STEP_DT) > 1e-9 or self.decimation != 1:
            raise ValueError("imitation-g1-v1 requires sim.dt=0.02 and decimation=1.")
        expected = g1_physics()
        if (
            type(self.ccd_slots_per_world) is not int
            or not 0 <= self.ccd_slots_per_world <= expected.solver_cfg.nconmax
            or (self.ccd_slots_per_world and not self.self_collision_enabled)
        ):
            raise ValueError(
                "ccd_slots_per_world must be 0 or a positive integer up to nconmax "
                "with self-collision enabled."
            )
        if physics.num_substeps != expected.num_substeps:
            raise ValueError("imitation-g1-v1 requires four Newton physics substeps.")
        for name in ("njmax", "nconmax", "cone", "integrator", "use_mujoco_contacts"):
            actual = getattr(physics.solver_cfg, name)
            required = getattr(expected.solver_cfg, name)
            if actual != required:
                raise ValueError(
                    f"imitation-g1-v1 requires solver {name}={required!r}, got {actual!r}."
                )
        if self.reset_shoulder_guard and not self.self_collision_enabled:
            raise ValueError("reset_shoulder_guard requires physical self-collision.")
        if not math.isfinite(self.start_gap) or not 0.0 <= self.start_gap <= 0.1:
            raise ValueError(
                "start_gap must be within the fitted range [0, 0.1] metres."
            )
        if not 0.0 <= self.reset_fail_share < 1.0:
            raise ValueError("reset_fail_share must lie in [0, 1).")
        if not 0.0 <= self.reset_fail_early_share <= 1.0:
            raise ValueError("reset_fail_early_share must lie in [0, 1].")
        if self.reset_fail_early_share and not self.reset_fail_share:
            raise ValueError("reset_fail_early_share requires reset_fail_share > 0.")
        if self.reset_fail_at_bin_exit:
            if not self.reset_fail_share:
                raise ValueError(
                    "reset_fail_at_bin_exit requires reset_fail_share > 0."
                )
            for name in ("reference_finished", "tracking_failed"):
                term = getattr(self.task.terminations, name)
                if (
                    not self.terminations_enabled
                    or term is None
                    or not term.params["enabled"]
                ):
                    raise ValueError(f"reset_fail_at_bin_exit requires {name} enabled.")
        if not 0.0 < self.reset_fail_decay <= 1.0:
            raise ValueError("reset_fail_decay must lie in (0, 1].")
        if self.reset_kinematic_prior and (
            self.pinned_reset
            or bool(self.reset_focus_file)
            or not self.reset_uniform_bins
        ):
            raise ValueError(
                "reset_kinematic_prior requires reset_uniform_bins=True without pinned_reset or reset_focus_file."
            )
        if not 0.0 <= self.reset_focus_share < 1.0:
            raise ValueError("reset_focus_share must lie in [0, 1).")
        if self.reset_focus_start not in ("previous", "first"):
            raise ValueError("reset_focus_start must be 'previous' or 'first'.")
        if self.reset_risk_path and (
            self.pinned_reset
            or not self.reset_kinematic_prior
            or not self.reset_fail_at_bin_exit
            or not self.reset_noise
            or not self.self_collision_enabled
            or self.start_gap != 0.01
            or self.reset_exclude_names_file
        ):
            raise ValueError(
                "reset_risk_path requires randomized physical G1 training with the 1 cm gap and bin-exit sampler."
            )
        if bool(self.reset_focus_file) != (self.reset_focus_share > 0):
            raise ValueError(
                "Set reset_focus_file and a positive reset_focus_share together."
            )
        if self.reset_focus_file and (
            not self.data.reference_arrays_dir
            or self.data.clips is not None
            or self.data.takes is not None
        ):
            raise ValueError(
                "reset_focus_file requires a full packed bank in its original order."
            )
        if not self.reward_kernel_scale > 0.0:
            raise ValueError("reward_kernel_scale must be positive.")
        if self.graph_reference_source not in ("arrays", "library"):
            raise ValueError("graph_reference_source must be 'arrays' or 'library'.")
        if self.pinned_reset:
            for active, name in (
                (self.reset_shoulder_guard, "reset_shoulder_guard"),
                (self.reset_uniform_bins, "reset_uniform_bins"),
                (self.reset_fail_share > 0.0, "reset_fail_share"),
                (self.reset_kinematic_prior, "reset_kinematic_prior"),
                (bool(self.reset_focus_file), "reset_focus_file"),
                (bool(self.reset_exclude_names_file), "reset_exclude_names_file"),
                (self.reward_kernel_scale != 1.0, "reward_kernel_scale"),
                (self.reward_heading_velocity, "reward_heading_velocity"),
                (self.persist_reset_stats, "persist_reset_stats"),
            ):
                if active:
                    raise ValueError(
                        f"A pinned_reset readout samples no resets and scores the "
                        f"task's own kernels; leave {name} at its default."
                    )

    def _bind_skill_encoder(self) -> int:
        """Pin the frozen encoder's weights hash; refuse a mismatched pin."""
        import torch

        from imitationlab.envs.isaaclab.task_model.g1_task import FrozenSkillEncoder

        skill = FrozenSkillEncoder(
            self.skill_encoder_path,
            torch.device("cpu"),
            latent_mode=self.skill_encoder_mode,
        )
        if (
            self.skill_encoder_sha256
            and self.skill_encoder_sha256 != skill.weights_sha256
        ):
            raise ValueError(
                "The skill encoder SHA-256 does not match the pinned weights."
            )
        self.skill_encoder_sha256 = skill.weights_sha256
        return int(skill.command_dim)
