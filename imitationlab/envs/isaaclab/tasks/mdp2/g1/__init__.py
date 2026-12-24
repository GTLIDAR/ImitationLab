"""``imitation-g1-v1``: G1 full-body tracking on Isaac Lab's native MDP2 runtime.

MDP design reimplemented from zita-ch/supermimic_vibed 0525a23 (MIT). The
post-action state is scored at frame ``f + 1``; the histories then advance once,
the terminal observations are taken, and only then do ended worlds reset.

``bank`` and ``macro_sampler`` are read without a simulator, so importing this
package must not import Isaac Lab, Newton or Warp. ``G1TrackingEnv`` and
``ImitationG1EnvCfg`` are therefore built on first access, and every such import
below is local to the method that needs it.

The control step is an MDP2 ``TaskCfg`` whose terms launch the Warp kernels of
``warp_terms``. The env owns the buffers: clip rank, start frame, histories,
context and counters.
"""

from __future__ import annotations

import functools
from typing import Any

import torch

__all__ = ["G1TrackingEnv", "ImitationG1EnvCfg", "build_cfg", "make_imitation_g1_v1"]

#: Above this many bank rows the reference bodies are computed by forward
#: kinematics instead of being held in a 252-float-per-row device table.
MAX_BODY_TABLE_ROWS = 50_000

_TERMINATIONS = ("time_out", "reference_finished", "tracking_failed")
_STATE_GROUP = "state"


class _G1TrackingMixin:
    """The G1 MDP on ``TrackingEnv``; see the module docstring."""

    terminal_env_group = _STATE_GROUP

    def __init__(self, cfg, render_mode=None, **kwargs):
        cfg.resolve()
        self._g1_seed = 0
        self.g1_skill = self._g1_load_skill(cfg)
        self._g1_task_cfg = None
        super().__init__(cfg, render_mode=render_mode, **kwargs)
        self._g1_seed = int(self._seed)
        self._g1_setup()

    # -- construction ----------------------------------------------------------

    @staticmethod
    def _g1_load_skill(cfg):
        if not cfg.skill_encoder_path:
            return None
        from imitationlab.envs.isaaclab.task_model.g1_task import FrozenSkillEncoder

        skill = FrozenSkillEncoder(
            cfg.skill_encoder_path,
            torch.device(cfg.sim.device),
            latent_mode=cfg.skill_encoder_mode,
        )
        if cfg.skill_encoder_sha256 not in (None, "", skill.weights_sha256):
            raise ValueError(
                "The skill encoder SHA-256 does not match the pinned weights."
            )
        return skill

    def _build(self, task, previous=None):
        self._g1_task_cfg = self._g1_make_task()
        return super()._build(self._g1_task_cfg, previous)

    def _bind(self):
        # The base class reads the task from the config; the config stays
        # serializable because the task holds bound methods only here.
        self.cfg.task = self._g1_task_cfg
        try:
            super()._bind()
        finally:
            self.cfg.task = None

    def _g1_make_task(self):
        from isaaclab_experimental import mdp2

        robot = mdp2.Entity("robot")
        written = {
            "pose": robot.root_link_pose_w,
            "com_vel": robot.root_com_vel_w,
            "q": robot.joint_pos,
            "qd": robot.joint_vel,
            "target": robot.joint_pos_target,
        }
        cursor = {"frame": mdp2.quantities.frame}

        def termination(fn, **kwargs):
            return mdp2.Termination(mdp2.Term(torch=fn), inputs=cursor, **kwargs)

        def group(**terms):
            return mdp2.ObservationGroup(
                {
                    name: mdp2.Observation(mdp2.Term(torch=fn, shape=("worlds", width)))
                    for name, (fn, width) in terms.items()
                },
                concatenate=False,
            )

        observations = {
            _STATE_GROUP: group(
                root_state=(self._g1_obs_root_state, 130),
                joint_state=(
                    functools.partial(self._g1_obs_state, "joint_state"),
                    580,
                ),
                last_action=(
                    functools.partial(self._g1_obs_state, "last_action"),
                    290,
                ),
                reference_cursor=(
                    functools.partial(self._g1_obs_state, "reference_cursor"),
                    3,
                ),
                sim_context=(functools.partial(self._g1_obs_state, "sim_context"), 33),
                push_flag=(functools.partial(self._g1_obs_state, "push_flag"), 1),
                proprio_history=(
                    functools.partial(self._g1_obs_state, "proprio_history"),
                    990,
                ),
            )
        }
        if not self.cfg.state_only_observations:
            skill = self.g1_skill
            command = 730 if skill is None else int(skill.command_dim)
            observations["policy"] = group(
                features=(self._g1_obs_policy, 990 + command)
            )
            observations["critic"] = group(
                features=(self._g1_obs_critic, 184 + command)
            )

        return mdp2.TaskCfg(
            quantities={
                "frame": mdp2.Quantity(
                    mdp2.Term(torch=self._g1_prepare_score, shape=("worlds",))
                )
            },
            actions={
                "joint_pos": mdp2.Action(
                    mdp2.Term(torch=self._g1_action_term, shape=("worlds", 29)),
                    outputs={"target": robot.joint_pos_target},
                )
            },
            events={
                "reference": mdp2.Event(
                    mdp2.Term(
                        torch=mdp2.Implementation(
                            self._g1_reset_event, update=self._g1_post_score
                        )
                    ),
                    outputs=written,
                )
            },
            rewards={
                "replica": mdp2.Reward(
                    mdp2.Term(torch=self._g1_reward_term), inputs=cursor
                )
            },
            terminations={
                "time_out": termination(self._g1_term_time_out, time_out=True),
                "reference_finished": termination(
                    self._g1_term_finished, time_out=True
                ),
                "tracking_failed": termination(self._g1_term_failed),
            },
            observations=observations,
        )

    def _g1_setup(self):
        """Bank, buffers, task model, sampler and startup randomization."""
        import warp as wp

        from imitationlab.envs.isaaclab.assets.unitree_g1.config import (
            UNITREE_G1_29DOF_MIMIC_ACTION_SCALE,
        )
        from imitationlab.envs.isaaclab.contracts.g1_reset_sampling import (
            G1ResetSampler,
        )
        from imitationlab.envs.isaaclab.contracts.training_log import (
            REQUIRED_ENV_LOG_ENTRIES,
        )
        from imitationlab.envs.isaaclab.task_model.g1_kinematics import (
            G1_ISAACLAB_JOINT_NAMES,
            G1_TRACKED_BODY_NAMES,
        )
        from imitationlab.envs.isaaclab.task_model.g1_task import (
            G1LatentTrackingTask,
            G1TrackingTask,
        )
        from imitationlab.envs.isaaclab.tasks.mdp2.g1 import warp_terms
        from imitationlab.envs.isaaclab.tasks.mdp2.g1.bank import (
            load_g1_reference_library,
            resolve_excluded_ranks,
        )

        cfg = self.cfg
        n, device = self.num_envs, self.device
        robot = self.scene["robot"]
        ids, _ = robot.find_joints(list(G1_ISAACLAB_JOINT_NAMES), preserve_order=True)
        bodies, _ = robot.find_bodies(list(G1_TRACKED_BODY_NAMES), preserve_order=True)
        self._g1_joint_ids = torch.tensor(ids, device=device, dtype=torch.long)
        self._g1_body_ids = torch.tensor(bodies, device=device, dtype=torch.long)
        self.g1_default_q = robot.data.default_joint_pos.torch[
            0, self._g1_joint_ids
        ].clone()
        self.g1_action_scale = self.g1_default_q.new_tensor(
            [
                _match(UNITREE_G1_29DOF_MIMIC_ACTION_SCALE, name)
                for name in G1_ISAACLAB_JOINT_NAMES
            ]
        )
        self.control_substeps = int(cfg.sim.physics.num_substeps) * int(cfg.decimation)
        self.required_log_entries = REQUIRED_ENV_LOG_ENTRIES

        data = cfg.data
        arrays = data.reference_arrays_dir
        if arrays is None and data.manifest is None:
            raise ValueError(
                "Set env.data.manifest or env.data.reference_arrays_dir to the "
                "reference clips."
            )
        bank = load_g1_reference_library(
            manifest=None if arrays is not None else data.manifest,
            reference_arrays_dir=arrays,
            clips=data.clips,
            takes=data.takes,
            persist_id=data.persist_id if arrays is not None else None,
            device=device,
            num_envs=n,
            library_host_mapped=cfg.library_host_mapped,
            library_managed=cfg.library_managed,
            library_host_shared=cfg.library_host_shared,
            library_shared_file=cfg.library_shared_file or "",
        )
        self.g1_library = bank.library
        self._g1_motion_names = tuple(bank.motion_names)

        def zeros(*shape, dtype=torch.float32):
            return torch.zeros(shape, device=device, dtype=dtype)

        self.g1_context = zeros(n, 33)
        self.g1_states = zeros(n, 10, 71)
        self.g1_actions = zeros(n, 10, 29)
        self.g1_proprio = zeros(n, 10, 99)
        self._g1_state = zeros(n, 71)
        self._g1_action = zeros(n, 29)
        self._g1_previous_action = zeros(n, 29)
        self._g1_rank = zeros(n)
        self._g1_start = zeros(n)
        self._g1_frame = zeros(n)
        self._g1_pinned_rank = zeros(n)
        self._g1_pinned_start = zeros(n)
        # Own step count: MDP2 advances ``episode_length`` in a generated kernel
        # that runs after the Torch quantities of the same step.
        self._g1_episode_step = zeros(n, dtype=torch.int32)
        self._g1_noise_counter = zeros(n, dtype=torch.int32)
        self._g1_reset_counter = zeros(n, dtype=torch.int32)
        self._g1_env_index = torch.arange(n, device=device)
        self._g1_failed = zeros(n, dtype=torch.bool)
        self._g1_root_lin = zeros(n, 3)
        self._g1_root_ang = zeros(n, 3)
        self._g1_body_lin = zeros(n, robot.num_bodies, 3)
        self._g1_body_ang = zeros(n, robot.num_bodies, 3)
        self._g1_reward_parts = zeros(n, len(warp_terms.REWARD_NAMES))
        self._g1_reward = zeros(n)
        self._g1_metrics = zeros(n, len(warp_terms.METRIC_NAMES))
        self._g1_episode_metrics = zeros(n, len(warp_terms.METRIC_NAMES))
        self._g1_episode_steps = zeros(n)
        self._g1_log_metrics = zeros(len(warp_terms.METRIC_NAMES))
        self._g1_log_parts = zeros(len(warp_terms.REWARD_NAMES))
        self._g1_ewma_sum = zeros(2)
        self._g1_ewma_weight = zeros()
        self._g1_last_terms = zeros(n, len(_TERMINATIONS), dtype=torch.bool)
        window = getattr(
            cfg.command_interface.reference, "transition_metric_window_steps", 200
        )
        self._g1_ewma_decay = 1.0 - 1.0 / float(window)
        self._g1_state_obs = {
            "root_state": zeros(n, 130),
            "joint_state": zeros(n, 580),
            "last_action": zeros(n, 290),
            "reference_cursor": zeros(n, 3),
            "sim_context": zeros(n, 33),
            "push_flag": zeros(n, 1),
            "proprio_history": zeros(n, 990),
        }
        if not cfg.state_only_observations:
            command = 730 if self.g1_skill is None else int(self.g1_skill.command_dim)
            self._g1_policy = zeros(n, 990 + command)
            self._g1_critic = zeros(n, 184 + command)

        # The task model reads the library, default pose and reward settings.
        task_type = G1TrackingTask if self.g1_skill is None else G1LatentTrackingTask
        self.g1_task = task_type(self, torch.device(device))
        self.g1_mdp = self.g1_task.mdp
        self._g1_length = self.g1_library.length.to(device=device, dtype=torch.long)

        large = (
            cfg.library_host_mapped
            or cfg.library_managed
            or int(cfg.library_env_window or 0) > 0
            or self.g1_library.num_rows > MAX_BODY_TABLE_ROWS
        )
        self._g1_ref = warp_terms.make_reference(self.g1_library, body_table=not large)

        self.g1_reset_sampler = G1ResetSampler(
            self._g1_length,
            num_envs=n,
            discount=cfg.reset_discount,
            fail_share=cfg.reset_fail_share,
            soft_mode=cfg.reset_soft_mode,
        )
        excluded = resolve_excluded_ranks(
            self._g1_motion_names, cfg.reset_exclude_names_file or ""
        )
        if excluded:
            self.g1_reset_sampler.exclude(torch.tensor(excluded, device=device))
        self._g1_explicit = None
        self._g1_pinned = bool(cfg.pinned_reset)
        self._g1_write_pinned(cfg.pinned_ranks, cfg.pinned_start_frame)

        self._g1_randomize_startup()

        def field(name):
            return self.scene_data.data("robot", name)

        limits = robot.data.joint_pos_limits.torch[0, self._g1_joint_ids]
        self._g1_w = {
            "root_pose": field("root_link_pose_w").warp,
            "root_com_vel": field("root_com_vel_w").warp,
            "body_pose": field("body_link_pose_w").warp,
            "body_com_vel": field("body_com_vel_w").warp,
            "joint_pos": field("joint_pos").warp,
            "joint_vel": field("joint_vel").warp,
            "joint_target": field("joint_pos_target").warp,
            "com_pos_b": robot.data.body_com_pos_b.warp,
            "origins": self.scene_data.data("scene", "env_origins").warp,
            "joint_ids": wp.from_torch(self._g1_joint_ids.int(), dtype=wp.int32),
            "body_ids": wp.from_torch(self._g1_body_ids.int(), dtype=wp.int32),
            "default_q": wp.from_torch(self.g1_default_q, dtype=wp.float32),
            "scale": wp.from_torch(self.g1_action_scale, dtype=wp.float32),
            "noise_width": wp.from_torch(self.g1_mdp.noise_width, dtype=wp.float32),
            "lower": wp.from_torch(limits[:, 0].contiguous(), dtype=wp.float32),
            "upper": wp.from_torch(limits[:, 1].contiguous(), dtype=wp.float32),
            "soft_lower": wp.from_torch(
                self.g1_mdp.soft_lo.contiguous(), dtype=wp.float32
            ),
            "soft_upper": wp.from_torch(
                self.g1_mdp.soft_hi.contiguous(), dtype=wp.float32
            ),
        }

    def _g1_randomize_startup(self):
        """One friction and torso COM offset per environment, fixed afterwards."""
        import warp as wp
        from newton import ModelFlags

        cfg = self.cfg
        robot = self.scene["robot"]
        ground_mu = 0.3
        if cfg.randomize_context:
            self.g1_context[:, 0].uniform_(0.3, 1.2)
            width = self.g1_context.new_tensor([0.025, 0.05, 0.05])
            self.g1_context[:, 30:33] = (
                2 * torch.rand(self.num_envs, 3, device=self.device) - 1
            ) * width
        else:
            ground_mu = float(cfg.clean_friction)
            self.g1_context[:, 0] = ground_mu
        torso_id = robot.find_bodies("torso_link")[0][0]
        com = robot.data.body_com_pos_b.torch[:, torso_id].clone()
        robot.set_coms_index(
            coms=(com + self.g1_context[:, 30:33]).unsqueeze(1), body_ids=[torso_id]
        )
        manager = self.sim.backend_manager
        model = manager.backend.model
        mu = robot._root_view.get_attribute("shape_material_mu", model)[:, 0]
        wp.to_torch(mu)[:] = self.g1_context[:, :1]
        # MuJoCo combines friction with max(), so the ground is the range floor.
        shape_body = wp.to_torch(model.shape_body)
        wp.to_torch(model.shape_material_mu)[shape_body < 0] = ground_mu
        manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
        self.sim.forward()

    # -- kernels ---------------------------------------------------------------

    def _g1_launch(self, kernel, inputs, dim=None):
        import warp as wp

        wp.launch(
            kernel,
            dim=self.num_envs if dim is None else dim,
            inputs=inputs,
            device=self.device,
        )

    @staticmethod
    def _g1_wp(tensor, dtype=None):
        import warp as wp

        return wp.from_torch(tensor, dtype=wp.float32 if dtype is None else dtype)

    def _g1_update_cursor(self):
        rank = self._g1_rank.long()
        frame = self._g1_start.int() + self._g1_episode_step
        self._g1_frame.copy_(torch.minimum(frame, self._g1_length[rank] - 1))

    def _g1_update_state(self):
        import warp as wp

        from imitationlab.envs.isaaclab.tasks.mdp2.g1 import warp_terms

        w, v = self._g1_w, self._g1_wp
        lin, ang = v(self._g1_root_lin, wp.vec3), v(self._g1_root_ang, wp.vec3)
        self._g1_launch(
            warp_terms.g1_root_link_velocity_kernel,
            [w["root_pose"], w["root_com_vel"], w["com_pos_b"], lin, ang],
        )
        self._g1_launch(
            warp_terms.g1_extract_live_state_kernel,
            [
                w["root_pose"],
                lin,
                ang,
                w["joint_pos"],
                w["joint_vel"],
                w["origins"],
                w["joint_ids"],
                v(self._g1_state),
            ],
        )

    def _g1_update_body_velocity(self):
        import warp as wp

        from imitationlab.envs.isaaclab.tasks.mdp2.g1 import warp_terms

        w, v = self._g1_w, self._g1_wp
        self._g1_launch(
            warp_terms.g1_body_link_velocity_kernel,
            [
                w["body_pose"],
                w["body_com_vel"],
                w["com_pos_b"],
                v(self._g1_body_lin, wp.vec3),
                v(self._g1_body_ang, wp.vec3),
            ],
            dim=(self.num_envs, self._g1_body_lin.shape[1]),
        )

    # -- MDP2 terms ------------------------------------------------------------

    def _g1_action_term(self, action, target, mask=None):
        self._g1_action.copy_(action)
        self._g1_write_target()

    def _g1_write_target(self):
        from imitationlab.envs.isaaclab.tasks.mdp2.g1 import warp_terms

        w, v = self._g1_w, self._g1_wp
        self._g1_launch(
            warp_terms.g1_action_target_kernel,
            [
                v(self._g1_action),
                w["joint_ids"],
                w["default_q"],
                v(self.g1_context[:, 1:30]),
                w["scale"],
                w["joint_target"],
            ],
        )

    def _g1_prepare_score(self):
        """Count the step, then read the state and cursor that every score uses."""
        self._g1_episode_step += 1
        return self._g1_read_scoring_inputs()

    def _g1_read_scoring_inputs(self):
        self._g1_update_state()
        self._g1_update_cursor()
        return self._g1_frame

    def _g1_term_time_out(self, frame):
        over = self._g1_episode_step >= self.max_episode_length
        return over & self.cfg.terminations_enabled

    def _g1_term_finished(self, frame):
        last = self._g1_length[self._g1_rank.long()] - 1
        return (frame.long() >= last) & self.cfg.terminations_enabled

    def _g1_term_failed(self, frame):
        import warp as wp

        from imitationlab.envs.isaaclab.tasks.mdp2.g1 import warp_terms

        v, ref = self._g1_wp, self._g1_ref
        self._g1_launch(
            warp_terms.g1_tracking_failed_kernel,
            [
                v(self._g1_state),
                v(self._g1_rank),
                v(self._g1_frame),
                ref.states,
                ref.start,
                ref.length,
                v(self._g1_failed, wp.bool),
            ],
        )
        return self._g1_failed & self.cfg.terminations_enabled

    def _g1_reward_term(self, frame):
        import warp as wp

        from imitationlab.envs.isaaclab.tasks.mdp2.g1 import warp_terms

        w, v = self._g1_w, self._g1_wp
        self._g1_update_body_velocity()
        self._g1_launch(
            warp_terms.g1_reward_and_metrics_kernel,
            [
                v(self._g1_state),
                v(self._g1_action),
                v(self._g1_rank),
                v(self._g1_frame),
                self._g1_ref,
                w["body_pose"],
                v(self._g1_body_lin, wp.vec3),
                v(self._g1_body_ang, wp.vec3),
                w["origins"],
                w["body_ids"],
                w["soft_lower"],
                w["soft_upper"],
                float(self.cfg.reward_kernel_scale),
                bool(self.cfg.reward_heading_velocity),
                v(self._g1_previous_action),
                v(self._g1_reward_parts),
                v(self._g1_reward),
                v(self._g1_metrics),
            ],
        )
        return self._g1_reward

    def _g1_post_score(self):
        """Advance the histories: after scoring, before final observations."""
        import warp as wp

        from imitationlab.envs.isaaclab.tasks.mdp2.g1 import warp_terms

        w, v = self._g1_w, self._g1_wp
        self._g1_noise_counter += 1
        self._g1_launch(
            warp_terms.g1_proprio_and_shift_rings_kernel,
            [
                v(self._g1_state),
                v(self._g1_action),
                v(self.g1_context),
                v(self._g1_rank),
                v(self._g1_frame),
                self._g1_ref,
                w["default_q"],
                w["noise_width"],
                bool(self.cfg.observation_noise),
                wp.uint64(self._g1_seed),
                v(self._g1_noise_counter, wp.int32),
                v(self.g1_states),
                v(self.g1_actions),
                v(self.g1_proprio),
            ],
        )

    def _g1_draw_starts(self, mask):
        """Ranks, start frames and return bins of the episodes starting now."""
        from imitationlab.envs.isaaclab.envs.graph_step import counter_rng

        sampler = self.g1_reset_sampler
        if self._g1_explicit is not None:
            ranks, frames = self._g1_explicit
        elif self._g1_pinned:
            ranks = self._g1_pinned_rank.long()
            frames = self._g1_pinned_start.long()
        else:

            def draw(stream, dtype):
                return counter_rng.uniform(
                    self._g1_seed,
                    stream,
                    self._g1_env_index,
                    self._g1_reset_counter,
                    width=1,
                    dtype=dtype,
                )[:, 0]

            return sampler.sample_masked(
                draw(counter_rng.STREAM_RESET_BIN, torch.float64),
                draw(counter_rng.STREAM_RESET_FRAME, torch.float32),
                mask.any(),
            )
        return ranks, frames, sampler.bin_ids(ranks, frames)

    def _g1_reset_event(self, mask, pose, com_vel, q, qd, target):
        import warp as wp

        from imitationlab.envs.isaaclab.tasks.mdp2.g1 import warp_terms

        w, v = self._g1_w, self._g1_wp
        sampler = self.g1_reset_sampler
        sampler.end_episodes_masked(mask, self.transition.terminated.torch)
        ranks, frames, bins = self._g1_draw_starts(mask)
        self._g1_rank.copy_(torch.where(mask, ranks.float(), self._g1_rank))
        self._g1_start.copy_(torch.where(mask, frames.float(), self._g1_start))
        sampler.begin_episodes_masked(mask, ranks, frames, bins)
        self._g1_launch(
            warp_terms.g1_masked_reset_kernel,
            [
                v(mask, wp.bool),
                v(self._g1_rank),
                v(self._g1_start),
                self._g1_ref,
                w["default_q"],
                w["noise_width"],
                w["lower"],
                w["upper"],
                w["joint_ids"],
                w["origins"],
                w["com_pos_b"],
                bool(self.cfg.reset_noise),
                bool(self.cfg.randomize_context),
                bool(self.cfg.observation_noise),
                wp.uint64(self._g1_seed),
                v(self._g1_reset_counter, wp.int32),
                v(self.g1_context),
                w["root_pose"],
                w["root_com_vel"],
                w["joint_pos"],
                w["joint_vel"],
                w["joint_target"],
                v(self.g1_states),
                v(self.g1_actions),
                v(self.g1_proprio),
                v(self._g1_previous_action),
            ],
        )
        self._g1_episode_step.masked_fill_(mask, 0)
        self._g1_action.masked_fill_(mask[:, None], 0.0)
        self._g1_episode_metrics.masked_fill_(mask[:, None], 0.0)
        self._g1_episode_steps.masked_fill_(mask, 0.0)

    def _after_evaluate(self):
        """Return accounting and logs, before the ended worlds reset."""
        super()._after_evaluate()
        transition = self.transition
        done = transition.done.torch
        order = [self._termination_names.index(name) for name in _TERMINATIONS]
        flags = transition.termination_terms.torch
        for column, source in enumerate(order):
            self._g1_last_terms[:, column].copy_(flags[:, source])
        self.g1_reset_sampler.accumulate(transition.rewards.torch)

        self._g1_log_parts.copy_(self._g1_reward_parts.mean(0))
        self._g1_episode_metrics.add_(self._g1_metrics)
        self._g1_episode_steps.add_(1.0)
        count = done.sum()
        means = (
            self._g1_episode_metrics / self._g1_episode_steps.clamp_min(1.0)[:, None]
        )
        ended = torch.where(done[:, None], means, 0.0).sum(0) / count.clamp_min(1)
        self._g1_log_metrics.copy_(torch.where(count > 0, ended, self._g1_log_metrics))
        active = ~done
        decay = self._g1_ewma_decay
        self._g1_ewma_sum.mul_(decay).add_(
            torch.where(active[:, None], self._g1_metrics[:, :2], 0.0).sum(0)
        )
        self._g1_ewma_weight.mul_(decay).add_(active.sum())

    # -- observations ----------------------------------------------------------

    def _g1_obs_root_state(self):
        """Fill every ``state`` buffer; the other ``state`` terms follow and read them."""
        import warp as wp

        from imitationlab.envs.isaaclab.tasks.mdp2.g1 import warp_terms

        v = self._g1_wp
        self._g1_update_cursor()
        self._g1_launch(
            warp_terms.g1_state_obs_kernel,
            [
                v(self.g1_states),
                v(self.g1_actions),
                v(self.g1_proprio),
                v(self._g1_rank),
                v(self._g1_frame),
                v(self._g1_episode_step, wp.int32),
                v(self.g1_context),
                *(v(buffer, wp.float32) for buffer in self._g1_state_obs.values()),
            ],
            dim=(self.num_envs, 10),
        )
        return self._g1_state_obs["root_state"]

    def _g1_obs_state(self, name):
        return self._g1_state_obs[name]

    def _g1_command(self):
        return self.g1_task.goal(
            self._g1_state, self._g1_rank.long(), self._g1_frame.long()
        ).float()

    def _g1_obs_policy(self):
        from imitationlab.envs.isaaclab.tasks.mdp2.g1 import warp_terms

        v = self._g1_wp
        self._g1_update_cursor()
        if self.g1_skill is None:
            self._g1_launch(
                warp_terms.g1_policy_explicit_kernel,
                [
                    v(self.g1_proprio),
                    v(self._g1_rank),
                    v(self._g1_frame),
                    self._g1_ref,
                    v(self._g1_policy),
                ],
                dim=(self.num_envs, 10),
            )
        else:
            self._g1_update_state()
            self._g1_launch(
                warp_terms.g1_policy_latent_kernel,
                [
                    v(self.g1_proprio),
                    v(self._g1_command().contiguous()),
                    v(self._g1_policy),
                ],
                dim=self._g1_policy.shape,
            )
        return self._g1_policy

    def _g1_obs_critic(self):
        from imitationlab.envs.isaaclab.tasks.mdp2.g1 import warp_terms

        v = self._g1_wp
        self._g1_update_cursor()
        self._g1_update_state()
        head = [
            v(self._g1_state),
            v(self.g1_context),
            v(self._g1_rank),
            v(self._g1_frame),
            self._g1_ref,
            self._g1_ref.chain,
        ]
        if self.g1_skill is None:
            self._g1_launch(
                warp_terms.g1_critic_explicit_kernel,
                [*head, v(self._g1_critic)],
                dim=(self.num_envs, 10),
            )
        else:
            self._g1_launch(
                warp_terms.g1_critic_latent_kernel,
                [*head, v(self._g1_command().contiguous()), v(self._g1_critic)],
            )
        return self._g1_critic

    # -- lifecycle -------------------------------------------------------------

    def _g1_drop_graphs(self):
        """Capture again at the next step: a graph holds its seed and branches."""
        self._runs = self._step_graph = None
        self.num_graphs = 0

    def reset(self, seed=None, options=None):
        if seed is not None:
            from isaaclab.utils.seed import configure_seed

            seed = configure_seed(seed)
            if seed != self._g1_seed:
                self._g1_drop_graphs()
            self._g1_seed = int(seed)
            self._g1_noise_counter.zero_()
            self._g1_reset_counter.zero_()
        obs, extras = super().reset(seed, options)
        self._g1_publish_log()
        return obs, extras

    def step(self, action):
        obs, reward, terminated, truncated, extras = super().step(action)
        self._g1_publish_log()
        # The transition buffers are overwritten by the next step.
        return obs, reward.clone(), terminated.clone(), truncated.clone(), extras

    def _g1_publish_log(self):
        from imitationlab.envs.isaaclab.tasks.mdp2.g1 import warp_terms

        log = self.extras["log"]
        metrics = self._g1_log_metrics.clone()
        parts = self._g1_log_parts.clone()
        for column, name in enumerate(warp_terms.METRIC_NAMES):
            log[f"Metrics/reference/{name}"] = metrics[column]
        for column, name in enumerate(warp_terms.REWARD_NAMES):
            log[f"Reward/{name}"] = parts[column]
        weight = self._g1_ewma_weight.clone()
        health = self._g1_ewma_sum / weight.clamp_min(1.0)
        log["TrainHealth/mpjpe_l_mm_transition_ewma"] = health[0]
        log["TrainHealth/mpjpe_g_mm_transition_ewma"] = health[1]
        log["TrainHealth/transition_ewma_weight"] = weight

    # -- the public env contract ----------------------------------------------

    @property
    def terminal_observation_is_post_step(self) -> bool:
        """True; the qualification tools read this before they touch the env.

        They need the policy and critic groups, which ``state_only_observations``
        removes, so the read itself refuses that mode.
        """
        if self.cfg.state_only_observations:
            raise ValueError(
                "Environment qualification needs every observation group; run it "
                "with env.state_only_observations=false."
            )
        return True

    @property
    def robot(self):
        return self.scene["robot"]

    @property
    def max_episode_length(self) -> int:
        return self.cfg.max_episode_length

    @property
    def g1_reward_parts(self) -> dict[str, torch.Tensor]:
        from imitationlab.envs.isaaclab.tasks.mdp2.g1 import warp_terms

        return {
            name: self._g1_reward_parts[:, column]
            for column, name in enumerate(warp_terms.REWARD_NAMES)
        }

    def g1_cursor(self):
        self._g1_update_cursor()
        return self._g1_rank.long(), self._g1_frame.long()

    def g1_state(self):
        self._g1_update_state()
        return self._g1_state.clone()

    def g1_body_state_w(self):
        self._g1_update_body_velocity()
        ids = self._g1_body_ids
        pose = self.robot.data.body_link_pose_w.torch[:, ids]
        return (
            pose[..., :3] - self.scene.env_origins[:, None],
            pose[..., [6, 3, 4, 5]],
            self._g1_body_lin[:, ids],
            self._g1_body_ang[:, ids],
        )

    def g1_reference_body_state_w(self, rank=None, frame=None):
        from isaaclab.utils.math import quat_from_matrix

        current_rank, current_frame = self.g1_cursor()
        rank = current_rank if rank is None else rank
        frame = current_frame if frame is None else frame
        ref = self.g1_library.gather(rank, frame)
        return (
            ref.body_pos,
            quat_from_matrix(ref.body_rot)[..., [3, 0, 1, 2]],
            ref.body_lin_vel,
            ref.body_ang_vel,
        )

    def expert_trajectory_motion_names(self) -> tuple[str, ...]:
        return self._g1_motion_names

    def last_termination_terms(self) -> dict[str, torch.Tensor]:
        return {
            name: self._g1_last_terms[:, column]
            for column, name in enumerate(_TERMINATIONS)
        }

    def make_eval_probe(self, mbrl, run_dir):
        """``mbrl.eprobe_share``: the evaluation probe of an MBRL run on this env."""
        if self.g1_skill is not None:
            raise ValueError(
                "mbrl.eprobe_share sweeps the explicit-goal policy; the latent env "
                "has no probe."
            )
        if self.cfg.pinned_reset:
            raise ValueError(
                "mbrl.eprobe_share focuses the sampled resets; pinned_reset samples none."
            )
        from imitationlab.evaluation.dynamics.g1_eval_probe import EvalProbe

        return EvalProbe(self, mbrl, run_dir)

    def _g1_write_pinned(self, ranks, start_frame):
        clips = int(self._g1_length.numel())
        if int(start_frame) < 0:
            raise ValueError("pinned_start_frame must not be negative.")
        if ranks is None:
            chosen = self._g1_env_index % clips
        else:
            values = torch.as_tensor(list(ranks), device=self.device, dtype=torch.long)
            if values.numel() == 0 or bool(((values < 0) | (values >= clips)).any()):
                raise ValueError(f"Pinned ranks must lie in [0, {clips}).")
            chosen = values[self._g1_env_index % values.numel()]
        self._g1_pinned_rank.copy_(chosen)
        self._g1_pinned_start.copy_(
            torch.clamp(self._g1_length[chosen] - 1, max=int(start_frame))
        )

    def set_pinned_selection(self, ranks, start_frame: int = 0) -> None:
        """Start the episodes of later resets at ``ranks`` and ``start_frame``."""
        self._g1_write_pinned(ranks, start_frame)
        if not self._g1_pinned:
            self._g1_pinned = True
            self._g1_drop_graphs()

    def reset_to_reference(self, ranks, frames=None):
        """Reset every env at the given (rank, local frame); returns ``reset()``'s.

        It is the ordinary full reset, so noise, context and observations follow
        the cfg; only the starts are given.
        """
        n = self.num_envs
        ranks = torch.as_tensor(ranks, device=self.device, dtype=torch.long)
        frames = (
            torch.zeros_like(ranks)
            if frames is None
            else torch.as_tensor(frames, device=self.device, dtype=torch.long)
        )
        if ranks.shape != (n,) or frames.shape != (n,):
            raise ValueError(f"reset_to_reference needs {n} ranks and frames.")
        lengths = self._g1_length
        if bool(((ranks < 0) | (ranks >= lengths.numel())).any()):
            raise ValueError("reset_to_reference: a rank outside the bank.")
        if bool(((frames < 0) | (frames > lengths[ranks] - 2)).any()):
            raise ValueError("reset_to_reference: a start needs a following frame.")
        self._g1_explicit = (ranks, frames)
        try:
            return self.reset()
        finally:
            self._g1_explicit = None

    def g1_action_target(self, action: torch.Tensor) -> torch.Tensor:
        """Joint position targets of ``action``, in ``G1_ISAACLAB_JOINT_NAMES`` order."""
        return (
            self.g1_default_q + self.g1_context[:, 1:30] + self.g1_action_scale * action
        )

    def g1_apply_action(self, action: torch.Tensor) -> None:
        self._g1_action.copy_(action)
        self.robot.set_joint_position_target_index(
            target=self.g1_action_target(self._g1_action),
            joint_ids=self._g1_joint_ids,
        )

    def g1_set_cursor(self, ranks, frames, episode_length) -> None:
        self._g1_rank.copy_(ranks)
        self.episode_length_buf = episode_length
        self._g1_episode_step.copy_(episode_length)
        self._g1_start.copy_(frames - episode_length)
        self._g1_update_cursor()

    def g1_evaluate_terminations(self):
        """``(terminated, truncated)`` of the current state, without side effects."""
        frame = self._g1_read_scoring_inputs()
        truncated = self._g1_term_time_out(frame) | self._g1_term_finished(frame)
        return self._g1_term_failed(frame).clone(), truncated


def _match(table: dict[str, float], name: str) -> float:
    import re

    return next(
        value for pattern, value in table.items() if re.fullmatch(pattern, name)
    )


@functools.cache
def _env_class() -> type:
    from imitationlab.envs.isaaclab.envs.mdp2 import TrackingEnv

    return type(
        "G1TrackingEnv",
        (_G1TrackingMixin, TrackingEnv),
        {"__module__": __name__, "__doc__": _G1TrackingMixin.__doc__},
    )


def __getattr__(name: str) -> Any:
    if name == "G1TrackingEnv":
        return _env_class()
    if name == "ImitationG1EnvCfg":
        from imitationlab.envs.isaaclab.tasks.mdp2.g1.cfg import ImitationG1EnvCfg

        return ImitationG1EnvCfg
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def make_imitation_g1_v1(cfg=None, **kwargs):
    """Gym entry point of ``imitation-g1-v1``."""
    if cfg is None:
        from imitationlab.envs.isaaclab.tasks.mdp2.g1.cfg import ImitationG1EnvCfg

        cfg = ImitationG1EnvCfg()
    return _env_class()(cfg, **kwargs)


def build_cfg(bank: str, num_envs: int, *, capture: bool = True):
    """The default config on one clip manifest or reference-array directory."""
    from pathlib import Path

    from imitationlab.envs.isaaclab.tasks.mdp2.g1.cfg import ImitationG1EnvCfg

    cfg = ImitationG1EnvCfg()
    cfg.scene.num_envs = int(num_envs)
    if Path(bank).is_dir():
        cfg.data.reference_arrays_dir = str(bank)
        cfg.data.manifest = None
    else:
        cfg.data.manifest = str(bank)
    cfg.step_mode = "graph" if capture else "eager"
    return cfg
