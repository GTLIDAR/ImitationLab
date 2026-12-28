"""Live G1 model resources and evaluation API over a bound native MDP2 task."""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch
import warp as wp
from isaaclab.utils.math import quat_from_matrix
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2.terms import hook_arguments

from imitationlab.envs.isaaclab.assets.unitree_g1.config import (
    UNITREE_G1_29DOF_MIMIC_ACTION_SCALE,
)
from imitationlab.envs.isaaclab.contracts.training_log import REQUIRED_ENV_LOG_ENTRIES
from imitationlab.envs.isaaclab.task_model.g1_kinematics import (
    G1_ISAACLAB_JOINT_NAMES,
    G1_TRACKED_BODY_NAMES,
)
from imitationlab.envs.isaaclab.task_model.g1_math import REWARD_WEIGHTS
from imitationlab.envs.isaaclab.task_model.g1_task import (
    FrozenSkillEncoder,
    G1LatentTrackingTask,
    G1TrackingTask,
)

from .mdp import kinematics
from .mdp.commands.motion_reference import G1Reference, load_bank
from .mdp.commands.reset_focus import install_reset_focus
from .mdp.metrics import G1TrackingMetrics


@dataclass(frozen=True)
class HistoryViews:
    states: torch.Tensor
    actions: torch.Tensor
    proprio: torch.Tensor
    action: torch.Tensor
    noise_counter: torch.Tensor


class G1Interface:
    """The probe and learner read the same buffers as the live terms."""

    terminal_env_group = "state"
    clone_transition = True

    def __getattr__(self, name):
        return getattr(self.env, name)

    def __init__(self, env):
        self.env = env
        cfg = env.cfg
        self.episode_limit = cfg.max_episode_length
        self.g1_skill = self._load_skill_encoder(cfg)
        n, device = env.num_envs, env.device
        robot = env.scene["robot"]
        ids, _ = robot.find_joints(list(G1_ISAACLAB_JOINT_NAMES), preserve_order=True)
        bodies, _ = robot.find_bodies(list(G1_TRACKED_BODY_NAMES), preserve_order=True)
        self.joint_ids = torch.tensor(ids, device=device, dtype=torch.long)
        self.body_ids = torch.tensor(bodies, device=device, dtype=torch.long)
        self.g1_default_q = robot.data.default_joint_pos.torch[
            0, self.joint_ids
        ].clone()
        self.g1_action_scale = self.g1_default_q.new_tensor(
            [
                _match(UNITREE_G1_29DOF_MIMIC_ACTION_SCALE, name)
                for name in G1_ISAACLAB_JOINT_NAMES
            ]
        )
        self.control_substeps = int(cfg.sim.physics.num_substeps) * int(cfg.decimation)
        self.required_log_entries = REQUIRED_ENV_LOG_ENTRIES

        bank = load_bank(cfg, n, device)
        self.g1_library = bank.library

        def buffer(owner, key):
            return env.state.arrays[mdp2.term_state(owner, key)].torch

        self.reference = G1Reference(
            bank,
            cfg,
            n,
            device,
            seed=env._seed,
        )
        self.g1_reset_sampler = self.reference.make_sampler(cfg)
        if cfg.reset_kinematic_prior:
            from .kinematic_prior import install_kinematic_prior

            install_kinematic_prior(self.g1_reset_sampler, self.g1_library.states)
        if cfg.reset_focus_file:
            install_reset_focus(
                self.g1_reset_sampler,
                bank,
                cfg.reset_focus_file,
                cfg.reset_focus_share,
                start=cfg.reset_focus_start,
            )
        self.g1_context = buffer("events.reference", "context")
        self.history = HistoryViews(
            buffer("events.history", "states"),
            buffer("events.history", "actions"),
            buffer("events.history", "proprio"),
            env.state.actions.torch,
            torch.zeros(n, device=device, dtype=torch.int32),
        )
        self._log_rewards = torch.zeros(len(env._reward_names), device=device)
        # The task model reads the library, default pose and reward settings.
        task_type = G1TrackingTask if self.g1_skill is None else G1LatentTrackingTask
        self.g1_task = task_type(self, torch.device(device), _live_only=True)

        self.metrics = G1TrackingMetrics(
            n,
            device,
            cfg.command_interface.reference.transition_metric_window_steps,
        )

        limits = robot.data.joint_pos_limits.torch[0, self.joint_ids]
        v = wp.from_torch
        calibration = {
            "com_pos_b": robot.data.body_com_pos_b.warp,
            "joint_ids": v(self.joint_ids.int()),
            "body_ids": v(self.body_ids.int()),
            "default_q": v(self.g1_default_q),
            "scale": v(self.g1_action_scale),
            "noise_width": v(self.g1_mdp.noise_width),
            "lower": v(limits[:, 0].contiguous()),
            "upper": v(limits[:, 1].contiguous()),
            "soft_lower": v(self.g1_mdp.soft_lo.contiguous()),
            "soft_upper": v(self.g1_mdp.soft_hi.contiguous()),
        }

        # Only host resources shared across uses live in the caches. MDP2
        # owns the per-world state and passes it to the declared readers.
        caches = env.state.caches
        caches["actions.joint_pos"].update(calibration=calibration)
        caches["events.reference"].update(
            reference=self.reference, sampler=self.g1_reset_sampler
        )
        caches["events.history"].update(
            reference=self.reference,
            calibration=calibration,
            noise_counter=self.history.noise_counter,
            metrics=self.metrics,
        )
        self.start_adjusted = None
        if cfg.start_gap:
            from imitationlab.envs.isaaclab.task_model.g1_leg_gap import G1LegSeparator
            from imitationlab.envs.isaaclab.task_model.g1_leg_gap_cuda import (
                prepare_separator,
            )

            separator = G1LegSeparator(limits[:, 0], limits[:, 1], cfg.start_gap)
            self.start_adjusted = torch.zeros(n, dtype=torch.bool, device=device)
            caches["events.history"].update(
                separate=prepare_separator(separator),
                start_adjusted=self.start_adjusted,
            )
        caches["quantities.live"].update(calibration=calibration)
        caches["quantities.frame"].update(reference=self.reference)
        caches["quantities.tracking_errors"].update(
            reference=self.reference, calibration=calibration, metrics=self.metrics
        )
        for name in ("observations.policy.features", "observations.critic.features"):
            if name in caches:
                caches[name].update(
                    reference=self.reference,
                    task=self.g1_task,
                    latent=self.g1_skill is not None,
                )
        if "terminations.reference_finished" in caches:
            caches["terminations.reference_finished"].update(reference=self.reference)
        self.tracking_risk = None
        if (
            self.g1_reset_sampler.fail_at_bin_exit
            and self.g1_task.tracking_failure
            and "tracking_failed" not in self.g1_task.unsupported_terminations
        ):
            self.tracking_risk = torch.empty(n, device=device)
        if "terminations.tracking_failed" in caches:
            caches["terminations.tracking_failed"].update(
                reference=self.reference,
                failed=torch.zeros(n, dtype=torch.bool, device=device),
                risk=v(self.tracking_risk) if self.tracking_risk is not None else None,
            )

        if cfg.reset_risk_path:
            from .mdp.commands.finishb_sampling import install

            install(self, env, cfg.reset_risk_path)

    @staticmethod
    def _load_skill_encoder(cfg):
        if not cfg.skill_encoder_path:
            return None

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

    def _drop_captured_graphs(self):
        self.env._runs = self.env._step_graph = None
        self.env.num_graphs = 0

    def reseed(self, seed):
        if seed != self.reference.seed:
            self._drop_captured_graphs()
        self.reference.seed = int(seed)
        self.history.noise_counter.zero_()
        self.reference.reset_counter.zero_()

    def publish_logs(self):
        log = self.extras["log"]
        self.metrics.publish(log)
        rewards = self._log_rewards.clone()
        for name in REWARD_WEIGHTS:
            log[f"Reward/{name}"] = rewards.new_zeros(())
        for column, name in enumerate(self._reward_names):
            log[f"Reward/{name}"] = rewards[column]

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
        """Weighted, step-scaled built-in rewards. Removed ones are zero."""
        terms = self.transition.reward_terms.torch
        return {
            name: terms[:, self._reward_names.index(name)]
            if name in self._reward_names
            else terms.new_zeros(len(terms))
            for name in REWARD_WEIGHTS
        }

    def g1_cursor(self):
        arrays = self.state.arrays
        return arrays[mdp2.commands.reference].torch[:, 0].long(), arrays[
            mdp2.quantities.frame
        ].torch.long()

    def g1_state(self):
        return kinematics.live(**self.state.arguments["quantities.live"]).clone()

    def g1_body_state_w(self):
        args = self.state.arguments["quantities.tracking_errors"]
        lin, ang = kinematics.body_velocity(
            args["body_pose"], args["body_com_vel"], args["cache"]
        )
        ids = self.body_ids
        pose = self.robot.data.body_link_pose_w.torch[:, ids]
        return (
            pose[..., :3] - self.scene.env_origins[:, None],
            pose[..., [6, 3, 4, 5]],
            lin[:, ids],
            ang[:, ids],
        )

    def g1_reference_body_state_w(self, rank=None, frame=None):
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
        return self.reference.motion_names

    def last_termination_terms(self) -> dict[str, torch.Tensor]:
        return {
            name: self.transition.termination_terms.torch[:, column].clone()
            for column, name in enumerate(self._termination_names)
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
        if self.cfg.reset_focus_file:
            raise ValueError(
                "mbrl.eprobe_share and reset_focus_file both control reset focus."
            )
        from imitationlab.evaluation.dynamics.g1_eval_probe import EvalProbe

        return EvalProbe(self, mbrl, run_dir)

    def set_pinned_selection(self, ranks, start_frame: int = 0) -> None:
        """Start the episodes of later resets at ``ranks`` and ``start_frame``."""
        self.reference.write_pinned(ranks, start_frame)
        if not self.reference.pinned:
            self.reference.pinned = True
            self._drop_captured_graphs()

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
        lengths = self.reference.length
        if bool(((ranks < 0) | (ranks >= lengths.numel())).any()):
            raise ValueError("reset_to_reference: a rank outside the bank.")
        if bool(((frames < 0) | (frames > lengths[ranks] - 2)).any()):
            raise ValueError("reset_to_reference: a start needs a following frame.")
        self.reference.explicit = (ranks, frames)
        try:
            return self.reset()
        finally:
            self.reference.explicit = None

    def g1_action_target(self, action: torch.Tensor) -> torch.Tensor:
        """Joint position targets of ``action``, in ``G1_ISAACLAB_JOINT_NAMES`` order."""
        return (
            self.g1_default_q + self.g1_context[:, 1:30] + self.g1_action_scale * action
        )

    def g1_apply_action(self, action: torch.Tensor) -> None:
        self.history.action.copy_(action)
        self.robot.actuators.target_command.set_position_index(
            value=self.g1_action_target(self.history.action),
            joint_ids=self.joint_ids,
        )

    def g1_set_cursor(self, ranks, frames, episode_length) -> None:
        arrays = self.state.arrays
        self.episode_length_buf.copy_(episode_length)
        rank = arrays[mdp2.term_state("events.reference", "rank")].torch
        start = arrays[mdp2.term_state("events.reference", "start")].torch
        rank.copy_(ranks)
        start.copy_(frames - episode_length)
        command = arrays[mdp2.commands.reference].torch
        command[:, 0].copy_(rank)
        command[:, 1].copy_(start)
        arrays[mdp2.quantities.frame].torch.copy_(
            self.reference.frame(self.episode_length_buf, rank, start)
        )

    def g1_evaluate_terminations(self):
        """``(terminated, truncated)`` of the current state, without advancing time."""
        length = self.episode_length_buf
        frame = self.state.arrays[mdp2.quantities.frame].torch
        live = self.g1_state()
        terminated = torch.zeros_like(length, dtype=torch.bool)
        truncated = torch.zeros_like(terminated)
        for name, term in self.cfg.task.to_task_cfg().terminations.items():
            if term is None:
                continue
            args = self.state.arguments[f"terminations.{name}"].copy()
            if "frame" in args:
                args["frame"] = frame
            if "live" in args:
                args["live"] = live
            flags = truncated if term.time_out else terminated
            compute = term.term.torch.compute
            flags.logical_or_(compute(**hook_arguments(compute, args)))
        return terminated, truncated


def _match(table: dict[str, float], name: str) -> float:
    return next(
        value for pattern, value in table.items() if re.fullmatch(pattern, name)
    )
