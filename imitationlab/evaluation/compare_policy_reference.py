#!/usr/bin/env python3
# ruff: noqa: E402

"""Side-by-side reference/policy playback for a trained policy checkpoint."""

import argparse
import sys

from isaaclab.app import AppLauncher
from imitationlab.runners.launch_compat import add_launcher_args

parser = argparse.ArgumentParser(
    description="Compare a policy-controlled robot against expert reference replay."
)
parser.add_argument(
    "--video", action="store_true", default=False, help="Record videos during play."
)
parser.add_argument(
    "--video-length",
    type=int,
    default=None,
    help=(
        "Optional rollout/video step limit. By default the run continues until "
        "the selected reference trajectory ends."
    ),
)
parser.add_argument(
    "--video-seconds",
    type=float,
    default=None,
    help="Optional rollout/video duration in seconds; converted to env steps after env creation.",
)
parser.add_argument(
    "--disable-fabric",
    action="store_true",
    default=False,
    help="Disable fabric and use USD I/O operations.",
)
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--algo",
    "--algorithm",
    dest="algorithm",
    type=str.upper,
    default="PPO",
    choices=[
        "PPO",
    ],
    help="Policy learner (must match the checkpoint).",
)
parser.add_argument(
    "--checkpoint", type=str, default=None, help="Path to model checkpoint (.pt)."
)
parser.add_argument(
    "--agent-entry-point",
    type=str,
    default=None,
    help=(
        "Agent config entry point used to rebuild the policy, e.g. "
        "ppo_cfg_entry_point. It must match training."
    ),
)
parser.add_argument(
    "--output-dir",
    type=str,
    default=None,
    help="Optional exact output directory for this comparison run.",
)
parser.add_argument(
    "--seed", type=int, default=None, help="Seed used for the environment."
)
parser.add_argument(
    "--real-time",
    action="store_true",
    default=False,
    help="Run in real-time, if possible.",
)
parser.add_argument(
    "--enable-wandb",
    action="store_true",
    default=False,
    help="Enable learner W&B logging during comparison eval. Disabled by default.",
)
parser.add_argument(
    "--max-steps",
    type=int,
    default=None,
    help="Optional rollout step limit. Default is to stop when the reference ends.",
)
parser.add_argument(
    "--keep-terminations",
    action="store_true",
    default=False,
    help=(
        "Keep env terminations enabled. By default comparison playback "
        "disables them so the reference clip is not interrupted by RL resets."
    ),
)
parser.add_argument(
    "--keep-rewards",
    action="store_true",
    default=False,
    help="Accepted for older commands; the env's reward never affects playback.",
)
parser.add_argument(
    "--keep-domain-randomization",
    action="store_true",
    default=False,
    help=(
        "Keep reset noise, observation noise and context randomization. By "
        "default comparison playback disables them so the policy env's rollout "
        "is deterministic and independent of the reference-replay lane."
    ),
)
parser.add_argument(
    "--policy-trajectory-rank",
    type=int,
    default=None,
    help="Trajectory rank used by the policy env and therefore the language planner.",
)
parser.add_argument(
    "--policy-trajectory-ranks",
    type=str,
    default=None,
    help=(
        "Comma-separated trajectory ranks to render sequentially in one process. "
        "This keeps a large runtime dataset cache resident while writing one "
        "video per trajectory. Mutually exclusive with the singular trajectory "
        "selectors."
    ),
)
parser.add_argument(
    "--policy-motion",
    type=str,
    default=None,
    help="Motion name used by the policy env and language planner, e.g. dance1_subject1.",
)
parser.add_argument(
    "--policy-start-step",
    type=int,
    default=0,
    help="Local trajectory step used when resetting the policy/reference envs.",
)
parser.add_argument(
    "--list-trajectories",
    action="store_true",
    default=False,
    help="Print rank and motion names, then exit.",
)
parser.add_argument(
    "--reference-visualization",
    type=str,
    default="body_markers",
    choices=["body_markers", "robot", "both"],
    help=(
        "How to visualize the expert reference. body_markers draws the reference "
        "library's tracked bodies; robot shows the articulation replay."
    ),
)
parser.add_argument(
    "--metrics-json",
    type=str,
    default=None,
    help=(
        "Write per-step policy tracking metrics (root height, joint MAE, "
        "end-effector error) plus a summary to this JSON path. Makes two "
        "playback runs quantitatively comparable instead of visually."
    ),
)
parser.add_argument(
    "--fall-height",
    type=float,
    default=0.4,
    help="Pelvis height (m) below which the policy env counts as fallen.",
)
add_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import os
import random
import tempfile
import time
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import torch
import isaaclab.sim as sim_utils
from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
)
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.envs.utils.video_recorder import VideoRecorder
from imitationlab.envs.isaaclab.contracts import mpjpe_local_global
from imitationlab.envs.isaaclab.task_model.g1_kinematics import (
    G1_EE_BODY_NAMES,
    G1_ISAACLAB_JOINT_NAMES,
    G1_TRACKED_BODY_NAMES,
)
from imitationlab.envs.isaaclab.envs.torchrl_adapter import (
    IsaacLabWrapper,
    attach_terminal_obs_reader,
)
from imitationlab.evaluation.env_access import (
    G1EvalEnvProtocol,
    unwrap_imitation_env,
)
from imitationlab.runners.env_binding import bind_env_config
from imitationlab.runners.launch_compat import (
    attach_video_recorder,
    hydra_task_config,
)
from imitationlab.runners.registry import resolve_agent_cfg_entry_point
from imitationlab.algorithms import PPO
from tensordict.nn import InteractionType
from torchrl.envs import Compose, RewardClipping, RewardSum, StepCounter, TransformedEnv
from torchrl.envs.utils import set_exploration_type, step_mdp

import isaaclab_tasks  # noqa: F401
import imitationlab.envs.isaaclab.tasks  # noqa: F401

ALGORITHM_CLASS_MAP = {
    "PPO": PPO,
}

REFERENCE_ENV_ID = 0
POLICY_ENV_ID = 1
REFERENCE_MARKER_COLOR = (0.0, 0.75, 1.0)
POLICY_MARKER_COLOR = (1.0, 0.1, 0.0)
REFERENCE_BODY_MARKER_RADIUS = 0.06
MARKER_HEIGHT_OFFSET = 1.35


def _create_role_markers() -> VisualizationMarkers:
    marker_cfg = VisualizationMarkersCfg(
        prim_path="/World/Visuals/reference_policy_role_markers",
        markers={
            "reference": sim_utils.SphereCfg(
                radius=0.08,
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=REFERENCE_MARKER_COLOR
                ),
            ),
            "policy": sim_utils.SphereCfg(
                radius=0.08,
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=POLICY_MARKER_COLOR
                ),
            ),
        },
    )
    return VisualizationMarkers(marker_cfg)


def _update_role_markers(
    base_env: G1EvalEnvProtocol,
    role_markers: VisualizationMarkers,
    *,
    reference_root_pos_w: torch.Tensor | None = None,
) -> None:
    root_pos = (
        base_env.scene["robot"]
        .data.root_pos_w.torch[[REFERENCE_ENV_ID, POLICY_ENV_ID]]
        .clone()
    )
    if reference_root_pos_w is not None:
        root_pos[0] = reference_root_pos_w.to(device=base_env.device).reshape(3)
    root_pos[:, 2] += MARKER_HEIGHT_OFFSET
    marker_indices = torch.tensor([0, 1], dtype=torch.long, device=base_env.device)
    role_markers.visualize(translations=root_pos, marker_indices=marker_indices)


def _create_reference_body_markers() -> VisualizationMarkers:
    marker_cfg = VisualizationMarkersCfg(
        prim_path="/World/Visuals/reference_body_state_markers",
        markers={
            "reference_body": sim_utils.SphereCfg(
                radius=REFERENCE_BODY_MARKER_RADIUS,
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=REFERENCE_MARKER_COLOR
                ),
            ),
        },
    )
    marker = VisualizationMarkers(marker_cfg)
    marker.set_visibility(True)
    return marker


def _reference_body_positions_w(
    base_env: G1EvalEnvProtocol,
    *,
    source_env_id: int,
    target_env_id: int,
) -> torch.Tensor:
    """World positions of the source env's reference bodies, at the target env."""
    positions = base_env.g1_reference_body_state_w()[0][source_env_id]
    return positions + base_env.scene.env_origins[target_env_id]


def _apply_reference_replay(base_env: G1EvalEnvProtocol) -> None:
    """Write the policy env's current reference state to the reference robot."""
    rank, frame = base_env.g1_cursor()
    state = base_env.g1_library.ref_state(rank, frame)[[POLICY_ENV_ID]]
    env_ids = torch.tensor([REFERENCE_ENV_ID], device=base_env.device)
    quat = state[:, 3:7]
    pose = torch.cat(
        (
            state[:, :3] + base_env.scene.env_origins[env_ids],
            quat[:, 1:],
            quat[:, :1],
        ),
        -1,
    )
    robot = base_env.scene["robot"]
    joint_ids, _ = robot.find_joints(list(G1_ISAACLAB_JOINT_NAMES), preserve_order=True)
    robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
    robot.write_root_link_velocity_to_sim_index(
        root_velocity=state[:, 7:13], env_ids=env_ids
    )
    robot.write_joint_position_to_sim_index(
        position=state[:, 13:42], joint_ids=joint_ids, env_ids=env_ids
    )
    robot.write_joint_velocity_to_sim_index(
        velocity=state[:, 42:71], joint_ids=joint_ids, env_ids=env_ids
    )
    base_env.sim.forward()


def _update_reference_body_markers(
    base_env: G1EvalEnvProtocol,
    reference_body_markers: VisualizationMarkers,
    *,
    target_env_id: int = POLICY_ENV_ID,
) -> tuple[torch.Tensor | None, int, int]:
    positions_w = _reference_body_positions_w(
        base_env, source_env_id=POLICY_ENV_ID, target_env_id=target_env_id
    )
    finite_mask = torch.isfinite(positions_w).all(dim=-1)
    num_total = int(positions_w.shape[0])
    num_rendered = int(finite_mask.sum().item())
    if num_rendered == 0:
        reference_body_markers.set_visibility(False)
        return None, 0, num_total

    visible_positions = positions_w[finite_mask].contiguous()
    reference_body_markers.set_visibility(True)
    reference_body_markers.visualize(translations=visible_positions)
    root_pos_w = positions_w[0] if bool(finite_mask[0].item()) else visible_positions[0]
    return root_pos_w, num_rendered, num_total


def _set_comparison_camera(
    base_env: G1EvalEnvProtocol,
    *,
    reference_root_pos_w: torch.Tensor | None = None,
) -> None:
    policy_root = base_env.scene["robot"].data.root_pos_w.torch[POLICY_ENV_ID].detach()
    if reference_root_pos_w is None:
        origins = base_env.scene.env_origins[[REFERENCE_ENV_ID, POLICY_ENV_ID]]
        lookat = origins.mean(dim=0).detach().clone()
        lookat[2] = 0.9
    else:
        reference_root = reference_root_pos_w.to(device=base_env.device).reshape(3)
        lookat = 0.5 * (reference_root.detach() + policy_root)
        lookat = lookat.clone()
        lookat[2] = max(float(lookat[2].item()), 0.9)

    # Keep both 2.5 m-spaced lanes in view while making joint-level deviations
    # legible in a 1280x720 recording.
    eye = lookat + torch.tensor([2.0, -3.5, 1.2], device=base_env.device)
    base_env.sim.set_camera_view(
        eye.detach().cpu().tolist(), lookat.detach().cpu().tolist()
    )


def _resolve_policy_trajectory_rank(base_env: G1EvalEnvProtocol) -> int | None:
    names = base_env.expert_trajectory_motion_names()
    if args_cli.policy_trajectory_rank is not None:
        rank = int(args_cli.policy_trajectory_rank)
        if not 0 <= rank < len(names):
            raise ValueError(
                f"--policy-trajectory-rank must be in [0, {len(names) - 1}], "
                f"got {rank}."
            )
        return rank

    if args_cli.policy_motion is None:
        return None

    matches = [
        rank for rank, name in enumerate(names) if name == args_cli.policy_motion
    ]
    if not matches:
        raise ValueError(
            f"No trajectory is named {args_cli.policy_motion!r}. "
            "Use --list-trajectories."
        )
    if len(matches) > 1:
        raise ValueError(
            f"Motion {args_cli.policy_motion!r} has ranks {matches}; use "
            "--policy-trajectory-rank."
        )
    return matches[0]


def _resolve_policy_trajectory_playlist(
    base_env: G1EvalEnvProtocol,
) -> list[int | None]:
    value = args_cli.policy_trajectory_ranks
    if value is None:
        return [_resolve_policy_trajectory_rank(base_env)]

    singular_selectors = {
        "--policy-trajectory-rank": args_cli.policy_trajectory_rank,
        "--policy-motion": args_cli.policy_motion,
    }
    active = [
        name for name, selector in singular_selectors.items() if selector is not None
    ]
    if active:
        raise ValueError(
            "--policy-trajectory-ranks is mutually exclusive with " + ", ".join(active)
        )

    fields = [field.strip() for field in str(value).split(",")]
    if not fields or any(not field for field in fields):
        raise ValueError(
            "--policy-trajectory-ranks must be a nonempty comma-separated list."
        )
    try:
        ranks = [int(field) for field in fields]
    except ValueError as exc:
        raise ValueError(
            "--policy-trajectory-ranks must contain only integers."
        ) from exc
    if len(ranks) != len(set(ranks)):
        raise ValueError("--policy-trajectory-ranks contains duplicate ranks.")

    num_trajectories = base_env.g1_library.num_trajectories
    invalid = [rank for rank in ranks if not 0 <= rank < num_trajectories]
    if invalid:
        raise ValueError(
            f"Trajectory ranks {invalid} are outside [0, {num_trajectories - 1}]."
        )
    return ranks


def _video_stem(rank: int, motion: str) -> str:
    safe_motion = "".join(
        character if character.isalnum() or character in ("-", "_") else "_"
        for character in motion
    ).strip("_")
    return f"rank-{rank:06d}-{safe_motion or 'motion'}"


class _PolicyTrackingMetrics:
    """Record per-step tracking quality for the policy environment.

    All quantities compare the env's live state with its reference library in
    the env-origin frame and the canonical joint order.
    """

    def __init__(self, base_env, env_id: int, fall_height: float):
        self._env = base_env
        self._env_id = int(env_id)
        self._fall_height = float(fall_height)
        self._robot = base_env.scene["robot"]
        self._ee_ids = [G1_TRACKED_BODY_NAMES.index(name) for name in G1_EE_BODY_NAMES]
        self.root_height: list[float] = []
        self.joint_pos_mae: list[float] = []
        self.ee_xyz_error: list[float] = []
        self.mpjpe_local_m: list[float] = []
        self.mpjpe_global_m: list[float] = []

    def record(self) -> None:
        env_id = self._env_id
        self.root_height.append(
            float(self._robot.data.root_pos_w.torch[env_id, 2].item())
        )
        state = self._env.g1_state()
        rank, frame = self._env.g1_cursor()
        reference = self._env.g1_library.ref_state(rank, frame)
        self.joint_pos_mae.append(
            float((state[env_id, 13:42] - reference[env_id, 13:42]).abs().mean().item())
        )
        live_bodies = self._env.g1_body_state_w()[0]
        reference_bodies = self._env.g1_reference_body_state_w()[0]
        delta = (live_bodies - reference_bodies)[env_id, self._ee_ids]
        self.ee_xyz_error.append(
            float(torch.linalg.vector_norm(delta, dim=-1).mean().item())
        )
        mpjpe_local_m, mpjpe_global_m = mpjpe_local_global(
            live_bodies, state[:, :3], reference_bodies, reference[:, :3]
        )
        self.mpjpe_local_m.append(float(mpjpe_local_m[env_id].item()))
        self.mpjpe_global_m.append(float(mpjpe_global_m[env_id].item()))

    def summary(self, step_dt: float | None) -> dict:
        fallen_at = next(
            (i for i, h in enumerate(self.root_height) if h < self._fall_height),
            None,
        )
        steps = len(self.root_height)

        def _mean_upto(values: list[float]) -> float | None:
            window = values[:fallen_at] if fallen_at is not None else values
            return sum(window) / len(window) if window else None

        return {
            "steps": steps,
            "fall_height_threshold_m": self._fall_height,
            "fell": fallen_at is not None,
            "fall_step": fallen_at,
            "fall_time_s": (
                None if fallen_at is None or step_dt is None else fallen_at * step_dt
            ),
            "survived_steps": steps if fallen_at is None else fallen_at,
            "survived_fraction": (steps if fallen_at is None else fallen_at)
            / max(steps, 1),
            "min_root_height_m": min(self.root_height) if self.root_height else None,
            "final_root_height_m": self.root_height[-1] if self.root_height else None,
            # Averaged before the fall, so a collapsed robot cannot flatter or
            # inflate the tracking numbers.
            "joint_pos_mae_rad_prefall": _mean_upto(self.joint_pos_mae),
            "ee_xyz_error_m_prefall": _mean_upto(self.ee_xyz_error),
            "mpjpe_local_mm_prefall": (
                None
                if _mean_upto(self.mpjpe_local_m) is None
                else 1000.0 * _mean_upto(self.mpjpe_local_m)
            ),
            "mpjpe_global_mm_prefall": (
                None
                if _mean_upto(self.mpjpe_global_m) is None
                else 1000.0 * _mean_upto(self.mpjpe_global_m)
            ),
        }


agent_entry_point = args_cli.agent_entry_point or resolve_agent_cfg_entry_point(
    args_cli.task, args_cli.algorithm
)


@hydra_task_config(args_cli.task, agent_entry_point)
def main(
    env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg,
    agent_cfg,
):
    """Play a trained policy next to the expert reference motion."""
    bind_env_config(agent_cfg, env_cfg)

    if args_cli.seed == -1:
        args_cli.seed = random.randint(0, 10000)

    if args_cli.max_steps is not None and int(args_cli.max_steps) <= 0:
        raise ValueError("--max-steps must be > 0 when provided.")
    if args_cli.video_length is not None and int(args_cli.video_length) <= 0:
        raise ValueError("--video-length must be > 0 when provided.")
    if args_cli.video_seconds is not None and float(args_cli.video_seconds) <= 0.0:
        raise ValueError("--video-seconds must be > 0 when provided.")

    env_cfg.scene.num_envs = 2
    agent_cfg.env.num_envs = 2
    agent_cfg.env.env_name = args_cli.task
    agent_cfg.seed = args_cli.seed if args_cli.seed is not None else agent_cfg.seed
    agent_cfg.collector.frames_per_batch *= env_cfg.scene.num_envs
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = (
        args_cli.device if args_cli.device is not None else env_cfg.sim.device
    )

    logger_cfg = getattr(agent_cfg, "logger", None)
    if logger_cfg is not None and not args_cli.enable_wandb:
        logger_cfg.backend = ""
        logger_cfg.video = False
        print("[INFO] Disabled learner W&B logging for comparison eval.")

    if args_cli.policy_start_step < 0:
        raise ValueError("--policy-start-step must be >= 0.")
    env_cfg.pinned_reset = True
    env_cfg.pinned_ranks = None
    env_cfg.pinned_start_frame = int(args_cli.policy_start_step)
    if args_cli.keep_terminations:
        print("[INFO] Keeping comparison terminations enabled.")
    else:
        if not hasattr(env_cfg, "terminations_enabled"):
            raise ValueError(
                "This env config cannot switch terminations off; pass "
                "--keep-terminations."
            )
        env_cfg.terminations_enabled = False
    if args_cli.keep_domain_randomization:
        print(
            "[INFO] Keeping domain randomization enabled (rollout will be "
            "stochastic and env-count dependent)."
        )
    else:
        env_cfg.reset_noise = False
        env_cfg.observation_noise = False
        env_cfg.randomize_context = False
        print(
            "[INFO] Disabled reset noise, observation noise and context "
            "randomization for a deterministic comparison."
        )

    if args_cli.checkpoint is None:
        raise ValueError("--checkpoint is required for compare_policy_reference.py.")
    checkpoint_path = os.path.abspath(args_cli.checkpoint)
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    if args_cli.output_dir is not None:
        log_dir = os.path.abspath(os.path.expanduser(args_cli.output_dir))
    else:
        task_name = (
            args_cli.task.split(":")[-1]
            if args_cli.task is not None
            else "unknown_task"
        )
        log_root_path = os.path.abspath(
            os.path.join("outputs", "eval", "compare_policy_reference", task_name)
        )
        log_dir = os.path.join(
            log_root_path, datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        )
    os.makedirs(log_dir, exist_ok=True)
    env_cfg.log_dir = log_dir
    print(f"[INFO] Logging comparison eval in directory: {log_dir}")

    # Video: the env records itself from a headless Newton GL visualizer. The
    # clip length follows the reference trajectory, which is known only after
    # the env exists, so it is set below.
    video_dir = None
    if args_cli.video:
        video_dir = attach_video_recorder(
            env_cfg,
            output_dir=os.path.join(log_dir, "videos", "compare_policy_reference"),
            video_length=1,
            video_interval=0,
        )

    env = gym.make(args_cli.task, cfg=env_cfg)

    if isinstance(env.unwrapped, DirectMARLEnv):
        raise NotImplementedError("DirectMARLEnv is not supported for policy playback.")

    raw_base_env = unwrap_imitation_env(env)
    if args_cli.list_trajectories:
        print("[INFO] Available trajectories:")
        for rank, name in enumerate(raw_base_env.expert_trajectory_motion_names()):
            print(f"{rank:04d}\t{name}")
        env.close()
        return

    policy_ranks = _resolve_policy_trajectory_playlist(raw_base_env)
    if policy_ranks[0] is not None:
        raw_base_env.set_pinned_selection(
            [policy_ranks[0]], int(args_cli.policy_start_step)
        )

    step_limits: list[int] = []
    if args_cli.max_steps is not None:
        step_limits.append(int(args_cli.max_steps))
    if args_cli.video_length is not None:
        step_limits.append(int(args_cli.video_length))
    if args_cli.video_seconds is not None:
        step_dt = float(getattr(raw_base_env, "step_dt", 0.0) or 0.0)
        if step_dt <= 0.0:
            raise ValueError("Could not infer env step_dt for --video-seconds.")
        step_limits.append(max(1, int(round(float(args_cli.video_seconds) / step_dt))))
    rollout_step_limit = min(step_limits) if len(step_limits) > 0 else None

    lengths = raw_base_env.g1_library.length
    selected_ranks = [rank for rank in policy_ranks if rank is not None]
    if selected_ranks:
        selected_reference_steps = [
            int(lengths[int(rank)].item()) for rank in selected_ranks
        ]
        selected_run_steps = [
            max(
                1,
                steps - min(int(args_cli.policy_start_step), max(steps - 1, 0)),
            )
            for steps in selected_reference_steps
        ]
        default_run_steps = max(selected_run_steps)
    else:
        default_run_steps = max(1, int(lengths.max().item()))
    video_length = (
        rollout_step_limit if rollout_step_limit is not None else default_run_steps
    )
    step_counter_limit = max(1, video_length + 1)

    _set_comparison_camera(raw_base_env)

    playlist_mode = args_cli.policy_trajectory_ranks is not None
    video_clip_cfg = None
    if args_cli.video:
        print(
            "[INFO] Recording videos during reference/policy comparison in: "
            f"{video_dir}"
        )
        video_clip_cfg = raw_base_env.video_recorders[0].cfg
        if not playlist_mode:
            video_clip_cfg.video_length = video_length

    env = IsaacLabWrapper(env)
    env = attach_terminal_obs_reader(env)
    env = TransformedEnv(
        base_env=env,
        transform=Compose(
            RewardSum(),
            StepCounter(step_counter_limit),
            RewardClipping(-10.0, 5.0),
        ),
    )

    base_env = unwrap_imitation_env(env)
    use_reference_robot_replay = args_cli.reference_visualization in ("robot", "both")
    use_reference_body_markers = args_cli.reference_visualization in (
        "body_markers",
        "both",
    )
    reference_body_markers = (
        _create_reference_body_markers() if use_reference_body_markers else None
    )
    role_markers = _create_role_markers()

    agent_class = ALGORITHM_CLASS_MAP[args_cli.algorithm]
    agent = agent_class(env=env, config=agent_cfg)

    print(f"[INFO] Loading checkpoint: {checkpoint_path}")
    # This comparison is inference-only, so optimizer state is irrelevant. Some
    # frozen low-level checkpoints (e.g. the SONIC-optimizer BONES-SEED
    # controllers) were trained with a different optimizer param-group layout
    # than a freshly built eval agent, and load_model would raise
    # "loaded state dict has a different number of parameter groups". Strip the
    # optimizer entries into a temp checkpoint before loading so only the
    # module weights (policy, value, reward estimator, skill encoder, etc.) are
    # restored; the checkpoint file itself is not modified.
    _load_checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    if isinstance(_load_checkpoint, dict) and (
        "optimizer_state_dict" in _load_checkpoint
        or "reward_optimizer_state_dict" in _load_checkpoint
    ):
        _stripped = {
            key: value
            for key, value in _load_checkpoint.items()
            if key not in ("optimizer_state_dict", "reward_optimizer_state_dict")
        }
        _tmp = tempfile.NamedTemporaryFile(
            prefix="compare_ref_weights_only_", suffix=".pt", delete=False
        )
        _tmp.close()
        torch.save(_stripped, _tmp.name)
        print(
            "[INFO] Loading module weights only (optimizer state stripped for "
            "inference)."
        )
        agent.load_model(_tmp.name)
        os.unlink(_tmp.name)
    else:
        agent.load_model(checkpoint_path)

    collector_policy = agent.collector_policy
    collector_policy.eval()

    dt = getattr(base_env, "step_dt", None)

    if args_cli.reference_visualization in ("body_markers", "both"):
        print(
            "[INFO] Comparison view: env 0 shows expert qpos robot replay; "
            "env 1 runs policy with expert body-state markers overlaid."
        )
    else:
        print(
            "[INFO] Comparison view: env 0 replays reference qpos robot; "
            "env 1 runs policy."
        )
    print("[INFO] Visual markers: blue = REFERENCE body state/role, red = POLICY role.")
    if use_reference_robot_replay:
        print(
            "[INFO] qpos robot replay is enabled for env 0. This is diagnostic; "
            "training losses/observations use the body-state tensors above."
        )

    trajectory_results: list[dict] = []
    for playlist_index, requested_rank in enumerate(policy_ranks):
        if playlist_index > 0 and requested_rank is not None:
            base_env.set_pinned_selection(
                [requested_rank], int(args_cli.policy_start_step)
            )

        tracking_metrics = (
            _PolicyTrackingMetrics(base_env, POLICY_ENV_ID, args_cli.fall_height)
            if args_cli.metrics_json is not None
            else None
        )
        # env.step() runs under inference mode, so env buffers may be inference
        # tensors. Keep later playlist resets in the same mode so their in-place
        # writes are legal.
        with torch.inference_mode():
            td = env.reset()
            _apply_reference_replay(base_env)

        reference_marker_stats = None
        if reference_body_markers is not None:
            _, rendered_bodies, total_bodies = _update_reference_body_markers(
                base_env,
                reference_body_markers,
                target_env_id=POLICY_ENV_ID,
            )
            reference_marker_stats = (rendered_bodies, total_bodies)
        replay_root_pos_w = base_env.scene["robot"].data.root_pos_w.torch[
            REFERENCE_ENV_ID
        ]
        _set_comparison_camera(base_env, reference_root_pos_w=replay_root_pos_w)
        _update_role_markers(
            base_env, role_markers, reference_root_pos_w=replay_root_pos_w
        )

        rank, frame = base_env.g1_cursor()
        loaded_rank = int(rank[POLICY_ENV_ID].item())
        loaded_step = int(frame[POLICY_ENV_ID].item())
        motion = base_env.expert_trajectory_motion_names()[loaded_rank]
        last_frame = int(base_env.g1_library.length[loaded_rank].item()) - 1
        print(
            f"[INFO] Starting comparison {playlist_index + 1}/{len(policy_ranks)}: "
            f"rank={loaded_rank}, local_step={loaded_step}, motion={motion!r}."
        )
        if reference_marker_stats is not None:
            rendered_bodies, total_bodies = reference_marker_stats
            print(
                "[INFO] Reference visualization source: "
                f"env={POLICY_ENV_ID} reference library -> "
                f"env={POLICY_ENV_ID} policy overlay, "
                f"rendered_bodies={rendered_bodies}/{total_bodies}."
            )

        item_video_recorder = None
        if playlist_mode and video_clip_cfg is not None:
            # One clip per playlist item. The item stops the clip by hand, so
            # leave headroom that keeps the recorder from closing it early.
            item_video_recorder = VideoRecorder(
                video_clip_cfg.replace(
                    output_filename_prefix=_video_stem(loaded_rank, motion),
                    video_length=video_length + 2,
                ),
                base_env,
            )
            base_env.video_recorders = [item_video_recorder]

        timestep = 0
        while simulation_app.is_running():
            start_time = time.time()
            with (
                torch.inference_mode(),
                set_exploration_type(InteractionType.DETERMINISTIC),
            ):
                td = collector_policy(td)
                action = td.get("action")
                if action is None:
                    raise KeyError(
                        "Collector output is missing the top-level 'action' tensor."
                    )
                action[REFERENCE_ENV_ID].zero_()
                td = env.step(td)
                # A done env already shows its next episode: stop before reading it.
                policy_done = bool(td["next", "done"][POLICY_ENV_ID].any().item())
                if not policy_done:
                    _apply_reference_replay(base_env)
                if tracking_metrics is not None and not policy_done:
                    tracking_metrics.record()
                if reference_body_markers is not None and not policy_done:
                    _update_reference_body_markers(
                        base_env,
                        reference_body_markers,
                        target_env_id=POLICY_ENV_ID,
                    )
                replay_root_pos_w = base_env.scene["robot"].data.root_pos_w.torch[
                    REFERENCE_ENV_ID
                ]
                _set_comparison_camera(base_env, reference_root_pos_w=replay_root_pos_w)
                _update_role_markers(
                    base_env, role_markers, reference_root_pos_w=replay_root_pos_w
                )
                td = step_mdp(
                    td, exclude_reward=True, exclude_done=False, exclude_action=True
                )

            timestep += 1
            if rollout_step_limit is not None and timestep >= rollout_step_limit:
                print(
                    f"[INFO] Stopping comparison after step limit: {rollout_step_limit}."
                )
                break

            if policy_done:
                print(
                    f"[INFO] Stopping comparison because env 1 ended at step {timestep}."
                )
                break
            if int(base_env.g1_cursor()[1][POLICY_ENV_ID].item()) >= last_frame:
                print(
                    "[INFO] Stopping comparison because env 1 reference ended "
                    f"at step {timestep}."
                )
                break

            if args_cli.real_time and dt is not None:
                sleep_time = dt - (time.time() - start_time)
                if sleep_time > 0:
                    time.sleep(sleep_time)

        if item_video_recorder is not None:
            item_video_recorder.close()

        result = {
            "trajectory_rank": loaded_rank,
            "motion": motion,
            "start_step": loaded_step,
        }
        if tracking_metrics is not None:
            result["summary"] = tracking_metrics.summary(dt)
            result["per_step"] = {
                "root_height_m": tracking_metrics.root_height,
                "joint_pos_mae_rad": tracking_metrics.joint_pos_mae,
                "ee_xyz_error_m": tracking_metrics.ee_xyz_error,
                "mpjpe_local_m": tracking_metrics.mpjpe_local_m,
                "mpjpe_global_m": tracking_metrics.mpjpe_global_m,
            }
        trajectory_results.append(result)

    if args_cli.metrics_json is not None:
        import json

        payload = {
            "checkpoint": checkpoint_path,
            "task": args_cli.task,
            "physics_cfg": type(env_cfg.sim.physics).__name__,
            "seed": args_cli.seed,
            "trajectories": trajectory_results,
        }
        metrics_path = Path(args_cli.metrics_json).expanduser().resolve()
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        for result in trajectory_results:
            print(
                "POLICY_TRACKING_SUMMARY "
                + json.dumps(
                    {
                        "trajectory_rank": result["trajectory_rank"],
                        "motion": result["motion"],
                        **result["summary"],
                    },
                    sort_keys=True,
                )
            )
        print(f"[INFO] Policy tracking metrics written to {metrics_path}")

    env.close()
    if video_dir is not None:
        retained_videos = sorted(video_dir.glob("*.mp4"))
        if not retained_videos:
            raise RuntimeError(
                f"Video recording completed without an MP4 in {video_dir}."
            )
        for video_path in retained_videos:
            print(f"[INFO] Retained video: {video_path.resolve()}")


if __name__ == "__main__":
    # Print and flush BEFORE `simulation_app.close()`, and carry a real exit
    # code. Kit's close() terminates the process itself, discarding any pending
    # traceback and returning 0, so a render that died during env construction
    # was indistinguishable from one that wrote every video -- it just silently
    # produced no MP4. Same fix as `evaluate_checkpoint.py`.
    _exit_code = 0
    try:
        main()
    except BaseException:
        import traceback as _traceback

        _traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        sys.stdout.flush()
        _exit_code = 1
    finally:
        simulation_app.close()
    sys.exit(_exit_code)
