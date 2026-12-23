#!/usr/bin/env python3
# ruff: noqa: E402
"""Evaluate a tracker checkpoint against G1 reference motion."""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from typing import Any

from imitationlab.runners.runtime_bootstrap import (
    assert_kit_not_loaded,
    config_contains_type_name,
    install_kit_import_guard,
)

# A non-rendering Newton evaluation needs the same import boundary as training.
# AppLauncher always starts Kit, even when physics=newton_mjwarp was requested.
strict_kitless = "--assert-kitless" in sys.argv
if strict_kitless:
    install_kit_import_guard()
from imitationlab.evaluation.reset_logs import ResetLogRecorder
from imitationlab.runners.registry import DEFAULT_TASK
from imitationlab.evaluation.video_capture import (
    VideoCapture,
    aim_camera_at_robot,
    attach_video_capture,
    clip_prefix_for_label,
)
from imitationlab.runners.launch_compat import (
    add_launcher_args,
    hydra_task_config,
    run_then_close,
)
from imitationlab.evaluation.validation.backend_determinism import (
    RANDOMIZATION_PROFILES,
    apply_randomization_profile,
)
from imitationlab.evaluation.motion_candidate_screen import (
    build_env_rank_assignment,
)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--assert-kitless",
    action="store_true",
    help="Require Newton evaluation without Omniverse Kit.",
)
parser.add_argument("--task", type=str, default=DEFAULT_TASK)
parser.add_argument(
    "--algo",
    "--algorithm",
    dest="algorithm",
    type=str.upper,
    default="PPO",
    choices=[
        "PPO",
        "MBRL",
    ],
)
parser.add_argument("--checkpoint", type=Path, default=None)
parser.add_argument("--output-json", type=Path, default=None)
# Score several checkpoints of ONE arm in a single process. The interface is
# fixed by the arm, so only the policy weights change between cells, and one
# Isaac Sim start then serves the whole budget axis instead of one start per
# checkpoint. `--trajectory-ranks` pins env i to rank_table[i], a pure function
# of env id, so every cell resets onto the same clips and the rows stay
# comparable; the loop asserts that. `--checkpoints` and `--output-jsons` are
# parallel lists of equal length.
parser.add_argument("--checkpoints", type=Path, nargs="+", default=None)
parser.add_argument("--output-jsons", type=Path, nargs="+", default=None)
# Off by default. Every (--checkpoints[b], --output-jsons[b]) pair is one block
# of len(--trajectory-ranks) envs, all in one simulator: env b * C + c plays
# rank c under block b's checkpoint (evaluation/grouped_eval.py, NDM Gym's
# evaluate_group). A checkpoint listed twice is two repeats. MBRL only;
# --num-envs must be C times the number of blocks.
parser.add_argument("--grouped", action="store_true", default=False)
# With --grouped only: the seed index of every block, parallel to --checkpoints,
# recorded as metadata.grouped.seed_index (eval_checkpoint_tree passes the index
# that names each row's folder and file).
parser.add_argument("--grouped-seed-indices", type=int, nargs="+", default=None)
parser.add_argument("--output-csv", type=Path, default=None)
parser.add_argument(
    "--append-csv",
    action="store_true",
    default=False,
    help="Append to --output-csv instead of replacing it.",
)
parser.add_argument("--label", type=str, default="")
parser.add_argument("--command-space", type=str, default=None)
parser.add_argument(
    "--skill-encoder-source",
    type=str,
    default="auto",
    choices=("auto", "checkpoint", "pretrained"),
    help=(
        "Which skill encoder drives the rollout. 'auto' prefers the encoder "
        "embedded in the tracker checkpoint when one is present -- the only "
        "correct choice for an arm trained with hl_skill_finetune_enabled=true "
        "-- and falls back to the pretrained file otherwise. 'pretrained' "
        "forces the encoder file named by the configuration and will "
        "MIS-SCORE a co-trained arm. The resolved choice is recorded in the "
        "summary."
    ),
)
parser.add_argument(
    "--untrained-policy",
    action="store_true",
    default=False,
    help=(
        "Score the freshly initialized agent instead of a checkpoint: the "
        "actor weights are the training start (seeded by --seed), while the "
        "command interface, including a pretrained skill encoder, is built "
        "exactly as for a trained cell. Requires --output-json and no "
        "--checkpoint. Gives the frame-0 point of a convergence curve."
    ),
)
parser.add_argument(
    "--policy-only-checkpoint",
    action="store_true",
    default=False,
    help=(
        "Strict-load only policy_state_dict. Required when evaluating a frozen "
        "vanilla actor independently of training-only critic/optimizer shapes."
    ),
)
parser.add_argument(
    "--low-level-command-mode",
    choices=("native", "streamed_vanilla"),
    default="native",
    help=(
        "streamed_vanilla treats --command-space as a full-body planner target "
        "but executes its current slot with the unchanged vanilla tracker."
    ),
)
parser.add_argument("--command-past-steps", type=int, default=None)
parser.add_argument("--command-future-steps", type=int, default=None)
parser.add_argument(
    "--command-observation-source",
    choices=["reference", "planner_oracle", "planner"],
    default=None,
)
parser.add_argument(
    "--planner-mode",
    choices=["none", "reference", "hold_current", "noisy_reference", "zero"],
    default="none",
    help=(
        "External planner publisher used with command_observation_source=planner. "
        "'reference' publishes the exact oracle command through the planner API; "
        "'hold_current' repeats the current command frame over the horizon; "
        "'noisy_reference' adds Gaussian noise to the oracle command; "
        "'zero' publishes zero commands."
    ),
)
parser.add_argument(
    "--planner-update-interval",
    type=int,
    default=1,
    help="Publish a new planner command every N policy steps; larger values hold the previous command.",
)
parser.add_argument(
    "--planner-noise-std",
    type=float,
    default=0.0,
    help="Gaussian noise std for --planner-mode noisy_reference.",
)
parser.add_argument(
    "--motion-manifest",
    type=Path,
    default=None,
    help="Optional manifest used to condition evaluation on a motion set.",
)
parser.add_argument(
    "--motion-name",
    type=str,
    default=None,
    help="Optional single motion name to evaluate from the manifest.",
)
parser.add_argument(
    "--trajectory-rank",
    type=int,
    default=None,
    help=(
        "Optional exact trajectory rank in the loaded dataset. Unlike "
        "--motion-name, this preserves the full-store data path and is useful "
        "for reproducing one row from a large parallel evaluation."
    ),
)
parser.add_argument(
    "--trajectory-ranks",
    type=int,
    nargs="+",
    default=None,
    help=(
        "Exact trajectory ranks to evaluate in one process. num_envs must be a "
        "multiple of the rank count; each rank receives an equal, stable block "
        "of environments across asynchronous resets."
    ),
)
parser.add_argument(
    "--keep-obs-noise",
    action="store_true",
    help=(
        "Keep the environment's observation corruption (the training-time "
        "uniform noise on the proprio terms) instead of switching it off for "
        "the evaluation. Off is the board protocol; on reproduces what the "
        "policy sees under sensor noise, e.g. for dither comparisons against "
        "the plant."
    ),
)
parser.add_argument(
    "--dump-trace",
    type=Path,
    default=None,
    help=(
        "Write a per-step NPZ trace of one environment: raw robot state, the "
        "reference cursor, every policy observation term and the action."
    ),
)
parser.add_argument(
    "--dump-trace-env",
    type=int,
    default=0,
    help="Environment index recorded by --dump-trace.",
)
parser.add_argument(
    "--root-trace",
    type=Path,
    default=None,
    help=(
        "Write a per-step NPZ of every environment's robot and reference root "
        "pose and MPJPE-L/G (evaluation.root_tracking_trace), for root-error-"
        "over-time curves and root paths. Single checkpoint only."
    ),
)
parser.add_argument(
    "--root-trace-joints",
    action="store_true",
    default=False,
    help="Also store robot and reference joint positions in --root-trace.",
)
parser.add_argument(
    "--dataset-path",
    type=Path,
    default=None,
    help="Optional zarr dataset/cache path. Useful on clusters where /tmp is small.",
)
parser.add_argument("--num-envs", type=int, default=128)
parser.add_argument("--steps", type=int, default=1000)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--reset-schedule", type=str, default="sequential")
parser.add_argument("--reference-start-frame", type=int, default=0)
parser.add_argument(
    "--debug-compare-command-sources",
    action="store_true",
    default=False,
    help="Compare reference, planner_oracle, and planner observation tensors, then exit.",
)
parser.add_argument(
    "--certify-streamed-vanilla-equivalence",
    action="store_true",
    default=False,
    help=(
        "Verify that oracle full-body chunk slots and deterministic actions match "
        "direct vanilla commands across every held-command phase, then exit."
    ),
)
parser.add_argument("--equivalence-steps", type=int, default=20)
parser.add_argument("--equivalence-atol", type=float, default=5.0e-5)
parser.add_argument("--refresh-zarr-dataset", action="store_true", default=False)
parser.add_argument(
    "--keep-after-done",
    action="store_true",
    default=False,
    help="Keep collecting after envs report done/truncated; otherwise ignore later steps.",
)
parser.add_argument(
    "--enable-observation-corruption",
    action="store_true",
    default=False,
    help="Leave policy observation corruption enabled during evaluation.",
)
parser.add_argument(
    "--task-reset-selection",
    action="store_true",
    default=False,
    help=(
        "Keep the task's own reference reset selection (sampler, schedule and "
        "start frames) instead of pinning a start frame and schedule. With "
        "--keep-after-done, --keep-obs-noise, --preserve-episode-length and "
        "--randomization all this runs the checkpoint in its training env."
    ),
)
parser.add_argument(
    "--record-reset-logs",
    action="store_true",
    default=False,
    help=(
        "Record extras['log'] Episode_Reward/*, Episode_Termination/* and "
        "Metrics/* on every reset step and report their means over the second "
        "half of the rollout (the quantities a training run logs)."
    ),
)
parser.add_argument(
    "--preserve-episode-length",
    action="store_true",
    default=False,
    help="Do not extend env.episode_length_s to cover --steps.",
)
parser.add_argument(
    "--agent-entry-point",
    type=str,
    default=None,
    help=(
        "Agent config entry point to build the network from, e.g. "
        "ppo_cfg_entry_point. Must match what the checkpoint was "
        "TRAINED with: the tuned recipe changes widths and activations, so "
        "loading a tuned checkpoint under the default contract fails on a "
        "state-dict mismatch. Defaults to the task's algorithm entry point."
    ),
)
parser.add_argument(
    "--randomization",
    type=str,
    default="none",
    choices=RANDOMIZATION_PROFILES,
    help=(
        "Which domain-randomization families stay live. Default 'none' is the "
        "TRACKING-FIDELITY protocol: MPJPE should measure how well the policy "
        "tracks, not how hard it was pushed, and reset randomization alone "
        "contributes ~39 mm at frame 0 on the G1's 14-body set. 'no_push' keeps "
        "startup and reset randomization but removes only the interval push. "
        "Use 'all' to keep the interval push for robustness evaluation. The "
        "chosen profile is recorded in the output."
    ),
)
parser.add_argument(
    "--action-sampling",
    type=str,
    default="mode",
    choices=("mode", "stochastic"),
    help=(
        "How actions are drawn during the rollout. Default 'mode' is the "
        "protocol: a checkpoint is judged on the policy it would deploy. "
        "'stochastic' samples from the action distribution the way TRAINING "
        "does, and exists only to explain the train/eval metric gap -- it is "
        "NOT a protocol option and must not be used to report a score. The "
        "equivalence certificate stays deterministic either way, since its "
        "whole purpose is a bit-comparison. Recorded in the output."
    ),
)
parser.add_argument(
    "--disable-early-terminations",
    action="store_true",
    default=False,
    help=(
        "Full-horizon diagnostic: switch the env's terminations off, so MPJPE is "
        "scored up to the end of each reference clip instead of a "
        "termination-truncated rollout. Diagnostic only -- this cannot satisfy "
        "oracle qualification, which requires the strict protocol."
    ),
)
parser.add_argument(
    "--fall-termination-height",
    type=float,
    default=None,
    help=(
        "Install a base_too_low termination (torso_link height below this many "
        "metres; the G1 default term uses 0.4): the M3 fall test, for "
        "protocols that switch the tracking-error terminations off. The task's "
        "terminations have no base_too_low, so without this flag such a "
        "protocol cannot fail."
    ),
)
parser.add_argument(
    "--video",
    action="store_true",
    default=False,
    help=(
        "Record the rollout to MP4 from a headless Newton GL visualizer. "
        "Recording is far slower than headless evaluation, so pair it with a "
        "small --num-envs and pinned --trajectory-ranks; the metrics it writes "
        "are still the protocol's, so a recorded run stays comparable. The "
        "absolute clip path is printed when the run ends."
    ),
)
parser.add_argument(
    "--action-lowpass-alpha",
    type=float,
    default=1.0,
    help=(
        "First-order low-pass on the action at INFERENCE: "
        "a_t <- (1 - alpha) * a_{t-1} + alpha * pi(s_t). 1.0 is off. The "
        "filter runs BEFORE the action metrics and before env.step, so "
        "action_delta_l2 measures what the actuator received; per-environment "
        "state is re-seeded on reset so no filter memory crosses an episode."
    ),
)
parser.add_argument("--command-stats-width", type=int, default=66)
parser.add_argument(
    "--command-stats-json",
    type=Path,
    default=None,
    help=(
        "Write per-dimension statistics of the PUBLISHED command to this path: "
        "min, max, mean, std and absolute quantiles over every live step. Use "
        "it to place a quantizer's levels over the range the encoder actually "
        "occupies -- FSQ's tanh bound assumes unit scale and saturates outside "
        "it."
    ),
)
parser.add_argument("--video-dir", type=Path, default=None)
parser.add_argument("--video-length", type=int, default=600)
parser.add_argument(
    "--video-follow-env",
    type=int,
    default=None,
    help=(
        "Chase the robot of this environment with the recording camera "
        "(offset from the robot root, aimed before every step) instead of the "
        "static world view."
    ),
)
add_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

sys.argv = [sys.argv[0]] + hydra_args
simulation_context = contextlib.ExitStack()
simulation_app = None
if not strict_kitless:
    from isaaclab.app import AppLauncher

    simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import imitationlab.envs.isaaclab.tasks  # noqa: F401
import isaaclab_tasks  # noqa: F401
import torch
from imitationlab.envs.isaaclab.contracts import mpjpe_local_global
from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
)
from imitationlab.runners.registry import resolve_agent_cfg_entry_point
from imitationlab.envs.isaaclab.envs.torchrl_adapter import (
    IsaacLabWrapper,
    attach_terminal_obs_reader,
)
from imitationlab.envs.isaaclab.task_model.g1_kinematics import (
    G1_EE_BODY_NAMES,
    G1_ISAACLAB_JOINT_NAMES,
    G1_TRACKED_BODY_NAMES,
)
from imitationlab.evaluation.closed_loop_metrics import quat_angle
from imitationlab.evaluation.env_access import (
    G1_FAILURE_TERMS,
    G1_TERMINATION_TERMS,
    G1EvalEnvProtocol,
    unwrap_imitation_env,
)
from imitationlab.algorithms import PPO, MBRL
from tensordict import TensorDictBase
from tensordict.nn import InteractionType
from torchrl.envs import Compose, RewardSum, StepCounter, TransformedEnv
from torchrl.envs.utils import set_exploration_type, step_mdp


from imitationlab.evaluation.policy import load_for_inference
from imitationlab.runners.provenance.evaluation_metadata import (
    interval_event_metadata,
)
from imitationlab.runners.env_binding import apply_motion_data, bind_env_config


ALGORITHM_CLASS_MAP = {
    "PPO": PPO,
    "MBRL": MBRL,
}


def _configured_step_dt(env_cfg: object) -> float | None:
    sim_cfg = getattr(env_cfg, "sim", None)
    sim_dt = float(getattr(sim_cfg, "dt", 0.0) or 0.0)
    decimation = int(getattr(env_cfg, "decimation", 1) or 1)
    if sim_dt > 0.0 and decimation > 0:
        return sim_dt * decimation
    return None


def _get_optional(
    td: TensorDictBase, key: str | tuple[str, ...]
) -> torch.Tensor | None:
    try:
        value = td.get(key)
    except KeyError:
        return None
    return value if isinstance(value, torch.Tensor) else None


def _optional_flat_tensor(
    td: TensorDictBase,
    key: str | tuple[str, ...],
    *,
    num_envs: int,
    default: float | bool,
) -> torch.Tensor:
    value = _get_optional(td, key)
    if value is None:
        return torch.full((num_envs,), default)

    flat = value.detach().reshape(-1).cpu()
    if flat.numel() == 1 and num_envs > 1:
        flat = flat.expand(num_envs)
    if flat.numel() < num_envs:
        raise RuntimeError(
            f"Expected at least {num_envs} values for tensordict key {key}, got {flat.numel()}."
        )
    return flat[:num_envs]


def _reject_unsupported_options() -> None:
    """Refuse the options that ``imitation-g1-v1`` has no surface for.

    The env has one explicit command and no per-term termination config, so the
    command-publication tools and the fall-height edit would change nothing.
    """
    requested = {
        "--low-level-command-mode": args_cli.low_level_command_mode != "native",
        "--policy-only-checkpoint": args_cli.policy_only_checkpoint,
        "--command-past-steps": args_cli.command_past_steps is not None,
        "--command-future-steps": args_cli.command_future_steps is not None,
        "--command-observation-source": args_cli.command_observation_source is not None,
        "--planner-mode": args_cli.planner_mode != "none",
        "--debug-compare-command-sources": args_cli.debug_compare_command_sources,
        "--certify-streamed-vanilla-equivalence": args_cli.certify_streamed_vanilla_equivalence,
        "--fall-termination-height": args_cli.fall_termination_height is not None,
    }
    used = [flag for flag, on in requested.items() if on]
    if used:
        raise ValueError(f"imitation-g1-v1 evaluation does not support {used}.")
    if args_cli.disable_early_terminations:
        conflicts = {
            "--keep-after-done": args_cli.keep_after_done,
            "--grouped": args_cli.grouped,
        }
        used = [flag for flag, on in conflicts.items() if on]
        if used:
            raise ValueError(f"--disable-early-terminations does not support {used}.")


def _disable_terminations(env_cfg: Any) -> None:
    if not hasattr(env_cfg, "terminations_enabled"):
        raise ValueError(
            "--disable-early-terminations needs an env config with "
            "`terminations_enabled`."
        )
    env_cfg.terminations_enabled = False


def _apply_g1_randomization(
    env_cfg: Any, profile: str, kept: dict[str, bool]
) -> dict[str, bool]:
    """Apply ``--randomization`` to the G1 switches, which are not event terms."""
    if not hasattr(env_cfg, "randomize_context"):
        return kept
    keep_context = profile in ("startup", "no_push", "all")
    keep_reset = profile in ("reset", "no_push", "all")
    if not keep_context:
        env_cfg.randomize_context = False
    if not keep_reset:
        env_cfg.reset_noise = False
    # The env has no push disturbance, whatever the profile asks for.
    return {"startup": keep_context, "reset": keep_reset, "push": False}


def _reference_end(base_env: G1EvalEnvProtocol, num_envs: int) -> torch.Tensor:
    """Envs whose cursor is on the last frame of their reference clip."""
    rank, frame = base_env.g1_cursor()
    last = base_env.g1_library.length.to(rank.device)[rank] - 1
    return (frame >= last)[:num_envs].cpu()


def _resolve_existing_body_names(
    requested_names: list[str] | tuple[str, ...],
) -> list[str]:
    names: list[str] = []
    for name in requested_names:
        if name not in G1_TRACKED_BODY_NAMES:
            print(f"[WARNING] Skipping untracked body metric target {name!r}.")
            continue
        names.append(str(name))
    return names


def _as_torch(value: Any) -> Any:
    """Cross the Newton/Isaac Lab 3.0 array boundary.

    Under the Newton backend ``robot.data.*`` returns a Warp-backed
    ``ProxyArray``. Arithmetic on it happens to work, so most expressions here
    were silently fine, but a ``torch.jit`` function such as
    ``quat_error_magnitude`` rejects it outright. The repo convention is the
    ``.torch`` view; PhysX already hands back real tensors, where this is a
    no-op.
    """
    return value.torch if hasattr(value, "torch") else value


def _skill_encoder_provenance(
    agent: Any,
    checkpoint_path: Any,
    *,
    source: str,
    map_location: Any,
) -> dict[str, Any] | None:
    """Say which skill encoder is actually driving the rollout, and pin it.

    An arm trained with `hl_skill_finetune_enabled=true` keeps updating its
    encoder during RL, so the encoder inside the tracker checkpoint is NOT the
    pretrained file the CLI points at -- 0.739 max abs divergence was measured
    on `fsq64_hold10_dyn`. Scoring such an arm against the pretrained file pairs
    a tracker with an encoder it never saw, which is why every `*_dyn` arm was
    excluded from every board.

    This reports the live encoder's distance to both candidates, so the answer
    is recorded rather than assumed, and lets the caller pin the choice.
    """
    import torch

    sampler = getattr(agent, "_hl_skill_command_sampler", None)
    encoder = getattr(sampler, "skill_encoder", None)
    if encoder is None:
        return None

    blob = torch.load(
        str(checkpoint_path), map_location=map_location, weights_only=False
    )
    embedded = None
    sampler_state = blob.get("hl_skill_command_sampler_state_dict")
    if isinstance(sampler_state, dict):
        embedded = sampler_state.get("skill_encoder_state_dict")

    def _max_abs_delta(state: dict[str, Any] | None) -> float | None:
        if not isinstance(state, dict):
            return None
        live = encoder.state_dict()
        worst = 0.0
        for key, value in state.items():
            other = live.get(key)
            if (
                other is None
                or not hasattr(value, "shape")
                or value.shape != other.shape
            ):
                return None
            # Cast before subtracting. A quantized encoder carries integer and
            # boolean buffers -- a VQ codebook's cluster counts and dead-code
            # mask -- and subtracting two bool tensors raises rather than
            # returning a delta, which took out the whole evaluation.
            delta = other.detach().cpu().float() - value.cpu().float()
            worst = max(worst, float(delta.abs().max()))
        return worst

    provenance: dict[str, Any] = {
        "requested_source": source,
        "checkpoint_carries_encoder": embedded is not None,
        "live_vs_checkpoint_encoder_max_abs": _max_abs_delta(embedded),
    }

    if source == "checkpoint" or (source == "auto" and embedded is not None):
        if embedded is None:
            raise ValueError(
                f"{checkpoint_path} carries no embedded skill encoder; "
                "--skill-encoder-source checkpoint cannot be satisfied."
            )
        encoder.load_state_dict(embedded)
        provenance["resolved_source"] = "checkpoint"
    else:
        provenance["resolved_source"] = "pretrained_file"
    provenance["post_load_vs_checkpoint_max_abs"] = _max_abs_delta(embedded)
    return provenance


def _tracking_metrics(
    base_env: G1EvalEnvProtocol,
    *,
    tracked_body_names: list[str],
    ee_body_names: list[str],
) -> tuple[dict[str, torch.Tensor], tuple[torch.Tensor, torch.Tensor] | None]:
    """Errors of the live state against the reference frame at the env's cursor.

    Both sides are relative to the env origin, with world axes and link-origin
    velocities (the 71-D state layout of ``G1ReferenceLibrary``).
    """
    robot_data = base_env.scene["robot"].data
    state = base_env.g1_state()
    rank, frame = base_env.g1_cursor()
    reference = base_env.g1_library.ref_state(rank, frame)

    root_pos, root_pos_ref = state[:, :3], reference[:, :3]
    root_pos_error = root_pos - root_pos_ref
    root_lin_vel_error = state[:, 7:10] - reference[:, 7:10]
    root_ang_vel_error = state[:, 10:13] - reference[:, 10:13]

    metrics = {
        "root_pos_xy_error_m": torch.linalg.vector_norm(root_pos_error[:, :2], dim=-1),
        "root_pos_xyz_error_m": torch.linalg.vector_norm(root_pos_error, dim=-1),
        "root_height_error_m": root_pos_error[:, 2].abs(),
        "root_ori_error_rad": quat_angle(state[:, 3:7], reference[:, 3:7]),
        "root_lin_vel_rmse_mps": torch.sqrt(
            torch.mean(root_lin_vel_error.square(), dim=-1)
        ),
        "root_ang_vel_rmse_radps": torch.sqrt(
            torch.mean(root_ang_vel_error.square(), dim=-1)
        ),
        "joint_pos_rmse_rad": torch.sqrt(
            torch.mean((state[:, 13:42] - reference[:, 13:42]).square(), dim=-1)
        ),
        "joint_vel_rmse_radps": torch.sqrt(
            torch.mean((state[:, 42:71] - reference[:, 42:71]).square(), dim=-1)
        ),
    }

    live = base_env.g1_body_state_w()
    target = base_env.g1_reference_body_state_w()

    def select(part: torch.Tensor, names: list[str]) -> torch.Tensor:
        return part[:, [G1_TRACKED_BODY_NAMES.index(name) for name in names]]

    tracked_body_lin_vel: tuple[torch.Tensor, torch.Tensor] | None = None
    if tracked_body_names:
        actual_pos, actual_quat, actual_lin_vel, actual_ang_vel = (
            select(part, tracked_body_names) for part in live
        )
        ref_pos, ref_quat, ref_lin_vel, ref_ang_vel = (
            select(part, tracked_body_names) for part in target
        )
        tracked_pos_error = torch.linalg.vector_norm(actual_pos - ref_pos, dim=-1)
        tracked_ori_error = quat_angle(actual_quat, ref_quat)
        tracking_mpjpe_m, tracking_mpjpe_g_m = mpjpe_local_global(
            actual_pos, root_pos, ref_pos, root_pos_ref
        )
        body_lin_vel_error = torch.linalg.vector_norm(
            actual_lin_vel - ref_lin_vel, dim=-1
        ).mean(dim=-1)
        body_ang_vel_error = torch.linalg.vector_norm(
            actual_ang_vel - ref_ang_vel, dim=-1
        ).mean(dim=-1)
        metrics["tracked_body_pos_error_m"] = tracked_pos_error.mean(dim=-1)
        metrics["tracked_body_ori_error_rad"] = tracked_ori_error.mean(dim=-1)
        metrics["tracked_body_lin_vel_error_mps"] = body_lin_vel_error
        metrics["tracked_body_ang_vel_error_radps"] = body_ang_vel_error
        metrics["tracking_mpjpe_m"] = tracking_mpjpe_m
        metrics["tracking_mpjpe_mm"] = tracking_mpjpe_m * 1000.0
        metrics["tracking_mpjpe_g_m"] = tracking_mpjpe_g_m
        metrics["tracking_mpjpe_g_mm"] = tracking_mpjpe_g_m * 1000.0
        metrics["tracking_velocity_distance_mps"] = body_lin_vel_error
        tracked_body_lin_vel = (actual_lin_vel.detach(), ref_lin_vel.detach())

    # Joint-limit behaviour (2026-09-14), reference-free. The plant's
    # non-fall failures are joints driven past their stop; the 4096 board had
    # no measure of it. `joint_limit_excess_rad`: max over joints of how far
    # the measured position sits past its soft limit this step (0 inside).
    # `joint_limit_guard_frac`: 1 when any joint is past the soft limit by
    # more than the plant writer's 0.1 rad guard margin, so the mean over
    # steps is the fraction of steps the plant would have faulted on.
    # `joint_limit_push_nm`: applied PD torque still driving an offending
    # joint outward, summed over joints (the `joint_limit_push` reward).
    joint_pos = _as_torch(robot_data.joint_pos)
    soft_limits = _as_torch(robot_data.soft_joint_pos_limits)
    excess = torch.maximum(
        (joint_pos - soft_limits[..., 1]).clamp(min=0.0),
        (soft_limits[..., 0] - joint_pos).clamp(min=0.0),
    )
    metrics["joint_limit_excess_rad"] = excess.max(dim=-1).values
    metrics["joint_limit_guard_frac"] = (excess > 0.1).any(dim=-1).to(joint_pos.dtype)
    applied_torque = getattr(robot_data, "applied_torque", None)
    if applied_torque is not None:
        torque = _as_torch(applied_torque)
        push = torch.where(
            joint_pos > soft_limits[..., 1],
            torque.clamp(min=0.0),
            torch.zeros_like(torque),
        ) + torch.where(
            joint_pos < soft_limits[..., 0],
            (-torque).clamp(min=0.0),
            torch.zeros_like(torque),
        )
        metrics["joint_limit_push_nm"] = push.sum(dim=-1)

    if ee_body_names:
        actual_ee, actual_ee_quat = (select(part, ee_body_names) for part in live[:2])
        ref_ee, ref_ee_quat = (select(part, ee_body_names) for part in target[:2])
        metrics["ee_pos_error_m"] = torch.linalg.vector_norm(
            actual_ee - ref_ee, dim=-1
        ).mean(dim=-1)
        metrics["ee_ori_error_rad"] = quat_angle(actual_ee_quat, ref_ee_quat).mean(
            dim=-1
        )
        # Root-relative EE, the counterpart of MPJPE-L. `ee_pos_error_m` is
        # WORLD frame, and measurement shows it tracks root position almost
        # 1:1 -- so it answers "how far is the hand from where it should be in
        # the world", which is mostly a drift question. This answers the
        # different question "is the hand in the right place relative to the
        # body", which is what a wrist-specific reward could actually move.
        # Without the split, a drift fix and an articulation fix are
        # indistinguishable in the reported number.
        metrics["ee_pos_error_local_m"] = torch.linalg.vector_norm(
            (actual_ee - root_pos[:, None, :]) - (ref_ee - root_pos_ref[:, None, :]),
            dim=-1,
        ).mean(dim=-1)

    return metrics, tracked_body_lin_vel


class _TraceDumper:
    """Per-step record of one environment for the Embodied-Control replay.

    Everything the deployment runtime would have to reproduce from the robot
    state alone is stored next to what Isaac actually produced from it: the
    reference cursor, the observation terms and the action. Body poses are
    world-frame XYZW, the Isaac Lab 3.0 convention.
    """

    def __init__(
        self, path: Path, base_env: G1EvalEnvProtocol, *, env_index: int
    ) -> None:
        self.path = Path(path)
        self.base_env = base_env
        self.env_index = int(env_index)
        self.rows: dict[str, list] = {}
        self.static: dict[str, object] = {}
        asset = base_env.scene["robot"]
        data = asset.data
        self.static["joint_names"] = list(data.joint_names)
        self.static["body_names"] = list(data.body_names)
        self.static["default_joint_pos"] = (
            _as_torch(data.default_joint_pos)[self.env_index].detach().cpu().numpy()
        )
        self.static["env_index"] = self.env_index

    def _push(self, key: str, value: object) -> None:
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        self.rows.setdefault(key, []).append(value)

    def capture(self, td: object, step_index: int) -> None:
        e = self.env_index
        base_env = self.base_env
        self._push("step", int(step_index))
        asset = base_env.scene["robot"]
        data = asset.data
        self._push("joint_pos", _as_torch(data.joint_pos)[e])
        self._push("joint_vel", _as_torch(data.joint_vel)[e])
        self._push("projected_gravity_b", _as_torch(data.projected_gravity_b)[e])
        self._push("root_ang_vel_b", _as_torch(data.root_ang_vel_b)[e])
        self._push("root_pos_w", _as_torch(data.root_pos_w)[e])
        self._push("root_quat_w", _as_torch(data.root_quat_w)[e])
        self._push("body_pos_w", _as_torch(data.body_pos_w)[e])
        self._push("body_quat_w", _as_torch(data.body_quat_w)[e])
        self._push("root_lin_vel_w", _as_torch(data.root_lin_vel_w)[e])
        self._push("root_ang_vel_w", _as_torch(data.root_ang_vel_w)[e])
        # What the actuators actually did with the previous action: the joint
        # position target the action term wrote, and the torque telemetry.
        for attr in (
            "joint_pos_target",
            "applied_torque",
            "computed_torque",
            "joint_acc",
        ):
            value = getattr(data, attr, None)
            if value is not None:
                self._push(attr, _as_torch(value)[e])
        rank, frame = base_env.g1_cursor()
        self._push("traj_rank", int(rank[e].item()))
        self._push("local_step", int(frame[e].item()))
        # Observation terms exactly as the actor consumed them.
        policy = td.get("policy", None)  # type: ignore[union-attr]
        if policy is not None and hasattr(policy, "keys"):
            for term in policy.keys():
                self._push(f"obs/{term}", policy.get(term)[e])
        elif policy is not None:
            self._push("obs/policy_flat", policy[e])
        action = td.get("action", None)  # type: ignore[union-attr]
        if action is not None:
            self._push("action", action.reshape(action.shape[0], -1)[e])

    def save(self) -> None:
        import numpy as np

        arrays: dict[str, object] = {}
        for key, values in self.rows.items():
            try:
                arrays[key] = np.stack([np.asarray(v) for v in values])
            except ValueError:
                arrays[key] = np.asarray(values, dtype=object)
        for key, value in self.static.items():
            arrays[f"static/{key}"] = np.asarray(value)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(self.path, **arrays)
        print(f"[TRACE] wrote {len(self.rows.get('step', []))} steps to {self.path}")


def _accumulate_metric(
    stats: dict[str, dict[str, float]],
    name: str,
    values: torch.Tensor,
    mask: torch.Tensor,
) -> None:
    values = values.detach()
    if values.ndim != 1:
        values = values.reshape(values.shape[0], -1).mean(dim=-1)
    selected = values[mask]
    if selected.numel() == 0:
        return
    selected_cpu = selected.float().cpu()
    item = stats.setdefault(name, {"sum": 0.0, "sumsq": 0.0, "count": 0.0})
    item["sum"] += float(selected_cpu.sum().item())
    item["sumsq"] += float(selected_cpu.square().sum().item())
    item["count"] += float(selected_cpu.numel())


def _finalize_metric_stats(
    stats: dict[str, dict[str, float]],
) -> dict[str, dict[str, float | int]]:
    finalized: dict[str, dict[str, float | int]] = {}
    for name, item in sorted(stats.items()):
        count = int(item["count"])
        if count <= 0:
            continue
        mean = item["sum"] / count
        variance = max(0.0, item["sumsq"] / count - mean * mean)
        finalized[name] = {
            "mean": mean,
            "std": variance**0.5,
            "count": count,
        }
    return finalized


def _tensor_mean_std(
    values: torch.Tensor, mask: torch.Tensor | None = None
) -> tuple[float, float]:
    values = values.detach().float().cpu()
    if mask is not None:
        values = values[mask.detach().cpu()]
    if values.numel() == 0:
        return float("nan"), float("nan")
    mean = float(values.mean().item())
    std = float(values.std(unbiased=False).item()) if values.numel() > 1 else 0.0
    return mean, std


def _delta_report(samples: list) -> dict:
    """Distribution of |command_t - command_{t-1}| per dimension.

    A quantizer with step `s` freezes any change below `s / 2`, so these
    quantiles are what decide the level count.
    """
    if not samples:
        return {}
    pooled = torch.cat(samples, dim=0)
    code = pooled[:, :64]
    flat = code.reshape(-1)
    out = {
        "rows": int(pooled.shape[0]),
        "mean_abs_delta": round(float(flat.mean()), 6),
        "median_abs_delta": round(float(flat.median()), 6),
    }
    for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99):
        out[f"q{int(q * 100)}"] = round(float(torch.quantile(flat, q)), 6)
    # Per-row L2 over the 64 code dimensions: the size of one command step.
    norms = torch.linalg.vector_norm(code, dim=-1)
    out["l2_median"] = round(float(norms.median()), 6)
    out["l2_q10"] = round(float(torch.quantile(norms, 0.1)), 6)
    out["l2_q90"] = round(float(torch.quantile(norms, 0.9)), 6)
    return out


def _json_default(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable.")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _flatten_summary(summary: dict[str, Any]) -> dict[str, object]:
    metadata = summary["metadata"]
    aggregate = summary["aggregate"]
    metrics = summary["metrics"]
    row: dict[str, object] = {}
    for key, value in metadata.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            row[key] = value
    for key, value in aggregate.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            row[key] = value
    for metric_name, metric_stats in metrics.items():
        row[f"{metric_name}_mean"] = metric_stats["mean"]
        row[f"{metric_name}_std"] = metric_stats["std"]
        row[f"{metric_name}_count"] = metric_stats["count"]
    return row


def _write_csv(summary: dict[str, Any], output_csv: Path, *, append: bool) -> None:
    output_csv = output_csv.expanduser().resolve()
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    row = _flatten_summary(summary)
    fieldnames = sorted(row)

    file_exists = output_csv.is_file()
    mode = "a" if append and file_exists else "w"
    if mode == "a":
        with output_csv.open("r", encoding="utf-8", newline="") as file:
            reader = csv.reader(file)
            existing_header = next(reader, None)
        if existing_header != fieldnames:
            raise ValueError(
                f"CSV header mismatch for append: {output_csv}. "
                "Use a new --output-csv or delete the old file."
            )

    with output_csv.open(mode, encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        if mode == "w":
            writer.writeheader()
        writer.writerow(row)
    print(f"[INFO] Wrote CSV row: {output_csv}")


def _validate_grouped_args(blocks: int) -> None:
    """``--grouped`` scores the plain replica rollout; refuse what it cannot do."""
    if args_cli.algorithm != "MBRL":
        raise ValueError("--grouped runs MBRL policies only.")
    if args_cli.checkpoints is None:
        raise ValueError(
            "--grouped takes --checkpoints and --output-jsons, one pair per block."
        )
    if args_cli.trajectory_ranks is None:
        raise ValueError(
            "--grouped needs --trajectory-ranks: they are the clips of every block."
        )
    clips = len(args_cli.trajectory_ranks)
    if int(args_cli.num_envs) != clips * blocks:
        raise ValueError(
            f"--grouped: --num-envs must be {clips} ranks x {blocks} blocks = "
            f"{clips * blocks}, got {args_cli.num_envs}."
        )
    from imitationlab.evaluation.grouped_eval import (  # noqa: PLC0415
        block_seed_indices,
    )

    block_seed_indices(args_cli.grouped_seed_indices, blocks)  # one per block
    refused = {
        "--keep-after-done": args_cli.keep_after_done,
        "--task-reset-selection": args_cli.task_reset_selection,
        "--video": args_cli.video,
        "--root-trace": args_cli.root_trace is not None,
        "--dump-trace": args_cli.dump_trace is not None,
        "--action-lowpass-alpha": float(args_cli.action_lowpass_alpha) != 1.0,
        "--command-stats-json": args_cli.command_stats_json is not None,
        "--record-reset-logs": args_cli.record_reset_logs,
        "--output-csv": args_cli.output_csv is not None,
        "--action-sampling stochastic": args_cli.action_sampling != "mode",
    }
    used = [flag for flag, on in refused.items() if on]
    if used:
        raise ValueError(f"--grouped does not support {used}.")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write, fsync and rename, so a reader never sees a partial summary."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, indent=2, default=_json_default) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def _packed_reference_metadata(env_cfg: Any) -> dict[str, str | None] | None:
    data = getattr(env_cfg, "data", None)
    directory = getattr(data, "reference_arrays_dir", None)
    if not directory:
        return None
    return {
        "directory": str(Path(directory).expanduser().resolve()),
        "persist_id": getattr(data, "persist_id", None),
    }


def _evaluate_grouped(
    env: TransformedEnv,
    base_env: G1EvalEnvProtocol,
    agent: Any,
    cells: list[tuple[Path, Path]],
    *,
    env_cfg: Any,
    agent_cfg: Any,
    motion_manifest: Path | None,
    reset_schedule: str,
    reference_selection_surface: str,
    randomization_kept: Any,
    command_space: str,
    tracked_body_names: list[str],
    ee_body_names: list[str],
) -> None:
    """``--grouped``: every block in one rollout, one JSON per block, then exit.

    Each distinct checkpoint is restored through the agent's inference load and
    its deployed actor copied, so a block acts exactly as a single run of its
    checkpoint would (``grouped_eval.BlockPolicy``). The rows are written and
    synced before the process ends with ``os._exit(0)``, skipping ``env.close()``
    and Kit's ``close()``: evaluator processes have printed "SimulationContext
    cleared" and then hung in that teardown, holding the GPU lock.
    """
    import copy  # noqa: PLC0415
    import time  # noqa: PLC0415

    from imitationlab.evaluation.grouped_eval import (  # noqa: PLC0415
        BlockAccumulator,
        BlockPolicy,
        block_seed_indices,
        block_slices,
        grouped_rank_assignment,
        policy_runs,
        rollout,
    )
    from imitationlab.algorithms.common.model_based.learner import (  # noqa: PLC0415
        ModelBasedPolicy,
    )
    from tensordict.nn import TensorDictModule  # noqa: PLC0415

    reference_arrays = _packed_reference_metadata(env_cfg)
    ranks = [int(rank) for rank in args_cli.trajectory_ranks]
    clips, blocks, num_envs = len(ranks), len(cells), int(args_cli.num_envs)
    checkpoints, runs = policy_runs([path for path, _ in cells])
    actors, bf16, residual, sensor_noise = [], [], [], []
    for path in checkpoints:
        print(f"[INFO] Loading checkpoint: {path}")
        load_for_inference(agent, path)
        deployed = agent.collector_policy.module
        if not isinstance(deployed, ModelBasedPolicy):
            raise TypeError(
                f"--grouped expects a ModelBasedPolicy, got {type(deployed).__name__}."
            )
        actors.append(copy.deepcopy(deployed.actor).eval())
        bf16.append(bool(deployed.bf16))
        residual.append(bool(deployed.residual))
        sensor_noise.append(getattr(deployed.task, "sensor_noise", None))
    if len(set(sensor_noise)) > 1:
        # The observation is computed once for every block by the shared task.
        raise ValueError(
            f"--grouped: the checkpoints differ in sensor_noise: {sensor_noise}."
        )
    policy_of_block = [0] * blocks
    for run in runs:
        for block in range(run.first, run.end):
            policy_of_block[block] = run.policy
    policy = TensorDictModule(
        BlockPolicy(agent.task, actors, runs, clips, bf16=bf16, residual=residual),
        in_keys=list(agent.collector_policy.in_keys),
        out_keys=["action"],
    )
    policy.eval()

    td = env.reset()
    observed = base_env.g1_cursor()[0][:num_envs].detach().cpu().long()
    if not torch.equal(
        observed, torch.as_tensor(grouped_rank_assignment(ranks, num_envs))
    ):
        raise RuntimeError("--grouped: the envs did not reset onto the block layout.")
    ordered_names = base_env.expert_trajectory_motion_names()
    motion_names = [
        ordered_names[rank]
        if 0 <= rank < len(ordered_names)
        else f"trajectory_rank_{rank}"
        for rank in ranks
    ]
    term_names = list(G1_TERMINATION_TERMS)
    tracking_failure_terms = list(G1_FAILURE_TERMS)
    acc = BlockAccumulator(
        num_envs,
        term_names,
        device=base_env.device,
        dt=float(getattr(base_env, "step_dt", 0.0) or 0.0),
    )
    print(
        f"[INFO] Starting grouped evaluation: {blocks} block(s) of {clips} envs "
        f"({num_envs} envs), {len(checkpoints)} checkpoint(s), steps={args_cli.steps}"
    )
    started = time.monotonic()
    taken = rollout(
        env,
        td,
        policy,
        acc,
        steps=int(args_cli.steps),
        read_terms=base_env.last_termination_terms,
        tracking=lambda: _tracking_metrics(
            base_env, tracked_body_names=tracked_body_names, ee_body_names=ee_body_names
        ),
    )
    rollout_seconds = time.monotonic() - started
    print(f"[INFO] grouped rollout: {taken} steps in {rollout_seconds:.1f} s")

    seed_indices = block_seed_indices(args_cli.grouped_seed_indices, blocks)
    for block, (span, (checkpoint_path, output_json)) in enumerate(
        zip(block_slices(blocks, clips), cells, strict=True)
    ):
        seed_index = seed_indices[block]
        result = acc.block_result(
            span,
            tracking_failure_terms=tracking_failure_terms,
            trajectory_ranks=ranks,
            motion_names=motion_names,
            max_steps=int(args_cli.steps),
        )
        policy_index = policy_of_block[block]
        metadata = {
            "label": output_json.stem,
            "video_dir": None,
            "action_lowpass_alpha": 1.0,
            "task": args_cli.task,
            "algorithm": args_cli.algorithm,
            "checkpoint": str(checkpoint_path),
            "untrained_policy": False,
            "motion_manifest": str(motion_manifest)
            if motion_manifest is not None
            else None,
            "reference_arrays": reference_arrays,
            "motion_name": args_cli.motion_name,
            "trajectory_rank": args_cli.trajectory_rank,
            "trajectory_ranks": args_cli.trajectory_ranks,
            "dataset_path": str(getattr(env_cfg, "dataset_path", "")),
            "command_space": command_space,
            "low_level_command_mode": "native",
            "low_level_command_space": command_space,
            "policy_only_checkpoint": False,
            "policy_command_mode": "reference",
            "low_level_tracker": None,
            "skill_encoder": None,
            "command_observation_source": "reference",
            "command_past_steps": 0,
            "command_future_steps": 0,
            "num_envs": clips,
            "steps_requested": int(args_cli.steps),
            "seed": agent_cfg.seed,
            "reset_schedule": reset_schedule,
            "reference_start_frame": int(args_cli.reference_start_frame),
            "keep_after_done": False,
            "observation_corruption_enabled": bool(
                args_cli.enable_observation_corruption
            ),
            "policy_observation_corruption_enabled": bool(env_cfg.observation_noise),
            "wrap_steps": bool(getattr(env_cfg, "wrap_steps", False)),
            "fall_termination_height": args_cli.fall_termination_height,
            "early_terminations_enabled": not bool(args_cli.disable_early_terminations),
            "reference_selection_surface": reference_selection_surface,
            "randomization_profile": args_cli.randomization,
            "randomization_kept": randomization_kept,
            "action_sampling": str(args_cli.action_sampling),
            "qualification_eligible": not bool(args_cli.disable_early_terminations),
            "time_out_enabled": not bool(args_cli.disable_early_terminations),
            "episode_length_extension_enabled": not bool(
                args_cli.preserve_episode_length
            ),
            "episode_length_s": float(getattr(env_cfg, "episode_length_s", -1.0)),
            "reward_clipping_enabled": False,
            "push_perturbation": interval_event_metadata(env_cfg, "push_robot"),
            "planner_mode": args_cli.planner_mode,
            "planner_update_interval": int(args_cli.planner_update_interval),
            "planner_noise_std": float(args_cli.planner_noise_std),
            "tracked_body_names": tracked_body_names,
            "ee_body_names": ee_body_names,
            "grouped": {
                "block": block,
                "blocks": blocks,
                "env_offset": span.start,
                "group_num_envs": num_envs,
                # The evaluation index that names this row (--seed + r of the
                # tree), or None when the caller passed no indices.
                "seed_index": seed_index,
                "policy_index": policy_index,
                "group_checkpoints": [str(path) for path in checkpoints],
                "actor_bf16": bf16[policy_index],
                "actor_residual": residual[policy_index],
                "sensor_noise": sensor_noise[policy_index],
                "rollout_steps": taken,
                "rollout_seconds": rollout_seconds,
            },
        }
        summary = {"reset_logs": None, "metadata": metadata, **result}
        target = output_json.expanduser().resolve()
        _write_json_atomic(target, summary)
        aggregate = result["aggregate"]
        print(f"[INFO] Wrote JSON summary: {target}")
        print(
            f"[RESULT] block={block} checkpoint={checkpoint_path.name} "
            f"seed_index={seed_index} "
            f"return_sum_mean={aggregate['return_sum_mean']:.4f} "
            f"terminated_rate={aggregate['terminated_rate']:.3f} "
            f"completed_tracking_success_rate={aggregate['completed_tracking_success_rate']:.3f}"
        )
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


agent_entry_point = args_cli.agent_entry_point or resolve_agent_cfg_entry_point(
    args_cli.task, args_cli.algorithm
)


@hydra_task_config(args_cli.task, agent_entry_point)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg):
    if args_cli.num_envs <= 0:
        raise ValueError("--num-envs must be positive.")
    if args_cli.steps <= 0:
        raise ValueError("--steps must be positive.")

    _reject_unsupported_options()

    if args_cli.seed == -1:
        args_cli.seed = random.randint(0, 10000)

    # One cell = one (checkpoint, output json) pair. `--checkpoint` keeps the
    # single-cell contract every existing launcher uses; `--checkpoints` adds
    # the budget axis in one process.
    if args_cli.untrained_policy:
        if args_cli.checkpoint is not None or args_cli.checkpoints is not None:
            raise ValueError("--untrained-policy takes no checkpoint.")
        if args_cli.output_json is None:
            raise ValueError("--untrained-policy requires --output-json.")
    elif (args_cli.checkpoint is None) == (args_cli.checkpoints is None):
        raise ValueError("Pass exactly one of --checkpoint or --checkpoints.")
    if args_cli.untrained_policy:
        cells = [(None, args_cli.output_json)]
    elif args_cli.checkpoints is not None:
        if args_cli.output_jsons is None or len(args_cli.output_jsons) != len(
            args_cli.checkpoints
        ):
            raise ValueError(
                "--checkpoints requires --output-jsons of the same length "
                f"({len(args_cli.checkpoints)} checkpoints)."
            )
        cells = [
            (path.expanduser().resolve(), out.expanduser().resolve())
            for path, out in zip(args_cli.checkpoints, args_cli.output_jsons)
        ]
    else:
        cells = [(args_cli.checkpoint.expanduser().resolve(), args_cli.output_json)]
    for path, _ in cells:
        if path is not None and not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
    if args_cli.grouped:
        _validate_grouped_args(len(cells))
    elif args_cli.grouped_seed_indices is not None:
        raise ValueError("--grouped-seed-indices needs --grouped.")
    if len(cells) > 1:
        # Both paths write one summary and stop, so they have no meaning for a
        # list of checkpoints; fail here rather than silently scoring only the
        # first cell.
        if args_cli.video:
            raise ValueError("--video takes a single --checkpoint.")
    checkpoint_path = cells[0][0]

    motion_manifest = (
        args_cli.motion_manifest.expanduser().resolve()
        if args_cli.motion_manifest is not None
        else None
    )
    if motion_manifest is not None and not motion_manifest.is_file():
        raise FileNotFoundError(f"Motion manifest not found: {motion_manifest}")

    if not hasattr(agent_cfg, "command_space"):
        # The task's PPO reads the env's flat ``features`` groups: no command channel.
        if list(getattr(agent_cfg.policy, "input_keys", ())) != [
            ("policy", "features")
        ]:
            raise TypeError(
                f"Agent config for {args_cli.algorithm} has no command_space field."
            )
        agent_cfg.command_space = "env_features"
    command_space = str(
        args_cli.command_space
        if args_cli.command_space is not None
        else getattr(agent_cfg, "command_space", "unknown")
    )
    agent_cfg.command_space = command_space
    # Same binding as training, so the checkpoint is scored against the input
    # keys it was trained on.
    bind_env_config(agent_cfg, env_cfg)

    env_cfg.scene.num_envs = int(args_cli.num_envs)
    if args_cli.video_follow_env is not None:
        follow = int(args_cli.video_follow_env)
        if not 0 <= follow < int(args_cli.num_envs):
            raise ValueError("--video-follow-env must index one of --num-envs.")
    env_cfg.seed = (
        args_cli.seed if args_cli.seed is not None else getattr(agent_cfg, "seed", None)
    )
    env_cfg.sim.device = (
        args_cli.device if args_cli.device is not None else env_cfg.sim.device
    )
    apply_motion_data(
        env_cfg,
        manifest=motion_manifest,
        cache_dir=(
            args_cli.dataset_path.expanduser().resolve()
            if args_cli.dataset_path is not None
            else None
        ),
        clips=(
            [str(args_cli.motion_name)] if args_cli.motion_name is not None else None
        ),
        cache_refresh=bool(args_cli.refresh_zarr_dataset),
        wrap_steps=False,
    )
    if args_cli.trajectory_rank is not None and args_cli.trajectory_ranks is not None:
        raise ValueError(
            "--trajectory-rank and --trajectory-ranks are mutually exclusive."
        )
    # ``pinned_ranks``: env i plays ranks[i % len(ranks)]; None plays clip
    # i % num_trajectories.
    pinned_ranks: list[int] | None = None
    if args_cli.trajectory_rank is not None:
        if args_cli.motion_name is not None:
            raise ValueError(
                "--trajectory-rank and --motion-name are mutually exclusive."
            )
        if int(args_cli.trajectory_rank) < 0:
            raise ValueError("--trajectory-rank must be non-negative.")
        pinned_ranks = [int(args_cli.trajectory_rank)]
    elif args_cli.trajectory_ranks is not None:
        if args_cli.motion_name is not None:
            raise ValueError(
                "--trajectory-ranks and --motion-name are mutually exclusive."
            )
        if args_cli.grouped:
            from imitationlab.evaluation.grouped_eval import (  # noqa: PLC0415
                grouped_rank_assignment,
            )

            assign = grouped_rank_assignment
        else:
            assign = build_env_rank_assignment
        pinned_ranks = [
            int(rank)
            for rank in assign(args_cli.trajectory_ranks, int(args_cli.num_envs))
        ]
    if args_cli.task_reset_selection:
        if pinned_ranks is not None:
            raise ValueError(
                "--task-reset-selection keeps the task's sampler; it does not "
                "combine with --trajectory-rank(s)."
            )
        reference_selection_surface = "task"
        reset_schedule = "task"
    else:
        if args_cli.reset_schedule not in ("sequential", "round_robin"):
            raise ValueError(
                "A pinned evaluation assigns clips by env index; --reset-schedule "
                "must be sequential or round_robin."
            )
        env_cfg.pinned_reset = True
        env_cfg.pinned_ranks = pinned_ranks
        env_cfg.pinned_start_frame = int(args_cli.reference_start_frame)
        reference_selection_surface = "pinned_reset"
        reset_schedule = (
            "custom" if pinned_ranks is not None else str(args_cli.reset_schedule)
        )
    if not (args_cli.enable_observation_corruption or args_cli.keep_obs_noise):
        env_cfg.observation_noise = False
    # Domain randomization was previously left entirely live here while
    # `sim2sim_backend_eval.py` disabled it by default, so the two tools
    # reported MPJPE in different regimes and neither number said which.
    randomization_kept = _apply_g1_randomization(
        env_cfg,
        args_cli.randomization,
        apply_randomization_profile(env_cfg, args_cli.randomization),
    )
    if args_cli.disable_early_terminations:
        _disable_terminations(env_cfg)
    step_dt = _configured_step_dt(env_cfg)
    if (
        step_dt is not None
        and hasattr(env_cfg, "episode_length_s")
        and not args_cli.preserve_episode_length
    ):
        current_episode_length_s = float(getattr(env_cfg, "episode_length_s"))
        required_episode_length_s = float(args_cli.steps + 2) * step_dt
        if current_episode_length_s < required_episode_length_s:
            env_cfg.episode_length_s = required_episode_length_s
            print(
                "[INFO] Extended env.episode_length_s for evaluation: "
                f"{current_episode_length_s:.3f} -> {required_episode_length_s:.3f}"
            )

    if args_cli.output_json is not None:
        output_root = args_cli.output_json.expanduser().resolve().parent
    else:
        # Validated above: an untrained cell always names its output file.
        assert checkpoint_path is not None
        output_root = checkpoint_path.parent / "evaluation"
    env_cfg.log_dir = str(output_root)

    agent_cfg.env.num_envs = int(args_cli.num_envs)
    agent_cfg.env.env_name = args_cli.task
    agent_cfg.seed = args_cli.seed if args_cli.seed is not None else agent_cfg.seed
    agent_cfg.collector.frames_per_batch *= env_cfg.scene.num_envs
    if hasattr(agent_cfg, "logger"):
        agent_cfg.logger.backend = ""
        agent_cfg.logger.log_dir = str(output_root / "agent_logs")
    if hasattr(agent_cfg, "device"):
        agent_cfg.device = env_cfg.sim.device
    video_capture: VideoCapture | None = None
    if args_cli.video:
        # The env records inside its own step call, so the recorder must be on
        # the config before gym.make.
        video_capture = attach_video_capture(
            env_cfg,
            output_dir=(
                args_cli.video_dir
                or output_root / "videos" / (args_cli.label or "eval")
            )
            .expanduser()
            .resolve(),
            video_length=int(args_cli.video_length),
            # Runs with different labels may share one --video-dir. The label
            # keeps their clips apart: <label>_0000.mp4.
            output_filename_prefix=clip_prefix_for_label(
                args_cli.label, default="eval"
            ),
        )
    video_dir: Path | None = video_capture.directory if video_capture else None
    if strict_kitless:
        from isaaclab.app import launch_simulation
        from imitationlab.runners.launch_compat import needs_kit

        if needs_kit(env_cfg, args_cli) or not config_contains_type_name(
            env_cfg, "NewtonCfg"
        ):
            raise RuntimeError(
                "--assert-kitless requires Newton with no Kit renderer or visualizer."
            )
        assert_kit_not_loaded()
        simulation_context.enter_context(launch_simulation(env_cfg, args_cli))
    raw_env = gym.make(args_cli.task, cfg=env_cfg)
    if isinstance(raw_env.unwrapped, DirectMARLEnv):
        raise NotImplementedError(
            "DirectMARLEnv is not supported for checkpoint evaluation."
        )

    env = IsaacLabWrapper(raw_env)
    env = attach_terminal_obs_reader(env)
    env = TransformedEnv(
        base_env=env,
        transform=Compose(RewardSum(), StepCounter(args_cli.steps + 2)),
    )
    base_env = unwrap_imitation_env(env)
    num_clips = int(base_env.g1_library.num_trajectories)
    if pinned_ranks is not None and max(pinned_ranks) >= num_clips:
        raise ValueError(
            f"A trajectory rank is outside the loaded dataset with {num_clips} "
            "trajectories."
        )
    trace_dumper: _TraceDumper | None = None
    if args_cli.dump_trace is not None:
        trace_dumper = _TraceDumper(
            args_cli.dump_trace,
            base_env,
            env_index=int(args_cli.dump_trace_env),
        )

    tracked_body_names = _resolve_existing_body_names(G1_TRACKED_BODY_NAMES)
    ee_body_names = _resolve_existing_body_names(G1_EE_BODY_NAMES)

    agent_class = ALGORITHM_CLASS_MAP[args_cli.algorithm]
    agent = agent_class(env=env, config=agent_cfg)
    if args_cli.grouped:
        # Writes one JSON per block and ends the process (no Kit teardown).
        _evaluate_grouped(
            env,
            base_env,
            agent,
            cells,
            env_cfg=env_cfg,
            agent_cfg=agent_cfg,
            motion_manifest=motion_manifest,
            reset_schedule=reset_schedule,
            reference_selection_surface=reference_selection_surface,
            randomization_kept=randomization_kept,
            command_space=command_space,
            tracked_body_names=tracked_body_names,
            ee_body_names=ee_body_names,
        )
    # One Isaac Sim start serves every cell: the arm fixes the interface, so
    # only the policy weights change between checkpoints.
    first_cell_ranks: torch.Tensor | None = None
    for cell_index, (checkpoint_path, output_json_target) in enumerate(cells):
        if checkpoint_path is None:
            print("[INFO] Untrained policy: scoring the initialized agent.")
        else:
            print(f"[INFO] Loading checkpoint: {checkpoint_path}")
        # A list of cells shares one `--label`, so the row is named after the
        # output file it lands in, the way the campaign launchers name theirs.
        cell_label = args_cli.label
        if len(cells) > 1:
            cell_label = (
                output_json_target.stem
                if output_json_target is not None
                else f"{args_cli.label or 'eval'}_cell{cell_index}"
            )
        skill_encoder_provenance: dict[str, Any] | None = None
        if checkpoint_path is None:
            # The agent above is the training start: random actor and critic
            # under the agent config's init, with the arm's command interface
            # (and pretrained encoder, when the route has one) already built.
            collector_policy = agent.collector_policy
            collector_policy.eval()
        else:
            load_for_inference(agent, checkpoint_path)
            skill_encoder_provenance = _skill_encoder_provenance(
                agent,
                checkpoint_path,
                source=str(args_cli.skill_encoder_source),
                map_location=env_cfg.sim.device,
            )
            if skill_encoder_provenance is not None:
                print(f"[INFO] skill encoder: {skill_encoder_provenance}")
            collector_policy = agent.collector_policy
            collector_policy.eval()

        num_envs = int(args_cli.num_envs)
        active = torch.ones(num_envs, dtype=torch.bool)
        reset_log_recorder = ResetLogRecorder() if args_cli.record_reset_logs else None
        survival_steps = torch.zeros(num_envs, dtype=torch.float32)
        return_sum = torch.zeros(num_envs, dtype=torch.float32)
        done_events = torch.zeros(num_envs, dtype=torch.float32)
        terminated_events = torch.zeros(num_envs, dtype=torch.float32)
        truncated_events = torch.zeros(num_envs, dtype=torch.float32)
        trajectory_ranks = torch.full((num_envs,), -1, dtype=torch.long)
        motion_names = [f"env_{env_id}" for env_id in range(num_envs)]
        termination_term_names = list(G1_TERMINATION_TERMS)
        termination_hits = {
            term_name: torch.zeros(num_envs, dtype=torch.bool)
            for term_name in termination_term_names
        }
        tracking_failure_term_names = list(G1_FAILURE_TERMS)
        metric_stats: dict[str, dict[str, float]] = {}
        per_env_tracking_metric_sums: dict[str, torch.Tensor] = {}
        per_env_tracking_metric_counts: dict[str, torch.Tensor] = {}
        previous_action: torch.Tensor | None = None
        command_stats = None
        if args_cli.command_stats_json is not None:
            width = int(args_cli.command_stats_width)
            command_stats = {
                "count": 0,
                "sum": torch.zeros(width),
                "sumsq": torch.zeros(width),
                "min": torch.full((width,), float("inf")),
                "max": torch.full((width,), float("-inf")),
                "sample": [],
                "delta_sample": [],
                "prev": None,
                "prev_live": None,
            }
        action_lowpass_alpha = float(args_cli.action_lowpass_alpha)
        if not 0.0 < action_lowpass_alpha <= 1.0:
            raise ValueError(
                f"--action-lowpass-alpha must be in (0, 1]; got {action_lowpass_alpha}."
            )
        filtered_action: torch.Tensor | None = None
        filter_valid: torch.Tensor | None = None
        previous_previous_action: torch.Tensor | None = None
        previous_body_lin_vel: tuple[torch.Tensor, torch.Tensor] | None = None
        previous_velocity_valid = torch.zeros(num_envs, dtype=torch.bool)
        previous_actual_acc: torch.Tensor | None = None
        previous_acc_valid = torch.zeros(num_envs, dtype=torch.bool)
        # Last active-step root drift per env: with the mean this gives the
        # drift ACCUMULATION ratio (final/mean ~1 = bounded servo, ~2 =
        # uncorrected linear drift). SONIC's rows carry the analogous
        # anchor_pos_err_final_m from the command term.
        final_root_drift = torch.zeros(num_envs, dtype=torch.float64)
        steps_executed = 0
        valid_transition_count = 0
        dt = float(getattr(base_env, "step_dt", 0.0) or 0.0)

        # The rollout steps the environment inside `torch.inference_mode()`, so
        # the expert data plane's reference-row buffers are allocated as
        # inference tensors during the FIRST cell. A later cell's reset writes
        # those same buffers with `index_copy_`, which torch refuses outside
        # inference mode. The first cell keeps today's exact reset so the
        # single-cell path is untouched.
        with contextlib.nullcontext() if cell_index == 0 else torch.inference_mode():
            td = env.reset()
        env_traj_rank = base_env.g1_cursor()[0]
        trajectory_ranks = env_traj_rank[:num_envs].detach().cpu().long().clone()
        ordered_motion_names = base_env.expert_trajectory_motion_names()
        if first_cell_ranks is None:
            first_cell_ranks = trajectory_ranks.clone()
        elif not torch.equal(trajectory_ranks, first_cell_ranks):
            raise RuntimeError(
                "Trajectory ranks changed between cells: cell "
                f"{cell_index} reset onto a different population, so its "
                "row is not comparable with the first cell's."
            )
        motion_names = [
            ordered_motion_names[int(rank)]
            if 0 <= int(rank) < len(ordered_motion_names)
            else f"trajectory_rank_{int(rank)}"
            for rank in trajectory_ranks.tolist()
        ]
        # DETERMINISTIC is the protocol. RANDOM exists only to reproduce the way
        # training draws actions, so the train/eval metric gap can be attributed
        # rather than argued about; see --action-sampling.
        action_sampling = str(args_cli.action_sampling)
        rollout_exploration_type = (
            InteractionType.RANDOM
            if action_sampling == "stochastic"
            else InteractionType.DETERMINISTIC
        )
        print(
            f"[INFO] Starting {action_sampling} evaluation: "
            f"num_envs={num_envs}, steps={args_cli.steps}, command_space={command_space}"
        )

        root_trace = None
        if args_cli.root_trace is not None:
            from imitationlab.evaluation.root_tracking_trace import (  # noqa: PLC0415
                RootTrackingTrace,
            )

            if len(cells) > 1 or bool((trajectory_ranks < 0).any()):
                raise ValueError(
                    "--root-trace needs a single checkpoint and a rank-pinned board."
                )
            root_trace = RootTrackingTrace(
                env_origins=_as_torch(base_env.scene.env_origins),
                trajectory_ranks=trajectory_ranks.tolist(),
                motion_names=list(motion_names),
                step_dt=float(base_env.step_dt),
                provenance={
                    "evaluator": "evaluate_checkpoint",
                    "checkpoint": str(checkpoint_path),
                    "label": str(cell_label or ""),
                    "seed": args_cli.seed,
                    "randomization": str(args_cli.randomization),
                    "reference_start_frame": int(args_cli.reference_start_frame),
                    "tracked_body_names": list(tracked_body_names),
                },
                joint_names=list(G1_ISAACLAB_JOINT_NAMES)
                if args_cli.root_trace_joints
                else None,
            )
            root_trace.capture(
                base_env,
                active=active.clone(),
                tracked_body_names=tracked_body_names,
                record_joints=bool(args_cli.root_trace_joints),
            )

        def _accumulate_per_env(
            metric_name: str, metric_values_cpu: torch.Tensor, mask: torch.Tensor
        ) -> None:
            values = metric_values_cpu.reshape(num_envs, -1).mean(dim=-1).double()
            valid = mask & torch.isfinite(values)
            if metric_name not in per_env_tracking_metric_sums:
                per_env_tracking_metric_sums[metric_name] = torch.zeros(
                    num_envs, dtype=torch.float64
                )
                per_env_tracking_metric_counts[metric_name] = torch.zeros(
                    num_envs, dtype=torch.int64
                )
            per_env_tracking_metric_sums[metric_name] += torch.where(
                valid, values, torch.zeros_like(values)
            )
            per_env_tracking_metric_counts[metric_name] += valid.to(torch.int64)

        for step_idx in range(int(args_cli.steps)):
            step_active = active.clone()
            if not bool(step_active.any()):
                break

            with (
                torch.inference_mode(),
                set_exploration_type(rollout_exploration_type),
            ):
                td = collector_policy(td)

            if trace_dumper is not None:
                with torch.inference_mode():
                    trace_dumper.capture(td, step_idx)

            if command_stats is not None:
                # The observation groups are nested, so the published command
                # is ("policy", "latent_command").
                published = td.get(("policy", "latent_command"), None)
                if published is not None:
                    flat = published.detach().reshape(num_envs, -1).float()
                    live = step_active.to(flat.device).reshape(-1)
                    if bool(live.any()):
                        rows = flat[live]
                        command_stats["count"] += int(rows.shape[0])
                        command_stats["sum"] = command_stats["sum"] + rows.sum(0).cpu()
                        command_stats["sumsq"] = (
                            command_stats["sumsq"] + rows.pow(2).sum(0).cpu()
                        )
                        command_stats["min"] = torch.minimum(
                            command_stats["min"], rows.min(0).values.cpu()
                        )
                        command_stats["max"] = torch.maximum(
                            command_stats["max"], rows.max(0).values.cpu()
                        )
                        # A bounded reservoir keeps the quantile estimate honest
                        # without holding every step of a 4096-env board.
                        if len(command_stats["sample"]) < 512:
                            command_stats["sample"].append(rows[:64].cpu())
                        # Per-step command CHANGE, the quantity a quantizer
                        # can freeze: a lattice removes dither only when the
                        # step exceeds it. Rows that just reset are excluded,
                        # since a new episode's first command is a jump, not
                        # dither.
                        prev = command_stats.get("prev")
                        if prev is not None:
                            usable = live & command_stats["prev_live"].to(live.device)
                            if bool(usable.any()):
                                delta = (flat - prev.to(flat.device))[usable].abs()
                                if len(command_stats["delta_sample"]) < 512:
                                    command_stats["delta_sample"].append(
                                        delta[:64].cpu()
                                    )
                        command_stats["prev"] = flat.detach().clone()
                        command_stats["prev_live"] = live.detach().clone()
            action = td.get("action")
            if action is None:
                raise RuntimeError("Policy did not write an 'action' tensor.")
            if action_lowpass_alpha < 1.0:
                raw = action.detach().reshape(num_envs, -1)
                if filtered_action is None:
                    filtered_action = raw.clone()
                    filter_valid = torch.ones(
                        num_envs, dtype=torch.bool, device=raw.device
                    )
                else:
                    blended = (
                        1.0 - action_lowpass_alpha
                    ) * filtered_action + action_lowpass_alpha * raw
                    # A row whose episode just reset has no usable history, so
                    # it takes the raw action and starts the filter afresh.
                    filtered_action = torch.where(
                        filter_valid.unsqueeze(-1), blended, raw
                    )
                    filter_valid = torch.ones_like(filter_valid)
                action = filtered_action.reshape(action.shape)
                td.set("action", action)
            action_2d = action.detach().reshape(num_envs, -1)
            action_l2 = torch.linalg.vector_norm(action_2d, dim=-1).cpu()
            _accumulate_metric(metric_stats, "action_l2", action_l2, step_active)
            # Per-environment too (2026-08-29): without it the action-space
            # measures exist only as board-wide all-transition means and can
            # never contribute to the success-only summary.
            _accumulate_per_env("action_l2", action_l2, step_active)
            action_cpu = action_2d.cpu()
            if previous_action is not None:
                action_delta_l2 = torch.linalg.vector_norm(
                    action_cpu - previous_action, dim=-1
                )
                _accumulate_metric(
                    metric_stats, "action_delta_l2", action_delta_l2, step_active
                )
                _accumulate_per_env("action_delta_l2", action_delta_l2, step_active)
                if dt > 0.0:
                    _accumulate_metric(
                        metric_stats,
                        "action_rate_l2",
                        action_delta_l2 / dt,
                        step_active,
                    )
                if previous_previous_action is not None:
                    # Reference-free second difference: buzz, not authority.
                    # A fast sustained move has a large first difference and a
                    # small second difference; per-step trembling has both.
                    action_jerk_l2 = torch.linalg.vector_norm(
                        action_cpu - 2.0 * previous_action + previous_previous_action,
                        dim=-1,
                    )
                    _accumulate_metric(
                        metric_stats, "action_jerk_l2", action_jerk_l2, step_active
                    )
                    _accumulate_per_env("action_jerk_l2", action_jerk_l2, step_active)
            previous_previous_action = previous_action
            previous_action = action_cpu

            if video_capture is not None and args_cli.video_follow_env is not None:
                aim_camera_at_robot(base_env, int(args_cli.video_follow_env))
            with torch.inference_mode():
                td_step = env.step(td)

            rewards = _optional_flat_tensor(
                td_step, ("next", "reward"), num_envs=num_envs, default=0.0
            )
            dones = _optional_flat_tensor(
                td_step, ("next", "done"), num_envs=num_envs, default=False
            ).bool()
            terminateds = _optional_flat_tensor(
                td_step,
                ("next", "terminated"),
                num_envs=num_envs,
                default=False,
            ).bool()
            truncateds = _optional_flat_tensor(
                td_step,
                ("next", "truncated"),
                num_envs=num_envs,
                default=False,
            ).bool()
            reference_end = torch.zeros_like(dones)
            if args_cli.disable_early_terminations:
                # Nothing fires at the clip's end, so the evaluator ends the
                # scored episode there itself.
                reference_end = _reference_end(base_env, num_envs) & ~dones
                truncateds = truncateds | reference_end
            done_any = dones | terminateds | truncateds
            if reset_log_recorder is not None:
                reset_count = int(done_any.sum().item())
                if reset_count:
                    reset_log_recorder.record(
                        step_idx, base_env.extras.get("log", {}), reset_count
                    )
            if filter_valid is not None and bool(done_any.any()):
                filter_valid = filter_valid & ~done_any.to(filter_valid.device).reshape(
                    -1
                )
            terminal_step_mask = done_any & step_active
            last_terms = base_env.last_termination_terms()
            for term_name in termination_term_names:
                term_values = (
                    last_terms[term_name]
                    .detach()
                    .reshape(-1)[:num_envs]
                    .to(device="cpu", dtype=torch.bool)
                )
                if term_name == "reference_finished":
                    term_values = term_values | reference_end
                termination_hits[term_name] |= term_values & terminal_step_mask
            return_sum += rewards.float() * step_active.float()
            survival_steps += step_active.float()
            done_events += (done_any & step_active).float()
            terminated_events += (terminateds & step_active).float()
            truncated_events += (truncateds & step_active).float()

            metric_mask = (
                step_active if args_cli.keep_after_done else step_active & ~done_any
            )
            valid_transition_count += int(metric_mask.sum().item())
            tracking, body_lin_vel = _tracking_metrics(
                base_env,
                tracked_body_names=tracked_body_names,
                ee_body_names=ee_body_names,
            )
            if root_trace is not None:
                root_trace.capture(
                    base_env,
                    active=metric_mask,
                    tracked_body_names=tracked_body_names,
                    record_joints=bool(args_cli.root_trace_joints),
                )
            for metric_name, metric_values in tracking.items():
                metric_values_cpu = metric_values.cpu()
                _accumulate_metric(
                    metric_stats, metric_name, metric_values_cpu, metric_mask
                )
                _accumulate_per_env(metric_name, metric_values_cpu, metric_mask)
                if metric_name == "root_pos_xyz_error_m":
                    drift_now = metric_values_cpu.reshape(num_envs, -1)[:, 0].double()
                    final_root_drift = torch.where(
                        metric_mask & torch.isfinite(drift_now),
                        drift_now,
                        final_root_drift,
                    )
            if body_lin_vel is not None and dt > 0.0:
                if previous_body_lin_vel is not None:
                    actual_lin_vel, ref_lin_vel = body_lin_vel
                    prev_actual_lin_vel, prev_ref_lin_vel = previous_body_lin_vel
                    actual_acc = (actual_lin_vel - prev_actual_lin_vel) / float(dt)
                    ref_acc = (ref_lin_vel - prev_ref_lin_vel) / float(dt)
                    acceleration_distance = torch.linalg.vector_norm(
                        actual_acc - ref_acc, dim=-1
                    ).mean(dim=-1)
                    acceleration_mask = metric_mask & previous_velocity_valid
                    acceleration_distance_cpu = acceleration_distance.cpu()
                    _accumulate_metric(
                        metric_stats,
                        "tracking_acceleration_distance_mps2",
                        acceleration_distance_cpu,
                        acceleration_mask,
                    )
                    # Per environment too: without this the metric exists only as a
                    # board-wide, all-transition mean, so it cannot join the
                    # success-only summary.
                    _accumulate_per_env(
                        "tracking_acceleration_distance_mps2",
                        acceleration_distance_cpu,
                        acceleration_mask,
                    )
                    # Reference-FREE smoothness (2026-08-29). The distance
                    # metric above is an error against the reference: copying
                    # a jerky clip scores 0 on it. `body_acc_mps2` is the
                    # robot's own acceleration magnitude, and `body_jerk_mps3`
                    # its finite difference — what "smooth" means physically,
                    # independent of what the clip does.
                    body_acc = torch.linalg.vector_norm(actual_acc, dim=-1).mean(dim=-1)
                    body_acc_cpu = body_acc.cpu()
                    _accumulate_metric(
                        metric_stats, "body_acc_mps2", body_acc_cpu, acceleration_mask
                    )
                    _accumulate_per_env(
                        "body_acc_mps2", body_acc_cpu, acceleration_mask
                    )
                    if previous_actual_acc is not None:
                        body_jerk = torch.linalg.vector_norm(
                            (actual_acc - previous_actual_acc) / float(dt), dim=-1
                        ).mean(dim=-1)
                        jerk_mask = acceleration_mask & previous_acc_valid
                        body_jerk_cpu = body_jerk.cpu()
                        _accumulate_metric(
                            metric_stats, "body_jerk_mps3", body_jerk_cpu, jerk_mask
                        )
                        _accumulate_per_env("body_jerk_mps3", body_jerk_cpu, jerk_mask)
                    previous_actual_acc = actual_acc.clone()
                    # Acc at this step is usable as a jerk operand next step
                    # only if the velocity pair behind it was valid and the
                    # episode continues.
                    previous_acc_valid = (
                        previous_velocity_valid & step_active & ~done_any
                    )
                previous_body_lin_vel = (
                    body_lin_vel[0].clone(),
                    body_lin_vel[1].clone(),
                )
                previous_velocity_valid = step_active & ~done_any

            if not args_cli.keep_after_done:
                active &= ~done_any

            td = step_mdp(
                td_step, exclude_reward=True, exclude_done=False, exclude_action=True
            )
            steps_executed = step_idx + 1

        if trace_dumper is not None:
            trace_dumper.save()
        if root_trace is not None:
            root_trace.write(args_cli.root_trace)
        active_mask = survival_steps > 0
        return_mean, return_std = _tensor_mean_std(return_sum, active_mask)
        survival_mean, survival_std = _tensor_mean_std(survival_steps, active_mask)
        num_evaluated_envs = int(active_mask.sum().item())
        tracking_failure = torch.zeros(num_envs, dtype=torch.bool)
        for term_name in tracking_failure_term_names:
            tracking_failure |= termination_hits[term_name]
        tracking_success = active_mask & ~tracking_failure
        reference_finished = termination_hits.get(
            "reference_finished", torch.zeros(num_envs, dtype=torch.bool)
        )
        completed_tracking_success = tracking_success & reference_finished
        successful_metrics: dict[str, dict[str, float | int]] = {}
        for metric_name, per_env_sums in per_env_tracking_metric_sums.items():
            per_env_counts = per_env_tracking_metric_counts[metric_name]
            selected = completed_tracking_success & (per_env_counts > 0)
            selected_count = int(per_env_counts[selected].sum().item())
            successful_metrics[metric_name] = {
                "mean": (
                    float(per_env_sums[selected].sum().item() / selected_count)
                    if selected_count > 0
                    else float("nan")
                ),
                "count": selected_count,
                "num_successful_envs": int(selected.sum().item()),
            }

        def _term_rate(term_name: str) -> float:
            if num_evaluated_envs == 0 or term_name not in termination_hits:
                return float("nan")
            return float(termination_hits[term_name][active_mask].float().mean().item())

        aggregate = {
            "return_sum_mean": return_mean,
            "return_sum_std": return_std,
            "survival_steps_mean": survival_mean,
            "survival_steps_std": survival_std,
            "done_rate": float((done_events[active_mask] > 0).float().mean().item())
            if num_evaluated_envs > 0
            else float("nan"),
            "terminated_rate": float(
                (terminated_events[active_mask] > 0).float().mean().item()
            )
            if num_evaluated_envs > 0
            else float("nan"),
            "truncated_rate": float(
                (truncated_events[active_mask] > 0).float().mean().item()
            )
            if num_evaluated_envs > 0
            else float("nan"),
            "done_events_per_env": float(done_events[active_mask].mean().item())
            if num_evaluated_envs > 0
            else float("nan"),
            "tracking_success_rate": float(
                tracking_success[active_mask].float().mean().item()
            )
            if num_evaluated_envs > 0
            else float("nan"),
            "tracking_failure_rate": float(
                tracking_failure[active_mask].float().mean().item()
            )
            if num_evaluated_envs > 0
            else float("nan"),
            "completed_tracking_success_rate": float(
                completed_tracking_success[active_mask].float().mean().item()
            )
            if num_evaluated_envs > 0
            else float("nan"),
            "completed_requested_horizon_rate": float(
                (done_events[active_mask] == 0).float().mean().item()
            )
            if num_evaluated_envs > 0
            else float("nan"),
            "reference_finished_rate": _term_rate("reference_finished"),
            "time_out_rate": _term_rate("time_out"),
            "termination_term_rates": {
                term_name: _term_rate(term_name) for term_name in termination_term_names
            },
            "termination_cause_env_counts": {
                term_name: int(termination_hits[term_name][active_mask].sum().item())
                for term_name in termination_term_names
            },
            "steps_executed": int(steps_executed),
            "valid_transition_count": int(valid_transition_count),
            "num_evaluated_envs": int(num_evaluated_envs),
            "planner_publish_count": 0,
        }
        summary = {
            "reset_logs": (
                reset_log_recorder.summary(int(steps_executed))
                if reset_log_recorder is not None
                else None
            ),
            "metadata": {
                "label": cell_label,
                "video_dir": str(video_dir) if video_dir is not None else None,
                "action_lowpass_alpha": action_lowpass_alpha,
                "task": args_cli.task,
                "algorithm": args_cli.algorithm,
                "checkpoint": str(checkpoint_path)
                if checkpoint_path is not None
                else None,
                "untrained_policy": checkpoint_path is None,
                "motion_manifest": str(motion_manifest)
                if motion_manifest is not None
                else None,
                "reference_arrays": _packed_reference_metadata(env_cfg),
                "motion_name": args_cli.motion_name,
                "trajectory_rank": args_cli.trajectory_rank,
                "trajectory_ranks": args_cli.trajectory_ranks,
                "dataset_path": str(getattr(env_cfg, "dataset_path", "")),
                "command_space": command_space,
                "low_level_command_mode": "native",
                "low_level_command_space": command_space,
                "policy_only_checkpoint": False,
                "policy_command_mode": "reference",
                "low_level_tracker": None,
                # Which skill encoder actually drove the rollout. Mandatory for a
                # co-trained arm, whose encoder lives inside the tracker checkpoint.
                "skill_encoder": skill_encoder_provenance,
                "command_observation_source": "reference",
                "command_past_steps": 0,
                "command_future_steps": 0,
                "num_envs": int(num_envs),
                "steps_requested": int(args_cli.steps),
                "seed": agent_cfg.seed,
                "reset_schedule": reset_schedule,
                "reference_start_frame": int(args_cli.reference_start_frame),
                "keep_after_done": bool(args_cli.keep_after_done),
                "observation_corruption_enabled": bool(
                    args_cli.enable_observation_corruption
                ),
                "policy_observation_corruption_enabled": bool(
                    env_cfg.observation_noise
                ),
                "wrap_steps": bool(getattr(env_cfg, "wrap_steps", False)),
                "fall_termination_height": args_cli.fall_termination_height,
                "early_terminations_enabled": not bool(
                    args_cli.disable_early_terminations
                ),
                # Which reset-sampling surface was actually pinned.
                "reference_selection_surface": reference_selection_surface,
                "randomization_profile": args_cli.randomization,
                "randomization_kept": randomization_kept,
                "action_sampling": action_sampling,
                "qualification_eligible": not bool(args_cli.disable_early_terminations),
                "time_out_enabled": not bool(args_cli.disable_early_terminations),
                "episode_length_extension_enabled": not bool(
                    args_cli.preserve_episode_length
                ),
                "episode_length_s": float(getattr(env_cfg, "episode_length_s", -1.0)),
                "reward_clipping_enabled": False,
                "push_perturbation": interval_event_metadata(env_cfg, "push_robot"),
                "planner_mode": args_cli.planner_mode,
                "planner_update_interval": int(args_cli.planner_update_interval),
                "planner_noise_std": float(args_cli.planner_noise_std),
                "tracked_body_names": tracked_body_names,
                "ee_body_names": ee_body_names,
            },
            "aggregate": aggregate,
            "metrics": _finalize_metric_stats(metric_stats),
            "successful_metrics": successful_metrics,
            "max_steps": int(args_cli.steps),
            "steps_run": int(steps_executed),
            "stop_reason": (
                "max_steps"
                if int(steps_executed) == int(args_cli.steps)
                else "all_envs_done"
            ),
            "per_environment": [
                {
                    "env_id": env_id,
                    "trajectory_rank": int(trajectory_ranks[env_id].item()),
                    "motion_name": motion_names[env_id],
                    "return_sum": float(return_sum[env_id].item()),
                    "survival_steps": int(survival_steps[env_id].item()),
                    "done": bool(done_events[env_id].item() > 0),
                    "terminated": bool(terminated_events[env_id].item() > 0),
                    "truncated": bool(truncated_events[env_id].item() > 0),
                    "tracking_success": bool(tracking_success[env_id].item()),
                    "completed_tracking_success": bool(
                        completed_tracking_success[env_id].item()
                    ),
                    "termination_terms": [
                        term_name
                        for term_name in termination_term_names
                        if bool(termination_hits[term_name][env_id].item())
                    ],
                    "tracking_metrics": {
                        metric_name: (
                            float(
                                per_env_tracking_metric_sums[metric_name][env_id].item()
                            )
                            / int(
                                per_env_tracking_metric_counts[metric_name][
                                    env_id
                                ].item()
                            )
                        )
                        for metric_name in per_env_tracking_metric_sums
                        if int(
                            per_env_tracking_metric_counts[metric_name][env_id].item()
                        )
                        > 0
                    }
                    | {
                        # Root drift at the LAST active step; with the mean
                        # above this gives the accumulation ratio.
                        "root_pos_xyz_error_final_m": float(
                            final_root_drift[env_id].item()
                        )
                    },
                    "tracking_metric_counts": {
                        metric_name: int(
                            per_env_tracking_metric_counts[metric_name][env_id].item()
                        )
                        for metric_name in per_env_tracking_metric_counts
                        if int(
                            per_env_tracking_metric_counts[metric_name][env_id].item()
                        )
                        > 0
                    },
                }
                for env_id in range(num_envs)
                if bool(active_mask[env_id].item())
            ],
        }

        output_json = output_json_target
        if output_json is None:
            # Validated above: an untrained cell always names its output file.
            assert checkpoint_path is not None
            label = cell_label or command_space
            output_json = checkpoint_path.parent / "evaluation" / f"{label}_eval.json"
        output_json = output_json.expanduser().resolve()
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(
            json.dumps(summary, indent=2, default=_json_default) + "\n",
            encoding="utf-8",
        )
        print(f"[INFO] Wrote JSON summary: {output_json}")
    if command_stats is not None and command_stats["count"] > 0:
        count = float(command_stats["count"])
        mean = command_stats["sum"] / count
        var = (command_stats["sumsq"] / count - mean.pow(2)).clamp(min=0.0)
        std = var.sqrt()
        pooled = (
            torch.cat(command_stats["sample"], dim=0)
            if command_stats["sample"]
            else torch.zeros(1, mean.numel())
        )
        absolute = pooled.abs()
        quantiles = {
            f"abs_q{int(q * 100)}": [
                round(float(v), 6) for v in torch.quantile(absolute, q, dim=0).tolist()
            ]
            for q in (0.5, 0.9, 0.99, 1.0)
        }
        payload = {
            "steps_counted": int(command_stats["count"]),
            "sampled_rows": int(pooled.shape[0]),
            "checkpoint": str(checkpoint_path),
            "per_dimension": {
                "min": [round(float(v), 6) for v in command_stats["min"].tolist()],
                "max": [round(float(v), 6) for v in command_stats["max"].tolist()],
                "mean": [round(float(v), 6) for v in mean.tolist()],
                "std": [round(float(v), 6) for v in std.tolist()],
                **quantiles,
            },
            "per_step_delta": _delta_report(command_stats["delta_sample"]),
            "overall": {
                "min": round(float(command_stats["min"].min()), 6),
                "max": round(float(command_stats["max"].max()), 6),
                "mean_abs": round(float(absolute.mean()), 6),
                "std_mean": round(float(std.mean()), 6),
                "abs_q99": round(float(torch.quantile(absolute.reshape(-1), 0.99)), 6),
                "abs_max": round(float(absolute.max()), 6),
            },
        }
        stats_path = args_cli.command_stats_json.expanduser().resolve()
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[INFO] Wrote command statistics: {stats_path}")
        print(f"[INFO] command range {payload['overall']}")
        if args_cli.output_csv is not None:
            _write_csv(summary, args_cli.output_csv, append=args_cli.append_csv)

        metrics = summary["metrics"]
        successful_mpjpe_l_mm = (
            summary["successful_metrics"]
            .get("tracking_mpjpe_mm", {})
            .get("mean", float("nan"))
        )
        print(
            "[RESULT] "
            f"command_space={command_space} "
            f"return_sum_mean={aggregate['return_sum_mean']:.4f} "
            f"survival_steps_mean={aggregate['survival_steps_mean']:.1f} "
            f"done_rate={aggregate['done_rate']:.3f} "
            f"completed_tracking_success_rate="
            f"{aggregate['completed_tracking_success_rate']:.3f} "
            f"successful_mpjpe_l_mm={successful_mpjpe_l_mm:.3f} "
            f"joint_pos_rmse_rad={metrics.get('joint_pos_rmse_rad', {}).get('mean', float('nan')):.4f} "
            f"ee_pos_error_m={metrics.get('ee_pos_error_m', {}).get('mean', float('nan')):.4f}"
        )
    env.close()
    if video_capture is not None:
        video_capture.report()


if __name__ == "__main__":
    # Kit's close() terminates the process itself with exit code 0, so a crashed
    # evaluation leaves with 1 before it; otherwise it was indistinguishable from
    # one that passed, including to eval_checkpoint_tree.py and any gate that
    # shells out and checks $?.
    def close_simulation():
        simulation_context.close()
        if simulation_app is not None:
            simulation_app.close()
        if strict_kitless:
            assert_kit_not_loaded()
            print("[INFO] Strict kit-less invariant held through evaluation shutdown.")

    run_then_close(main, close_simulation)
