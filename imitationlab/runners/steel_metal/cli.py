"""Train and evaluate G1 model-based policies with batched Steel physics."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from imitationlab.runners.artifacts import resolve_checkpoint
from imitationlab.runners.registry import DEFAULT_TASK as TASK
from imitationlab.runners.launch import ENCODERS
from .profiles import MAC_PROFILES


def build_launch_command(parser, args, overrides, saved):
    for name in ("policy", "interface", "task"):
        if name in saved and getattr(args, name) not in (None, saved[name]):
            parser.error(f"--{name} conflicts with checkpoint")
    policy = args.policy or saved.get("policy", "supermimic")
    interface = args.interface or saved.get("interface", "explicit")
    encoder = args.encoder or (saved.get("encoder") or {}).get("path")
    if policy == "ppo" or args.task not in (None, TASK):
        parser.error("Steel Metal supports G1 with supermimic, diffsr or svg")
    if interface != "explicit" and not encoder:
        parser.error(f"--interface {interface} requires --encoder")
    if encoder and interface == "explicit":
        parser.error("--encoder requires --interface spectral or fsq")
    data = args.data or saved.get("data", {}).get("directory")
    if not data or args.tuning or args.hardware not in ("auto", "off", *MAC_PROFILES):
        parser.error(
            "Steel Metal requires --data and uses Mac-specific execution sizes"
        )
    if args.checkpoint and args.hardware not in ("auto", "off"):
        parser.error("Resume restores the saved hardware profile")
    command = [
        sys.executable,
        "-m",
        "imitationlab.runners.steel_metal",
        "train",
        "--hardware",
        args.hardware,
        "--data",
        str(data),
        "--output",
        "outputs/training",
    ]
    command.extend(("--policy", policy, "--interface", interface))
    if encoder:
        command.extend(("--encoder", str(encoder)))
    if args.checkpoint:
        command.extend(("--checkpoint", str(resolve_checkpoint(args.checkpoint))))
    for item in overrides:
        if item.startswith("agent.logger.log_dir="):
            command.extend(("--output", item.split("=", 1)[1]))
        else:
            command.append(item)
    return command


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    evaluate = commands.add_parser("evaluate")
    for command in (train, evaluate):
        command.add_argument("--policy", choices=("supermimic", "diffsr", "svg"))
        command.add_argument("--interface", choices=("explicit", *ENCODERS))
        command.add_argument("--encoder", type=Path)
        command.add_argument("--mapped-references", type=Path, metavar="DIRECTORY")
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--device", choices=("cpu", "mps"))
        command.add_argument("--num-envs", type=int)
        command.add_argument("--seed", type=int)
        command.add_argument(
            "--contact-refresh-substeps", type=int, choices=range(1, 5)
        )
        command.add_argument(
            "--randomize-context", action=argparse.BooleanOptionalAction, default=None
        )
    train.add_argument(
        "--hardware", choices=("auto", "off", *MAC_PROFILES), default="off"
    )
    train.add_argument("--batch-size", type=int)
    train.add_argument("--dynamics-batch-size", type=int)
    train.add_argument("--imagine-batch", type=int)
    train.add_argument("--horizon", type=int)
    train.add_argument("--critic-epochs", type=int)
    train.add_argument("--dynamics-batches-per-iter", type=int)
    train.add_argument(
        "--env-steps-per-iter",
        type=float,
        help="Average number of batched physics steps per optimizer iteration.",
    )
    train.add_argument(
        "--fused-adam", action=argparse.BooleanOptionalAction, default=None
    )
    train.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="torch.compile the rollout steps and the functions around them into fused Metal kernels.",
    )
    train.add_argument(
        "--overlap-env-step",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run each update while the solver computes a physics step.",
    )
    train.add_argument("--actor-critic-backend", choices=("torch", "mlx"))
    train.add_argument(
        "--dynamics-backend",
        choices=("torch", "mlx"),
        help="mlx runs the dynamics update as one compiled MLX function (mps only).",
    )
    train.add_argument("--frames", type=int, default=10_000_000)
    train.add_argument("--max-train-seconds", type=float, default=600)
    train.add_argument("--profile-iterations", action="store_true")
    train.add_argument("--checkpoint-seconds", type=float, nargs="+", default=[])
    source = train.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", type=Path)
    source.add_argument(
        "--init-from",
        type=Path,
        help="Initialize from a SuperMimic checkpoint, including its dynamics and critic when present.",
    )
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--steps", type=int, default=500)
    evaluate.add_argument("--overwrite", action="store_true")
    return parser


def main(argv=None):
    import torch

    from imitationlab.algorithms.common.model_based.config import supports_mlx_ac
    from imitationlab.envs.isaaclab.task_model.g1_task import FrozenSkillEncoder
    from imitationlab.envs.steel_metal.mapped import mapped_library
    from imitationlab.envs.steel_metal.reference import open_reference, resident_library
    from imitationlab.runners.artifacts import checkpoint_metadata, file_sha256
    from .config import (
        build_config,
        configure_runtime,
        split_overrides,
        apply_overrides,
        validate_resume_bank,
    )
    from .evaluate import evaluate_checkpoint
    from .train import train

    parser = argument_parser()
    options, overrides = split_overrides(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(options)
    if overrides and args.command != "train":
        parser.error(f"Unrecognized arguments: {overrides}")
    if args.num_envs is not None and args.num_envs < 1:
        parser.error("--num-envs must be positive")
    if args.command == "train":
        if (args.horizon is not None and args.horizon < 1) or args.frames < 1:
            parser.error("--horizon and --frames must be positive")
        if args.batch_size is not None and args.batch_size < 2:
            parser.error("--batch-size must be at least two")
        if args.env_steps_per_iter is not None and (
            not math.isfinite(args.env_steps_per_iter) or args.env_steps_per_iter <= 0
        ):
            parser.error("--env-steps-per-iter must be finite and positive")
        if any(
            n is not None and n < 1
            for n in (args.critic_epochs, args.dynamics_batches_per_iter)
        ):
            parser.error(
                "--critic-epochs and --dynamics-batches-per-iter must be positive"
            )
        if not math.isfinite(args.max_train_seconds) or args.max_train_seconds <= 0:
            parser.error("--max-train-seconds must be finite and positive")
        if any(not math.isfinite(t) or t <= 0 for t in args.checkpoint_seconds):
            parser.error("--checkpoint-seconds must be finite and positive")
    elif args.steps < 1:
        parser.error("--steps must be positive")
    weights, previous = {}, {}
    if source := args.checkpoint or getattr(args, "init_from", None):
        weights = torch.load(source, map_location="cpu", weights_only=False)
        if "imitationlab" in weights:
            previous = checkpoint_metadata(weights["imitationlab"], source.parent)
        if (
            args.command == "train"
            and args.checkpoint
            and previous.get("backend") != "steel-metal"
        ):
            parser.error(
                "Use --init-from to adapt a checkpoint trained on a different backend"
            )
    if previous.get("task", TASK) != TASK:
        parser.error(f"Steel Metal requires task {TASK}")
    for name, default in (("interface", "explicit"), ("policy", "supermimic")):
        wanted = getattr(args, name)
        if previous.get(name) and wanted not in (None, previous[name]):
            parser.error(f"--{name} conflicts with checkpoint")
        setattr(args, name, wanted or previous.get(name) or default)
    if args.interface not in ("explicit", *ENCODERS) or args.policy not in (
        "supermimic",
        "diffsr",
        "svg",
    ):
        parser.error("Unsupported checkpoint policy or interface for Steel Metal")
    saved_encoder = previous.get("encoder") or {}
    encoder = args.encoder or saved_encoder.get("path")
    if bool(encoder) != (args.interface != "explicit"):
        parser.error(
            "Latent interfaces require --encoder and explicit requires no encoder"
        )
    args.encoder_metadata = None
    if encoder:
        path = Path(encoder).expanduser().resolve()
        digest = file_sha256(path)
        if saved_encoder.get("sha256", digest) != digest:
            parser.error("--encoder hash differs from checkpoint")
        args.encoder_metadata = dict(path=str(path), sha256=digest)
    profile_name, profile = configure_runtime(parser, args, previous, overrides)
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("The PyTorch MPS device is unavailable")
    qpos, bank, recorded_positions = open_reference(args.data)
    if args.command == "train" and args.checkpoint:
        validate_resume_bank(parser, previous, bank)
    cfg = None
    if args.command == "train":
        cfg = build_config(args, len(qpos), weights, profile)
        apply_overrides(parser, cfg, args, overrides)
        if min(cfg.mbrl.dynamics_batch_size, cfg.mbrl.imagine_batch) < 1:
            parser.error("Dynamics and imagination batch sizes must be positive")
        args.num_envs, args.seed, args.device = cfg.env.num_envs, cfg.seed, cfg.device
        mbrl = cfg.mbrl
        if not 0 <= args.reset_fail_share < 1:
            parser.error("env.reset_fail_share must be in [0, 1)")
        if not supports_mlx_ac(mbrl, args.device):
            mbrl.ac_update_backend = "torch"
        if (
            args.device != "mps"
            or mbrl.dynamics_model != "mlp"
            or not mbrl.dynamics_structured
            or mbrl.no_sync
        ):
            mbrl.dynamics_update_backend = "torch"
        if (
            args.device not in ("cpu", "mps")
            or args.num_envs < 1
            or args.contact_refresh_substeps not in range(1, 5)
        ):
            parser.error("Invalid Steel device, num_envs or contact_refresh_substeps")
        if mbrl.overlap_env_step and "real" in (mbrl.actor_source, mbrl.critic_source):
            parser.error(
                "--overlap-env-step is incompatible with recorded real windows"
            )
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(args.seed)
    if args.mapped_references:
        if args.device != "mps":
            parser.error("--mapped-references needs the mps device")
        library = mapped_library(
            qpos,
            bank["lengths"],
            bank["qpos_sha256"],
            args.mapped_references,
            goal_frames=10 if cfg and cfg.mbrl.goal_table else 0,
            body_table=bool(cfg and cfg.mbrl.reference_body_table),
        )
    else:
        library = resident_library(qpos, bank["lengths"], args.device)
    del qpos
    skill = (
        FrozenSkillEncoder(
            args.encoder_metadata["path"],
            library.device,
            latent_mode=ENCODERS[args.interface],
        )
        if encoder
        else None
    )
    if cfg is None:
        return evaluate_checkpoint(
            library, bank, args, recorded_positions, weights, skill
        )
    train(cfg, args, library, bank, skill, weights, previous, profile_name)
