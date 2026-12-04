"""Train and evaluate G1 world-model policies with batched Steel physics."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import platform
import sys
from pathlib import Path

import torch

from imitationlab.algorithms.common.world_model.config import supports_mlx_ac
from imitationlab.algorithms.common.world_model.learner import deployed_policy
from imitationlab.algorithms.common.world_model.speed_options import (
    apply_compile_options,
)
from imitationlab.algorithms.diffsr import DiffSR
from imitationlab.algorithms.supermimic import SuperMimic, WMBPTTTrainerConfig
from imitationlab.algorithms.svg import SVG
from imitationlab.envs.isaaclab.contracts.tracking_metrics import mpjpe_local_global
from imitationlab.envs.isaaclab.task_model.g1_task import FrozenSkillEncoder
from imitationlab.envs.steel_metal.g1 import SteelG1Env
from imitationlab.envs.steel_metal.mapped import mapped_library
from imitationlab.envs.steel_metal.reference import open_reference, resident_library
from imitationlab.runners.artifacts import checkpoint_metadata, file_sha256
from imitationlab.runners.launch import ENCODERS
from imitationlab.runners.registry import DEFAULT_TASK as TASK


def _apply_overrides(parser, cfg, args, overrides):
    from typing import get_type_hints

    from omegaconf import OmegaConf
    from omegaconf.errors import OmegaConfBaseException

    for entry in overrides:
        path, sep, raw = entry.partition("=")
        keys = path.split(".")
        if not sep or keys[0] not in ("env", "agent", "wm") or len(keys) < 2:
            parser.error(f"Expected agent.*, wm.* or env.* key=value, got {entry!r}")
        if keys[0] == "agent":
            keys = keys[1:]
        target = cfg
        if keys in (
            ["env", "randomize_context"],
            ["env", "contact_refresh_substeps"],
            ["env", "reset_fail_share"],
        ):
            target, keys = args, keys[1:]
        for key in keys[:-1]:
            target = getattr(target, key, None)
        key = keys[-1]
        if target is args:
            annotation = type(getattr(target, key))
        elif dataclasses.is_dataclass(target) and key in get_type_hints(type(target)):
            annotation = get_type_hints(type(target))[key]
        else:
            parser.error(f"Unknown config field {path!r}")
        try:
            field = dataclasses.make_dataclass("Field", [(key, annotation)])
            typed = OmegaConf.structured(field)
            typed.merge_with_dotlist([f"{key}={raw}"])
            value = OmegaConf.to_container(typed)[key]
        except (ValueError, TypeError, OmegaConfBaseException) as exc:
            parser.error(f"{path}: {exc}")
        setattr(target, key, value)
        if keys == ["env", "device"]:
            cfg.device = value
        elif keys == ["device"]:
            cfg.env.device = value


def _config(args, rows, weights):
    cfg = WMBPTTTrainerConfig()
    cfg.device, cfg.seed = args.device, args.seed
    cfg.env.env_name = TASK
    cfg.env.library, cfg.env.device, cfg.env.num_envs = (
        "steel-metal",
        args.device,
        args.num_envs,
    )
    cfg.logger.log_dir = str(args.output)
    cfg.logger.backend = ""
    cfg.trainer.max_train_seconds = args.max_train_seconds
    cfg.trainer.profile_iterations = args.profile_iterations
    cfg.trainer.checkpoint_seconds = args.checkpoint_seconds
    cfg.collector.total_frames = args.frames
    cfg.save_interval = 0
    wm = cfg.wm
    wm.task_model = "imitationlab.envs.isaaclab.task_model.g1_task:G1TrackingTask"
    wm.actor_hidden = [256, 256, 128]
    wm.wm_hidden = [512, 512, 512]
    wm.critic_hidden = [256, 128]
    wm.wm_window = 4
    wm.wm_batches_per_iter = 3
    wm.env_steps_per_iter = 2
    wm.min_replay_steps = 64
    wm.wm_warmup_iters = 0
    wm.wm_lr = wm.actor_lr = wm.critic_lr = 0.0004
    wm.wm_structured = True
    wm.actor_residual = True
    wm.wm_mirror = 0.5
    wm.bf16 = False
    wm.action_clip = 20
    wm.gamma = 0.97
    wm.actor_ema = 0.995
    wm.reference_window = args.policy != "svg"
    wm.actor_opt = wm.wm_opt = "muon"
    wm.actor_lr_mult = 4.0
    wm.actor_lr_decay_return = 0.75
    wm.actor_lr_decay_len = 300
    wm.actor_lr_decay_by = 1400
    wm.contact_reward = 0.25
    wm.ref_contact_fix = True
    # Cache only banks whose two float32 tables fit in 2 GiB together.
    wm.goal_table = wm.reference_body_table = rows * (730 + 14 * 18) * 4 <= 2**31
    if args.interface != "explicit":
        wm.goal = "z"
        wm.goal_table = wm.actor_residual = False
        wm.task_model = (
            "imitationlab.envs.isaaclab.task_model.g1_task:G1LatentTrackingTask"
        )
    if args.policy == "diffsr":
        wm.dynamics_model, wm.wm_opt, wm.wm_structured = "diffsr", "adam", False
    if args.policy == "svg":
        wm.actor_source = "real"
        wm.actor_residual = False
    if args.device == "mps" and not args.checkpoint:
        wm.ac_update_backend = "mlx"
        wm.fused_adam = True
        wm.wm_update_backend = "mlx"
    wm.log_interval_iters = 10
    if args.init_from:
        saved = weights["wm_config"]
        for name in (
            "actor_arch",
            "actor_hidden",
            "actor_activation",
            "actor_latent_dim",
            "actor_residual",
        ):
            setattr(wm, name, saved[name])
        if "dynamics_state_dict" in weights:
            for name in ("wm_hidden", "dynamics_model", "wm_structured"):
                setattr(wm, name, saved[name])
        else:
            # A policy-only milestone needs a fitted model before its first actor gradient.
            wm.wm_warmup_iters = 64
        if "critic_state_dict" in weights:
            wm.critic_hidden = saved["critic_hidden"]
            wm.critic_activation = saved["critic_activation"]
        wm.actor_lr = 1e-5 if "dynamics_state_dict" in weights else 5e-5
        wm.wm_lr = wm.critic_lr = 1e-4
        wm.actor_opt = wm.wm_opt = "adam"
        wm.actor_lr_mult = 1.0
        wm.actor_lr_decay_return = wm.actor_lr_decay_by = None
        wm.actor_lr_decay_len = 0
    elif args.checkpoint:
        for name, value in weights["wm_config"].items():
            if hasattr(wm, name):
                setattr(wm, name, value)
    if args.batch_size is not None or not args.checkpoint:
        wm.wm_batch_size = wm.imagine_batch = args.batch_size or 256
    if args.wm_batch_size is not None:
        wm.wm_batch_size = args.wm_batch_size
    if args.imagine_batch is not None:
        wm.imagine_batch = args.imagine_batch
    if args.horizon is not None or not args.checkpoint:
        wm.horizon = args.horizon or 16
    if args.critic_epochs is not None:
        wm.critic_epochs = args.critic_epochs
    if args.wm_batches_per_iter is not None:
        wm.wm_batches_per_iter = args.wm_batches_per_iter
    if args.env_steps_per_iter is not None:
        wm.env_steps_per_iter = args.env_steps_per_iter
    if args.fused_adam is not None:
        wm.fused_adam = args.fused_adam
    if args.actor_critic_backend is not None:
        wm.ac_update_backend = args.actor_critic_backend
    if args.world_model_backend is not None:
        wm.wm_update_backend = args.world_model_backend
    if args.compile is not None:
        wm.compile = wm.compile_eager = wm.elementwise_3x3 = args.compile
    if args.overlap_env_step is not None:
        wm.overlap_env_step = args.overlap_env_step
    return cfg


@torch.no_grad()
def _evaluate(library, bank, args, recorded_positions, checkpoint, skill):
    env = SteelG1Env(
        library,
        args.num_envs,
        training=False,
        skill=skill,
        randomize_context=args.randomize_context,
        contact_refresh_substeps=args.contact_refresh_substeps,
    )
    try:
        policy = deployed_policy(env, checkpoint, args.device)
        results = []
        for start in range(0, len(bank["clips"]), args.num_envs):
            count = min(args.num_envs, len(bank["clips"]) - start)
            ranks = (env.ids + start).clamp_max(start + count - 1)
            obs, _ = env.reset(ranks=ranks)
            alive = env.ids < count
            failed = torch.zeros_like(alive)
            valid_steps = torch.zeros_like(env.ids)
            sums = torch.zeros(args.num_envs, 2, device=args.device)
            steps = torch.zeros_like(env.ids)
            for _ in range(args.steps):
                action = policy.module(*(obs["wm"][key[1]] for key in policy.in_keys))
                obs, _, term, trunc, _ = env.step(action)
                state = env.states[:, -1]
                pos = env.physics.body_positions()
                if recorded_positions is None:
                    ref = library.gather(ranks, env.frame)
                    target_pos, target_root = ref.body_pos, ref.root_pos
                else:
                    rows = library.start[ranks] + env.frame.minimum(
                        library.length[ranks] - 1
                    )
                    target_pos = recorded_positions[rows.cpu()].to(args.device)
                    target_root = library.ref_state(ranks, env.frame)[:, :3]
                errors = torch.stack(
                    mpjpe_local_global(pos, state[:, :3], target_pos, target_root),
                    -1,
                )
                valid = alive & ~(term | trunc)
                valid_steps += valid.long()
                sums += torch.where(valid[:, None], errors, 0)
                steps += alive.long()
                failed |= alive & term
                alive &= ~(term | trunc)
                if not alive.any():
                    break
                # Keep concluded replicas in a valid state while the others finish.
                ended = torch.where(term | trunc)[0]
                if len(ended):
                    env._reset(ended, ranks[ended])
                    obs = env.observation()
            metrics = (1000 * sums / valid_steps.clamp_min(1)[:, None]).tolist()
            for i in range(count):
                results.append(
                    {
                        "trajectory_rank": start + i,
                        "motion_name": bank["clips"][start + i],
                        "tracking_success": not bool(failed[i]),
                        "survival_steps": int(steps[i]),
                        "valid_steps": int(valid_steps[i]),
                        "mpjpe_l_mm": metrics[i][0] if valid_steps[i] else None,
                        "mpjpe_g_mm": metrics[i][1] if valid_steps[i] else None,
                    }
                )
        meta = {
            "task": TASK,
            "interface": args.interface,
            "policy": args.policy,
            "encoder": args.encoder_metadata,
            "backend": "steel-metal",
            "seed": args.seed,
            "reference_arrays": bank,
            "reference_body_positions": "packed body_pos_w"
            if recorded_positions is not None
            else "URDF forward kinematics",
            "steps_requested": args.steps,
            "reference_start_frame": 0,
            "action_sampling": "mode",
            "randomization_profile": "friction_motor_offsets"
            if args.randomize_context
            else "none",
            "contact_refresh_substeps": args.contact_refresh_substeps,
            "keep_after_done": False,
            "early_terminations_enabled": True,
            "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": file_sha256(args.checkpoint),
            "cumulative_env_frames": checkpoint.get("cumulative_env_frames"),
            "training_seconds": checkpoint.get("cumulative_train_seconds"),
            "initialization": checkpoint.get("imitationlab", {}).get("initialization"),
        }
        n = sum(r["valid_steps"] for r in results)
        aggregate = {
            "valid_transition_count": n,
            "num_evaluated_envs": len(results),
            "steps_executed": max(r["survival_steps"] for r in results),
            "survival_steps_mean": sum(r["survival_steps"] for r in results)
            / len(results),
            "tracking_success_rate": sum(r["tracking_success"] for r in results)
            / len(results),
        }
        metrics = {}
        for name, key in (
            ("tracking_mpjpe_mm", "mpjpe_l_mm"),
            ("tracking_mpjpe_g_mm", "mpjpe_g_mm"),
        ):
            total = sum(r[key] * r["valid_steps"] for r in results if r["valid_steps"])
            metrics[name] = {"mean": total / n if n else None, "count": n}
        report = {
            "metadata": meta,
            "aggregate": aggregate,
            "metrics": metrics,
            "per_environment": results,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(report, indent=2, allow_nan=False)
        with args.output.open("w" if args.overwrite else "x") as f:
            f.write(serialized + "\n")
        print(
            {
                "success": aggregate["tracking_success_rate"],
                "mpjpe_l_mm": metrics["tracking_mpjpe_mm"]["mean"],
                "training_seconds": meta["training_seconds"],
            }
        )
    finally:
        env.close()


def main(argv=None):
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
    train.add_argument("--batch-size", type=int)
    train.add_argument("--wm-batch-size", type=int)
    train.add_argument("--imagine-batch", type=int)
    train.add_argument("--horizon", type=int)
    train.add_argument("--critic-epochs", type=int)
    train.add_argument("--wm-batches-per-iter", type=int)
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
        "--world-model-backend",
        choices=("torch", "mlx"),
        help="mlx runs the world-model update as one compiled MLX function (mps only).",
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
    options, overrides = [], []
    for token in sys.argv[1:] if argv is None else argv:
        if token.startswith(("wm.", "agent.", "env.")) and "=" in token:
            overrides.append(token)
        else:
            options.append(token)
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
            for n in (args.critic_epochs, args.wm_batches_per_iter)
        ):
            parser.error("--critic-epochs and --wm-batches-per-iter must be positive")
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
    if args.device is None:
        args.device = "mps"
        if args.checkpoint and previous.get("backend") == "steel-metal":
            args.device = torch.device(previous.get("device", "mps")).type
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("The PyTorch MPS device is unavailable")
    if args.num_envs is None:
        args.num_envs = previous.get("num_envs", 128) if args.checkpoint else 128
    if args.seed is None:
        args.seed = previous.get("seed", 42) if args.checkpoint else 42
    resumed = previous if args.checkpoint and args.command == "train" else {}
    args.reset_fail_share = float(resumed.get("reset_fail_share", 0.3))
    if args.randomize_context is None:
        args.randomize_context = resumed.get("randomize_context", False)
    if args.contact_refresh_substeps is None:
        args.contact_refresh_substeps = resumed.get("contact_refresh_substeps", 2)
    qpos, bank, recorded_positions = open_reference(args.data)
    if (
        args.command == "train"
        and args.checkpoint
        and (saved_data := previous.get("data"))
    ):
        if any(
            saved_data.get(key) != bank.get(key)
            for key in ("qpos_sha256", "clips", "lengths")
        ):
            parser.error("--data bank identity differs from checkpoint")
    cfg = None
    if args.command == "train":
        cfg = _config(args, len(qpos), weights)
        _apply_overrides(parser, cfg, args, overrides)
        if min(cfg.wm.wm_batch_size, cfg.wm.imagine_batch) < 1:
            parser.error("World-model and imagination batch sizes must be positive")
        args.num_envs, args.seed, args.device = cfg.env.num_envs, cfg.seed, cfg.device
        wm = cfg.wm
        if not 0 <= args.reset_fail_share < 1:
            parser.error("env.reset_fail_share must be in [0, 1)")
        if not supports_mlx_ac(wm, args.device):
            wm.ac_update_backend = "torch"
        if (
            args.device != "mps"
            or wm.dynamics_model != "mlp"
            or not wm.wm_structured
            or wm.no_sync
        ):
            wm.wm_update_backend = "torch"
        if (
            args.device not in ("cpu", "mps")
            or args.num_envs < 1
            or args.contact_refresh_substeps not in range(1, 5)
        ):
            parser.error("Invalid Steel device, num_envs or contact_refresh_substeps")
        if wm.overlap_env_step and "real" in (wm.actor_source, wm.critic_source):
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
            goal_frames=10 if cfg and cfg.wm.goal_table else 0,
            body_table=bool(cfg and cfg.wm.reference_body_table),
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
        return _evaluate(library, bank, args, recorded_positions, weights, skill)
    apply_compile_options(cfg.wm)  # process-wide, before anything compiles
    env = SteelG1Env(
        library,
        args.num_envs,
        training=True,
        seed=args.seed,
        compile_post_step=cfg.wm.compile,
        discount=cfg.wm.gamma,
        reset_fail_share=args.reset_fail_share,
        skill=skill,
        randomize_context=args.randomize_context,
        contact_refresh_substeps=args.contact_refresh_substeps,
    )
    try:
        agent = {"supermimic": SuperMimic, "diffsr": DiffSR, "svg": SVG}[args.policy](
            env, cfg
        )
        initialization = previous.get("initialization")
        if args.init_from:
            if (
                weights["policy_meta"].get("goal_binding")
                != agent.policy_meta()["goal_binding"]
            ):
                raise ValueError("The source policy must match the G1 goal binding")
            agent.policy.load_state_dict(weights["policy_state_dict"])
            if agent.actor_avg is not None:
                agent.policy_avg.load_state_dict(weights["policy_state_dict"])
            restored = ["actor"]
            for name in ("dynamics", "critic"):
                if f"{name}_state_dict" in weights:
                    getattr(agent, name).load_state_dict(weights[f"{name}_state_dict"])
                    restored.append(name)
            initialization = {
                "checkpoint": str(args.init_from.resolve()),
                "sha256": file_sha256(args.init_from),
                "source_training_seconds": weights.get("cumulative_train_seconds"),
                "restored": restored,
            }
            if previous.get("initialization"):
                initialization["source_initialization"] = previous["initialization"]
        metadata = {
            "schema_version": 1,
            "task": TASK,
            "policy": args.policy,
            "interface": args.interface,
            "encoder": args.encoder_metadata,
            "seed": args.seed,
            "backend": "steel-metal",
            "data": {"directory": str(args.data.resolve()), **bank},
            "device": args.device,
            "num_envs": args.num_envs,
            "macos": platform.mac_ver()[0],
            "gpu": torch.backends.mps.get_name(),
            "torch_version": str(torch.__version__),
            "steel_metal_revision": "f005504f95709c20bb6ca2c2c00ac44291e648cd",
            "randomize_context": args.randomize_context,
            "reset_fail_share": args.reset_fail_share,
            "contact_refresh_substeps": args.contact_refresh_substeps,
            "mapped_references": bool(args.mapped_references),
            "initialization": initialization,
        }
        agent._run_metadata = metadata
        (agent.log_dir / "run.json").write_text(json.dumps(metadata, indent=2))
        (agent.log_dir / "config.json").write_text(
            json.dumps(dataclasses.asdict(cfg), indent=2, default=str)
        )
        if args.checkpoint:
            agent.load_model(str(args.checkpoint))
        agent.train()
    finally:
        env.close()


if __name__ == "__main__":
    main()
