"""Build the resolved Steel training configuration."""

import dataclasses
from copy import deepcopy

import torch
from imitationlab.algorithms.supermimic import ModelBasedTrainerConfig
from imitationlab.runners.registry import DEFAULT_TASK as TASK

from .profiles import MAC_PROFILES, resolve_mac_profile


def apply_overrides(parser, cfg, args, overrides):
    from typing import get_type_hints

    from omegaconf import OmegaConf
    from omegaconf.errors import OmegaConfBaseException

    for entry in overrides:
        path, sep, raw = entry.partition("=")
        keys = path.split(".")
        if not sep or keys[0] not in ("env", "agent", "mbrl") or len(keys) < 2:
            parser.error(f"Expected agent.*, mbrl.* or env.* key=value, got {entry!r}")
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
        if keys == ["mbrl", "compile"]:
            cfg.mbrl.compile_eager = cfg.mbrl.elementwise_3x3 = value
        if keys == ["env", "device"]:
            cfg.device = value
        elif keys == ["device"]:
            cfg.env.device = value


def build_config(args, rows, weights, profile=None):
    cfg = ModelBasedTrainerConfig()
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
    mbrl = cfg.mbrl
    mbrl.task_model = "imitationlab.envs.isaaclab.task_model.g1_task:G1TrackingTask"
    mbrl.actor_hidden = [256, 256, 128]
    mbrl.dynamics_hidden = [512, 512, 512]
    mbrl.critic_hidden = [256, 128]
    mbrl.dynamics_window = 4
    mbrl.dynamics_batches_per_iter = 3
    mbrl.env_steps_per_iter = 2
    mbrl.min_replay_steps = 64
    mbrl.dynamics_warmup_iters = 0
    mbrl.dynamics_lr = mbrl.actor_lr = mbrl.critic_lr = 0.0004
    mbrl.dynamics_structured = True
    mbrl.actor_residual = True
    mbrl.dynamics_mirror = 0.5
    mbrl.bf16 = False
    mbrl.action_clip = 20
    mbrl.gamma = 0.97
    mbrl.actor_ema = 0.995
    mbrl.reference_window = args.policy != "svg"
    mbrl.actor_opt = mbrl.dynamics_opt = "muon"
    mbrl.actor_lr_mult = 4.0
    mbrl.actor_lr_decay_return = 0.75
    mbrl.actor_lr_decay_len = 300
    mbrl.actor_lr_decay_by = 1400
    mbrl.contact_reward = 0.25
    mbrl.ref_contact_fix = True
    # Cache only banks whose two float32 tables fit in 2 GiB together.
    mbrl.goal_table = mbrl.reference_body_table = rows * (730 + 14 * 18) * 4 <= 2**31
    mbrl.log_interval_iters = 10
    mbrl.dynamics_batch_size = mbrl.imagine_batch = 256
    mbrl.horizon = 16
    if profile is not None and not args.checkpoint:
        for name, value in profile.mbrl.items():
            setattr(mbrl, name, deepcopy(value))
        mbrl.compile_eager = mbrl.elementwise_3x3 = mbrl.compile
    if args.interface != "explicit":
        mbrl.goal = "z"
        mbrl.goal_table = mbrl.actor_residual = False
        mbrl.task_model = (
            "imitationlab.envs.isaaclab.task_model.g1_task:G1LatentTrackingTask"
        )
    if args.policy == "diffsr":
        mbrl.dynamics_model, mbrl.dynamics_opt, mbrl.dynamics_structured = (
            "diffsr",
            "adam",
            False,
        )
    if args.policy == "svg":
        mbrl.overlap_env_step = False
        mbrl.actor_source = "real"
        mbrl.actor_residual = False
    if args.device == "mps" and not args.checkpoint:
        mbrl.ac_update_backend = "mlx"
        mbrl.fused_adam = True
        mbrl.dynamics_update_backend = "mlx"
    if args.init_from:
        saved = weights["dynamics_config"]
        for name in (
            "actor_arch",
            "actor_hidden",
            "actor_activation",
            "actor_latent_dim",
            "actor_residual",
        ):
            setattr(mbrl, name, saved[name])
        if "dynamics_state_dict" in weights:
            for name in ("dynamics_hidden", "dynamics_model", "dynamics_structured"):
                setattr(mbrl, name, saved[name])
        else:
            # A policy-only milestone needs a fitted model before its first actor gradient.
            mbrl.dynamics_warmup_iters = 64
        if "critic_state_dict" in weights:
            mbrl.critic_hidden = saved["critic_hidden"]
            mbrl.critic_activation = saved["critic_activation"]
        mbrl.actor_lr = 1e-5 if "dynamics_state_dict" in weights else 5e-5
        mbrl.dynamics_lr = mbrl.critic_lr = 1e-4
        mbrl.actor_opt = mbrl.dynamics_opt = "adam"
        mbrl.actor_lr_mult = 1.0
        mbrl.actor_lr_decay_return = mbrl.actor_lr_decay_by = None
        mbrl.actor_lr_decay_len = 0
    elif args.checkpoint:
        for name, value in weights["dynamics_config"].items():
            if hasattr(mbrl, name):
                setattr(mbrl, name, value)
    if args.batch_size is not None:
        mbrl.dynamics_batch_size = mbrl.imagine_batch = args.batch_size
    if args.dynamics_batch_size is not None:
        mbrl.dynamics_batch_size = args.dynamics_batch_size
    if args.imagine_batch is not None:
        mbrl.imagine_batch = args.imagine_batch
    if args.horizon is not None:
        mbrl.horizon = args.horizon
    if args.critic_epochs is not None:
        mbrl.critic_epochs = args.critic_epochs
    if args.dynamics_batches_per_iter is not None:
        mbrl.dynamics_batches_per_iter = args.dynamics_batches_per_iter
    if args.env_steps_per_iter is not None:
        mbrl.env_steps_per_iter = args.env_steps_per_iter
    if args.fused_adam is not None:
        mbrl.fused_adam = args.fused_adam
    if args.actor_critic_backend is not None:
        mbrl.ac_update_backend = args.actor_critic_backend
    if args.dynamics_backend is not None:
        mbrl.dynamics_update_backend = args.dynamics_backend
    if args.compile is not None:
        mbrl.compile = mbrl.compile_eager = mbrl.elementwise_3x3 = args.compile
    if args.overlap_env_step is not None:
        mbrl.overlap_env_step = args.overlap_env_step
    return cfg


def split_overrides(argv):
    options, overrides = [], []
    for token in argv:
        if token.startswith(("mbrl.", "agent.", "env.")) and "=" in token:
            overrides.append(token)
        else:
            options.append(token)
    return options, overrides


def validate_resume_bank(parser, previous, bank):
    saved_data = previous.get("data")
    if saved_data and any(
        saved_data.get(key) != bank.get(key)
        for key in ("qpos_sha256", "clips", "lengths")
    ):
        parser.error("--data bank identity differs from checkpoint")


def configure_runtime(parser, args, previous, overrides):
    """Resolve environment defaults before building the recipe and applying overrides."""
    if args.device is None:
        args.device = "mps"
        if args.checkpoint and previous.get("backend") == "steel-metal":
            args.device = torch.device(previous.get("device", "mps")).type
    # Automatic sizing uses the final learner device, including typed overrides.
    for option in overrides:
        key, _, value = option.partition("=")
        if key in ("env.device", "agent.device", "agent.env.device"):
            args.device = value.strip("'\"")
    profile = None
    profile_name = previous.get("profile", "off")
    if args.command == "train":
        if args.checkpoint:
            if args.hardware not in ("auto", "off"):
                parser.error("Resume restores the saved hardware profile")
        else:
            profile_name = resolve_mac_profile(args.hardware, args.device)
            profile = MAC_PROFILES.get(profile_name)
    if args.num_envs is None:
        args.num_envs = (
            previous.get("num_envs", 128)
            if args.checkpoint
            else (profile.num_envs if profile else 128)
        )
    if args.seed is None:
        args.seed = previous.get("seed", 42) if args.checkpoint else 42
    resumed = previous if args.checkpoint and args.command == "train" else {}
    args.reset_fail_share = float(
        resumed.get("reset_fail_share", profile.reset_fail_share if profile else 0.3)
    )
    if args.randomize_context is None:
        args.randomize_context = resumed.get("randomize_context", False)
    if args.contact_refresh_substeps is None:
        args.contact_refresh_substeps = resumed.get(
            "contact_refresh_substeps",
            profile.contact_refresh_substeps if profile else 2,
        )
    return profile_name, profile
