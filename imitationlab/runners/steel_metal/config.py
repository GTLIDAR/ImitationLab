"""Build the resolved Steel training configuration."""

import dataclasses
from copy import deepcopy

import torch
from imitationlab.algorithms.supermimic import WMBPTTTrainerConfig
from imitationlab.runners.registry import DEFAULT_TASK as TASK

from .profiles import MAC_PROFILES, resolve_mac_profile


def apply_overrides(parser, cfg, args, overrides):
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
        if keys == ["wm", "compile"]:
            cfg.wm.compile_eager = cfg.wm.elementwise_3x3 = value
        if keys == ["env", "device"]:
            cfg.device = value
        elif keys == ["device"]:
            cfg.env.device = value


def build_config(args, rows, weights, profile=None):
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
    wm.log_interval_iters = 10
    wm.wm_batch_size = wm.imagine_batch = 256
    wm.horizon = 16
    if profile is not None and not args.checkpoint:
        for name, value in profile.wm.items():
            setattr(wm, name, deepcopy(value))
        wm.compile_eager = wm.elementwise_3x3 = wm.compile
    if args.interface != "explicit":
        wm.goal = "z"
        wm.goal_table = wm.actor_residual = False
        wm.task_model = (
            "imitationlab.envs.isaaclab.task_model.g1_task:G1LatentTrackingTask"
        )
    if args.policy == "diffsr":
        wm.dynamics_model, wm.wm_opt, wm.wm_structured = "diffsr", "adam", False
    if args.policy == "svg":
        wm.overlap_env_step = False
        wm.actor_source = "real"
        wm.actor_residual = False
    if args.device == "mps" and not args.checkpoint:
        wm.ac_update_backend = "mlx"
        wm.fused_adam = True
        wm.wm_update_backend = "mlx"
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
    if args.batch_size is not None:
        wm.wm_batch_size = wm.imagine_batch = args.batch_size
    if args.wm_batch_size is not None:
        wm.wm_batch_size = args.wm_batch_size
    if args.imagine_batch is not None:
        wm.imagine_batch = args.imagine_batch
    if args.horizon is not None:
        wm.horizon = args.horizon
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


def split_overrides(argv):
    options, overrides = [], []
    for token in argv:
        if token.startswith(("wm.", "agent.", "env.")) and "=" in token:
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
