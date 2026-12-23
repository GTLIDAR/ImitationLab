"""Run a resolved Steel training segment and record its provenance."""

import dataclasses
import json
import platform
import torch
from imitationlab.algorithms.common.model_based.speed_options import (
    apply_compile_options,
)
from imitationlab.algorithms.diffsr import DiffSR
from imitationlab.algorithms.supermimic import SuperMimic
from imitationlab.algorithms.svg import SVG
from imitationlab.envs.steel_metal.g1 import SteelG1Env
from imitationlab.runners.artifacts import file_sha256
from imitationlab.runners.registry import DEFAULT_TASK as TASK


def train(cfg, args, library, bank, skill, weights, previous, profile_name):
    apply_compile_options(cfg.mbrl)  # process-wide, before anything compiles
    env = SteelG1Env(
        library,
        args.num_envs,
        training=True,
        seed=args.seed,
        compile_post_step=cfg.mbrl.compile,
        discount=cfg.mbrl.gamma,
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
            "profile": profile_name,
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
