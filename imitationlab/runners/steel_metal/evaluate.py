"""Score each motion from frame zero."""

import json
import torch
from imitationlab.algorithms.common.model_based.learner import deployed_policy
from imitationlab.envs.isaaclab.contracts.tracking_metrics import mpjpe_local_global
from imitationlab.envs.steel_metal.g1 import SteelG1Env
from imitationlab.runners.artifacts import file_sha256
from imitationlab.runners.registry import DEFAULT_TASK as TASK


@torch.no_grad()
def evaluate_checkpoint(library, bank, args, recorded_positions, checkpoint, skill):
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
                action = policy.module(
                    *(obs["state"][key[1]] for key in policy.in_keys)
                )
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
