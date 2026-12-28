"""Full-clip G1 evaluation. Score only the first episode in each pinned world."""

import time

import numpy as np
import torch

from imitationlab.envs.isaaclab.task_model.g1_kinematics import root_tracking_errors


def tracking_risk(library, state):
    """Largest fraction of either G1 tracking-failure limit in the current observation."""
    rank, frame = state["reference_cursor"][:, :2].long().unbind(-1)
    dz, tilt = root_tracking_errors(
        state["root_state"][:, -13:], library.ref_state(rank, frame)
    )
    return torch.maximum(dz.abs() / 0.25, tilt.abs() / 0.8)


def recovery_trials(env, policy, pool, *, record_risk=False):
    """Repeat a training pool in parallel and keep only complete, equally sized copies."""
    pool = np.asarray(pool)
    if (
        pool.ndim != 1
        or pool.dtype.kind not in "iu"
        or not 0 < len(pool) <= env.num_envs
        or len(np.unique(pool)) != len(pool)
        or pool.min() < 0
        or pool.max() >= len(env.reference.length)
    ):
        raise ValueError(
            "Expected unique ranks in the training bank, fitting in one batch."
        )
    copies = env.num_envs // len(pool)
    count = copies * len(pool)
    selection = np.resize(pool, env.num_envs).tolist()
    env.set_pinned_selection(selection, 0)
    obs, _ = env.reset()
    actual, frame = env.g1_cursor()
    if actual.tolist() != selection or frame.any():
        raise RuntimeError("Unexpected motion or reset frame in review pool")
    last = env.reference.length[pool].cpu().numpy() - 1
    steps, lost, pending, _, *risk = first_episodes(
        env, policy, obs, count, int(last.max()), record_risk=record_risk
    )
    limits = np.tile(last, copies)
    if (
        pending.any()
        or (steps <= 0).any()
        or (steps > limits).any()
        or (steps[~lost] != limits[~lost]).any()
    ):
        raise RuntimeError("Incomplete training screen")
    result = dict(rank=np.tile(pool, copies), steps=steps, failed=lost)
    if record_risk:
        peak, at, terminal = risk
        result.update(
            peak_risk=peak,
            peak_step=at,
            terminal_height_error_m=terminal[:, 0],
            terminal_tilt_error=terminal[:, 1],
        )
    return result


def sweep(env, policy, ranks, *, sort=True, cap=None, record_risk=False):
    """Return one row per requested bank rank, preserving the caller's order."""
    lengths = env.reference.length.cpu().numpy()
    ranks = np.asarray(ranks)
    if (
        ranks.ndim != 1
        or ranks.dtype.kind not in "iu"
        or not len(ranks)
        or ranks.min() < 0
        or ranks.max() >= len(lengths)
        or len(np.unique(ranks)) != len(ranks)
    ):
        raise ValueError("Expected nonempty, distinct integer ranks within the bank")
    limits = lengths[ranks] - 1
    if limits.min() < 1 or limits.max() >= env.max_episode_length:
        raise ValueError("Every clip needs a transition and must finish before timeout")
    if cap is not None and cap < 1:
        raise ValueError("Step cap must be positive")
    order = np.argsort(-limits, kind="stable") if sort else np.arange(len(ranks))
    n = env.num_envs
    steps = np.zeros(len(ranks), dtype=np.int64)
    failed = np.zeros(len(ranks), dtype=bool)
    unfinished = np.zeros_like(failed)
    adjusted = np.zeros_like(failed)
    errors = np.zeros((len(ranks), 2), dtype=np.float64)
    peaks = np.zeros(len(ranks), dtype=np.float32)
    peak_steps = np.zeros_like(steps)
    terminal = np.zeros((len(ranks), 2), dtype=np.float32)
    started = time.perf_counter()
    for i in range(0, len(order), n):
        rows = order[i : i + n]
        batch = ranks[rows].tolist() + [0] * (n - len(rows))
        env.set_pinned_selection(batch, 0)
        obs, _ = env.reset()
        clips, frames = env.g1_cursor()
        if clips.tolist() != batch or frames.any().item():
            raise RuntimeError("Reset did not select requested ranks at frame zero")
        if getattr(env, "start_adjusted", None) is not None:
            adjusted[rows] = env.start_adjusted[: len(rows)].cpu().numpy()
        horizon = int(limits[rows].max())
        with torch.inference_mode():
            count, lost, pending, sums, peak, peak_step, delta = first_episodes(
                env,
                policy,
                obs,
                len(rows),
                min(cap, horizon) if cap else horizon,
                record_risk,
            )
        peaks[rows], peak_steps[rows] = peak, peak_step
        if record_risk:
            terminal[rows] = delta
        steps[rows], failed[rows], errors[rows] = count, lost, sums
        unfinished[rows] = pending
        expected = limits[rows]
        if (pending & (expected <= (cap or horizon))).any():
            raise RuntimeError("Unfinished clip at reference end")
        if cap:
            expected = np.minimum(expected, cap)
        if (count > expected).any() or (count[~lost] != expected[~lost]).any():
            raise RuntimeError("Episode length disagrees with reference completion")
        print(
            f"Scored {i + len(rows)}/{len(order)} clips, {failed.sum()} failures, "
            f"{time.perf_counter() - started:.1f} s",
            flush=True,
        )

    # Match evaluate_checkpoint: include the terminal step in survival only.
    valid = steps - (~unfinished)
    means = errors / np.maximum(1, valid[:, None])
    means[valid == 0] = np.nan
    return dict(
        ranks=ranks,
        start_adjusted=adjusted,
        clip_lengths=limits + 1,
        steps=steps,
        failed=failed,
        finished=~(failed | unfinished),
        unfinished=unfinished,
        valid_counts=valid,
        mpjpe_l_mm=means[:, 0],
        mpjpe_g_mm=means[:, 1],
        **(
            dict(
                peak_risk=peaks,
                peak_step=peak_steps,
                terminal_height_error_m=terminal[:, 0],
                terminal_tilt_error=terminal[:, 1],
            )
            if record_risk
            else {}
        ),
    )


# Training reuses the action buffer allocated on the first step. Leave
# inference mode to evaluation-only callers so that buffer stays mutable.
@torch.no_grad()
def first_episodes(env, policy, obs, size, horizon, record_risk=False):
    """Collect outcomes only through the first termination of each pinned world."""
    active = torch.arange(env.num_envs, device=env.device) < size
    failed = torch.zeros_like(active)
    invalid = torch.zeros_like(active)
    nonfinite = torch.zeros_like(active)
    steps = torch.zeros_like(active, dtype=torch.long)
    peak = torch.zeros_like(active, dtype=torch.float32)
    peak_step = torch.zeros_like(steps)
    sums = torch.zeros((env.num_envs, 2), device=env.device, dtype=torch.float64)
    if record_risk:
        ranks = obs["state"]["reference_cursor"][:, 0].long().clone()
        last_root = torch.zeros((env.num_envs, 13), device=env.device)
    for _ in range(horizon):
        if record_risk:
            # Keep the last actionable warning separate from the terminal error.
            risk = tracking_risk(env.g1_library, obs["state"])
            higher = active & (risk > peak)
            peak_step = torch.where(higher, steps, peak_step)
            peak = torch.where(higher, risk, peak)
            nonfinite |= active & ~torch.isfinite(risk)
        action = policy.module(*(obs[group][key] for group, key in policy.in_keys))
        obs, reward, terminated, truncated, info = env.step(action)
        # Score MPJPE before termination as in the public evaluator, but reject
        # invalid transitions even if the very last step reports completion.
        nonfinite |= active & (
            ~torch.isfinite(action.reshape(env.num_envs, -1)).all(1)
            | ~torch.isfinite(reward.reshape(env.num_envs))
            | ~torch.isfinite(env.metrics.metrics[:, :2]).all(1)
        )
        terms = env.last_termination_terms()
        done = terminated | truncated
        lost = terms["tracking_failed"]
        end = terms["reference_finished"]
        invalid |= active & (terms["time_out"] | (done != (lost | end)))
        failed |= active & lost  # A failure on the last frame still fails.
        steps += active
        if record_risk:
            # The normal observation has already reset on a terminal transition.
            final = info["final_obs"]["state"]
            rank, frame = final["reference_cursor"][:, :2].long().unbind(-1)
            ending = active & done
            invalid |= ending & ((rank != ranks) | (frame != steps))
            last_root = torch.where(
                ending[:, None], final["root_state"][:, -13:], last_root
            )
        active &= ~done
        sums += torch.where(active[:, None], env.metrics.metrics[:, :2], 0.0)
    delta = None
    if record_risk:
        ref = env.g1_library.ref_state(ranks, steps)
        delta = torch.stack(root_tracking_errors(last_root, ref), dim=1)
        nonfinite[:size] |= (~active[:size]) & ~delta[:size].isfinite().all(1)
        delta = delta.masked_fill(active[:, None], torch.nan)[:size].cpu().numpy()
    if invalid.any().item():
        raise RuntimeError("Unfinished clip, timeout or inconsistent termination")
    if nonfinite.any().item():
        raise RuntimeError("Non-finite action, reward or tracking error")
    result = tuple(
        x[:size].cpu().numpy() for x in (steps, failed, active, sums, peak, peak_step)
    )
    return (*result, delta)


def summarize(result):
    valid = result["valid_counts"]
    count = int(valid.sum())
    summary = dict(
        clips=len(valid),
        failed=int(result["failed"].sum()),
        finished=int(result["finished"].sum()),
        unfinished=int(result["unfinished"].sum()),
        success=float((~result["failed"]).mean()),
        transitions=int(result["steps"].sum()),
        valid_transitions=count,
        survival_seconds=float(result["steps"].mean()) * 0.02,
    )
    for key in ("mpjpe_l_mm", "mpjpe_g_mm"):
        summary[key] = (
            float(np.average(result[key][valid > 0], weights=valid[valid > 0]))
            if count
            else None
        )
    return summary
