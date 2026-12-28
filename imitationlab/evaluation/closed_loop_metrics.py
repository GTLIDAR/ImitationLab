"""Shared closed-loop tracking metrics for interface evaluations."""

from __future__ import annotations

from typing import Any

import torch
from tensordict import TensorDictBase

from imitationlab.envs.isaaclab.contracts import mpjpe_local_global
from imitationlab.envs.isaaclab.task_model.g1_kinematics import G1_TRACKED_BODY_NAMES
from imitationlab.evaluation.env_access import unwrap_imitation_env


def quat_angle(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Rotation angle between unit quaternions that share one component order."""
    minus = torch.linalg.vector_norm(a - b, dim=-1)
    plus = torch.linalg.vector_norm(a + b, dim=-1)
    return 4.0 * torch.atan2(torch.minimum(minus, plus), torch.maximum(minus, plus))


def optional_flat_tensor(
    td: TensorDictBase,
    key: str | tuple[str, ...],
    *,
    num_envs: int,
    default: float | bool,
) -> torch.Tensor:
    """Read an optional TensorDict value as one CPU scalar per environment."""
    try:
        value = td.get(key)
    except KeyError:
        value = None
    if not isinstance(value, torch.Tensor):
        return torch.full((num_envs,), default)
    flat = value.detach().reshape(-1).cpu()
    if flat.numel() == 1 and num_envs > 1:
        flat = flat.expand(num_envs)
    if flat.numel() < num_envs:
        raise RuntimeError(
            f"Expected at least {num_envs} values for {key}, got {flat.numel()}."
        )
    return flat[:num_envs]


def resolve_existing_body_names(requested_names: list[str]) -> list[str]:
    """Keep only the metric bodies the env tracks against its reference."""
    names: list[str] = []
    for name in requested_names:
        if name not in G1_TRACKED_BODY_NAMES:
            print(f"[WARNING] Skipping untracked body metric target {name!r}.")
            continue
        names.append(str(name))
    return names


def body_tracking_tensors(
    env: Any,
    names: list[str],
) -> dict[str, torch.Tensor] | None:
    """Live and reference state of the named bodies, or ``None`` for no names.

    Positions are relative to the env origin, axes are the world's, velocities
    are link-origin and quaternions are WXYZ.
    """
    if len(names) == 0:
        return None
    base_env = unwrap_imitation_env(env)
    ids = [G1_TRACKED_BODY_NAMES.index(name) for name in names]
    keys = ("pos", "quat", "lin_vel", "ang_vel")
    out: dict[str, torch.Tensor] = {}
    for prefix, parts in (
        ("actual", base_env.g1_body_state_w()),
        ("ref", base_env.g1_reference_body_state_w()),
    ):
        for key, part in zip(keys, parts, strict=True):
            out[f"{prefix}_{key}"] = part[:, ids]
    return out


def tracking_metrics(
    env: Any,
    *,
    tracked_body_names: list[str],
    ee_body_names: list[str],
    tracking_success_root_height_threshold: float,
    tracking_success_root_ori_threshold: float,
) -> tuple[
    dict[str, torch.Tensor], tuple[torch.Tensor, torch.Tensor] | None, torch.Tensor
]:
    """Measure the common robot-to-reference errors after one control step."""
    base_env = unwrap_imitation_env(env)
    state = base_env.g1_state()
    rank, frame = base_env.g1_cursor()
    reference = base_env.g1_library.ref_state(rank, frame)
    root_pos, root_pos_ref = state[:, :3], reference[:, :3]
    root_pos_error = root_pos - root_pos_ref
    root_ori_error = quat_angle(state[:, 3:7], reference[:, 3:7])
    root_height_error = torch.abs(root_pos_error[:, 2])
    tracking_failure = torch.zeros_like(root_height_error, dtype=torch.bool)
    if float(tracking_success_root_height_threshold) > 0.0:
        tracking_failure |= root_height_error > float(
            tracking_success_root_height_threshold
        )
    if float(tracking_success_root_ori_threshold) > 0.0:
        tracking_failure |= root_ori_error > float(tracking_success_root_ori_threshold)

    def rmse(part: slice) -> torch.Tensor:
        return torch.sqrt(
            torch.mean((state[:, part] - reference[:, part]).square(), dim=-1)
        )

    metrics = {
        "tracking_failure": tracking_failure.float(),
        "root_pos_xyz_error_m": torch.linalg.vector_norm(root_pos_error, dim=-1),
        "root_pos_xy_error_m": torch.linalg.vector_norm(root_pos_error[:, :2], dim=-1),
        "root_height_error_m": root_height_error,
        "root_ori_error_rad": root_ori_error,
        "joint_pos_rmse_rad": rmse(slice(13, 42)),
        "joint_vel_rmse_radps": rmse(slice(42, 71)),
        "root_lin_vel_rmse_mps": rmse(slice(7, 10)),
        "root_ang_vel_rmse_radps": rmse(slice(10, 13)),
    }
    tracked_body_lin_vel: tuple[torch.Tensor, torch.Tensor] | None = None
    tracked = body_tracking_tensors(base_env, tracked_body_names)
    if tracked is not None:
        tracked_pos_error = torch.linalg.vector_norm(
            tracked["actual_pos"] - tracked["ref_pos"], dim=-1
        )
        tracked_ori_error = quat_angle(tracked["actual_quat"], tracked["ref_quat"])
        tracking_mpjpe_m, tracking_mpjpe_g_m = mpjpe_local_global(
            tracked["actual_pos"], root_pos, tracked["ref_pos"], root_pos_ref
        )
        body_lin_vel_error = torch.linalg.vector_norm(
            tracked["actual_lin_vel"] - tracked["ref_lin_vel"], dim=-1
        ).mean(dim=-1)
        body_ang_vel_error = torch.linalg.vector_norm(
            tracked["actual_ang_vel"] - tracked["ref_ang_vel"], dim=-1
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
        tracked_body_lin_vel = (
            tracked["actual_lin_vel"].detach(),
            tracked["ref_lin_vel"].detach(),
        )
    ee = body_tracking_tensors(base_env, ee_body_names)
    if ee is not None:
        metrics["ee_pos_error_m"] = torch.linalg.vector_norm(
            ee["actual_pos"] - ee["ref_pos"], dim=-1
        ).mean(dim=-1)
        metrics["ee_ori_error_rad"] = quat_angle(
            ee["actual_quat"], ee["ref_quat"]
        ).mean(dim=-1)
    return metrics, tracked_body_lin_vel, tracking_failure


class FallTracker:
    """Detect falls from raw root height and truncate metrics at the first fall.

    Why this is not read from the termination manager: under the full-horizon
    protocol every tracking termination is nulled, and `G1SonicTerminationsCfg`
    already sets `base_too_low = None`, so no fall term is registered at all.
    Anything keyed on terminations therefore reports zero falls whether or not
    the robot fell -- a missing detector is indistinguishable from no falls.
    Root height is observable regardless of which terms are active.

    Truncation matters because a fallen robot keeps accruing tracking error for
    the rest of the rollout while the reference walks away, so a full-horizon
    mean conflates "tracks badly" with "fell at step N". `mpjpe_prefall` answers
    only the first question; `fall_step` answers only the second.

    Batched counterpart of ``_PolicyTrackingMetrics`` in
    ``scripts/viz/compare_policy_reference.py``.
    """

    def __init__(
        self, num_envs: int, *, fall_height_m: float = 0.4, step_dt: float | None = None
    ) -> None:
        self._fall_height = float(fall_height_m)
        self._step_dt = None if step_dt is None else float(step_dt)
        self._steps = 0
        self.fall_step = torch.full((int(num_envs),), -1, dtype=torch.long)
        self.min_root_height = torch.full((int(num_envs),), float("inf"))
        # Per-metric running sums restricted to pre-fall steps.
        self._prefall_sums: dict[str, torch.Tensor] = {}
        self._prefall_counts = torch.zeros(int(num_envs), dtype=torch.long)

    @property
    def upright(self) -> torch.Tensor:
        """Environments that have not yet fallen."""
        return self.fall_step < 0

    def update(
        self, root_height: torch.Tensor, metrics: dict[str, torch.Tensor]
    ) -> None:
        """Record one control step. Call once per step, before metrics are masked."""
        height = root_height.detach().float().cpu().reshape(-1)
        self.min_root_height = torch.minimum(self.min_root_height, height)
        was_upright = self.upright
        breaching = height < self._fall_height
        # Accumulate over steps STRICTLY BEFORE the first breach, matching
        # `values[:fallen_at]` in the single-env reference. The breaching step
        # itself is already a collapsed pose, so including it would let the fall
        # contaminate the pre-fall average -- exactly what truncation exists to
        # prevent.
        contributing = was_upright & ~breaching
        if contributing.any():
            self._prefall_counts += contributing.long()
            for name, value in metrics.items():
                flat = value.detach().float().cpu().reshape(-1)
                total = self._prefall_sums.setdefault(name, torch.zeros_like(flat))
                total += torch.where(contributing, flat, torch.zeros_like(flat))
        newly_fallen = was_upright & breaching
        self.fall_step = torch.where(
            newly_fallen, torch.full_like(self.fall_step, self._steps), self.fall_step
        )
        self._steps += 1

    def summary(self) -> dict[str, Any]:
        fell = self.fall_step >= 0
        survived = torch.where(
            fell, self.fall_step, torch.full_like(self.fall_step, self._steps)
        )
        prefall = {
            f"{name}_prefall": (total / self._prefall_counts.clamp_min(1))
            for name, total in self._prefall_sums.items()
        }
        return {
            "fall_height_threshold_m": self._fall_height,
            "steps": int(self._steps),
            "fall_rate": float(fell.float().mean().item()),
            "fallen_env_count": int(fell.sum().item()),
            "fall_step": [int(v) if v >= 0 else None for v in self.fall_step.tolist()],
            "fall_time_s": [
                None if v < 0 or self._step_dt is None else float(v) * self._step_dt
                for v in self.fall_step.tolist()
            ],
            "survived_steps_mean": float(survived.float().mean().item()),
            "survived_fraction_mean": float(
                (survived.float() / max(self._steps, 1)).mean().item()
            ),
            "min_root_height_m": float(self.min_root_height.min().item()),
            # Averaged before the fall, so a collapsed robot can neither flatter
            # nor inflate the tracking numbers.
            **{name: float(values.mean().item()) for name, values in prefall.items()},
        }


def accumulate_metric(
    stats: dict[str, list[torch.Tensor]],
    metric_name: str,
    values: torch.Tensor,
    mask: torch.Tensor,
) -> None:
    """Append masked per-environment values to a metric accumulator."""
    selected = values.detach().cpu()[mask.cpu()]
    if selected.numel() == 0:
        return
    stats.setdefault(metric_name, []).append(selected.float())


def finalize_metric_stats(
    stats: dict[str, list[torch.Tensor]],
) -> dict[str, dict[str, float]]:
    """Convert metric accumulators to a common mean/std/count schema."""
    finalized: dict[str, dict[str, float]] = {}
    for name, chunks in sorted(stats.items()):
        values = torch.cat(chunks) if len(chunks) > 1 else chunks[0]
        finalized[name] = {
            "mean": float(values.mean().item()),
            "std": float(values.std(unbiased=False).item())
            if values.numel() > 1
            else 0.0,
            "count": int(values.numel()),
        }
    return finalized


def tensor_mean_std(values: torch.Tensor, mask: torch.Tensor) -> tuple[float, float]:
    """Return population mean and standard deviation over a boolean mask."""
    selected = values[mask]
    if selected.numel() == 0:
        return float("nan"), float("nan")
    return (
        float(selected.mean().item()),
        float(selected.std(unbiased=False).item()) if selected.numel() > 1 else 0.0,
    )
