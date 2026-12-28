"""Tracking errors of the live robot, their episode means and training health."""

import torch
import warp as wp

from .kinematics import body_velocity
from .rewards import ERROR_NAMES, METRIC_NAMES, g1_tracking_errors_kernel


class G1TrackingMetrics:
    """Measure the tracking errors each step and keep the metrics that are logged."""

    def __init__(self, num_envs, device, window):
        def zeros(*shape):
            return torch.zeros(shape, device=device)

        self.errors = zeros(num_envs, len(ERROR_NAMES))
        self.metrics = zeros(num_envs, len(METRIC_NAMES))
        self.episode_metrics = zeros(num_envs, len(METRIC_NAMES))
        # A manual cursor edit can change episode_length without scoring a sample.
        self.metric_count = zeros(num_envs)
        self.log_metrics = zeros(len(METRIC_NAMES))
        self.ewma_sum = zeros(2)
        self.ewma_weight = zeros()
        self.ewma_decay = 1.0 - 1.0 / float(window)

    def reset(self, mask):
        self.episode_metrics.masked_fill_(mask[:, None], 0.0)
        self.metric_count.masked_fill_(mask, 0.0)

    def record(self, done):
        """Add this step to the episode means and the running averages."""
        self.episode_metrics.add_(self.metrics)
        self.metric_count.add_(1.0)
        count = done.sum()
        means = self.episode_metrics / self.metric_count.clamp_min(1.0)[:, None]
        ended = torch.where(done[:, None], means, 0.0).sum(0) / count.clamp_min(1)
        self.log_metrics.copy_(torch.where(count > 0, ended, self.log_metrics))
        active = ~done
        decay = self.ewma_decay
        self.ewma_sum.mul_(decay).add_(
            torch.where(active[:, None], self.metrics[:, :2], 0.0).sum(0)
        )
        self.ewma_weight.mul_(decay).add_(active.sum())

    def publish(self, log):
        metrics = self.log_metrics.clone()
        for column, name in enumerate(METRIC_NAMES):
            log[f"Metrics/reference/{name}"] = metrics[column]
        weight = self.ewma_weight.clone()
        health = self.ewma_sum / weight.clamp_min(1.0)
        log["TrainHealth/mpjpe_l_mm_transition_ewma"] = health[0]
        log["TrainHealth/mpjpe_g_mm_transition_ewma"] = health[1]
        log["TrainHealth/transition_ewma_weight"] = weight


def init_errors(ctx, heading_velocity):
    pose = ctx.inputs["body_pose"]
    ctx.cache.update(
        body_lin=pose.new_empty((*pose.shape[:2], 3)),
        body_ang=pose.new_empty((*pose.shape[:2], 3)),
    )


def tracking_errors(
    live,
    action,
    actions,
    reference,
    frame,
    body_pose,
    body_com_vel,
    origins,
    heading_velocity,
    cache,
):
    """Read the previous action before the history event appends this step."""
    ref = cache["reference"]
    tracker = cache["metrics"]
    w = cache["calibration"]
    lin, ang = body_velocity(body_pose, body_com_vel, cache)
    v = wp.from_torch
    wp.launch(
        g1_tracking_errors_kernel,
        dim=len(live),
        device=str(live.device),
        inputs=[
            v(live),
            v(action),
            v(ref.table_indices(reference[:, 0])),
            v(frame),
            ref.table,
            v(body_pose, wp.transformf),
            v(lin, wp.vec3),
            v(ang, wp.vec3),
            v(origins, wp.vec3),
            w["body_ids"],
            w["soft_lower"],
            w["soft_upper"],
            heading_velocity,
            v(actions[:, -1]),
            v(tracker.errors),
            v(tracker.metrics),
        ],
    )
    return tracker.errors
