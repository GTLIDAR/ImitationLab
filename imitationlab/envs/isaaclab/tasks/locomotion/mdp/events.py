"""Reset once per episode and advance shared histories once per control step."""

import torch
import warp as wp
from newton import ModelFlags

from .history import (
    commit_separated_legs,
    reset_joint_offsets,
    g1_masked_reset_kernel,
    append_history,
    shift_history,
)


def reset_reference(mask, cache, terminated, rank, start, context, randomize_context):
    """Only this event samples. The command publishes its result after reset."""
    reference = cache["reference"]
    sampler = cache["sampler"]
    sampler.end_episodes_masked(mask, terminated)
    ranks, frames, bins = reference.draw_starts(mask, sampler)
    rank.copy_(torch.where(mask, ranks.float(), rank))
    start.copy_(torch.where(mask, frames.float(), start))
    if reference.window is not None:
        reference.window.advance(rank, start, mask)
    sampler.begin_episodes_masked(mask, ranks, frames, bins)
    if randomize_context:
        wp.launch(
            reset_joint_offsets,
            dim=len(mask),
            device=str(mask.device),
            inputs=[
                wp.from_torch(mask),
                wp.uint64(reference.seed),
                wp.from_torch(reference.reset_counter),
                wp.from_torch(context),
            ],
        )


def reset_history(
    mask,
    cache,
    origins,
    rank,
    start,
    states,
    actions,
    proprio,
    context,
    pose,
    com_vel,
    q,
    qd,
    target,
    reset_noise,
    observation_noise,
    reset_shoulder_guard,
):
    reference = cache["reference"]
    w = cache["calibration"]
    v = wp.from_torch
    wp.launch(
        g1_masked_reset_kernel,
        dim=len(mask),
        device=str(mask.device),
        inputs=[
            v(mask),
            v(reference.table_indices(rank)),
            v(start),
            reference.table,
            w["default_q"],
            w["noise_width"],
            w["lower"],
            w["upper"],
            w["joint_ids"],
            v(origins, wp.vec3),
            w["com_pos_b"],
            reset_noise,
            observation_noise,
            reset_shoulder_guard
            and not reference.pinned
            and reference.explicit is None,
            wp.uint64(reference.seed),
            v(reference.reset_counter),
            v(context),
            v(pose, wp.transformf),
            v(com_vel, wp.spatial_vectorf),
            v(q),
            v(qd),
            v(target),
            v(states),
            v(actions),
            v(proprio),
        ],
    )
    if "separate" in cache:
        # The reset kernel has already applied joint noise and the hard limits.
        # Leg separation applies only at frame zero and never edits the reference.
        moved = cache["separate"](states[:, 0, 13:42], mask, start)
        cache["start_adjusted"].copy_(moved)
        wp.launch(
            commit_separated_legs,
            dim=len(mask),
            device=str(mask.device),
            inputs=[
                v(moved),
                w["joint_ids"],
                w["default_q"],
                w["noise_width"],
                observation_noise,
                wp.uint64(reference.seed),
                v(reference.reset_counter),
                v(context),
                v(q),
                v(target),
                v(states),
                v(proprio),
            ],
        )
    cache["metrics"].reset(mask)


def advance_history(
    cache,
    live,
    frame,
    rank,
    action,
    states,
    actions,
    proprio,
    context,
    observation_noise,
):
    reference = cache["reference"]
    w = cache["calibration"]
    v = wp.from_torch
    counter = cache["noise_counter"]
    counter.add_(1)
    rings = [v(states), v(actions), v(proprio)]
    wp.launch(
        shift_history,
        dim=(len(frame), proprio.shape[2]),
        device=str(frame.device),
        inputs=rings,
    )
    wp.launch(
        append_history,
        dim=len(frame),
        device=str(frame.device),
        inputs=[
            v(live),
            v(action),
            v(context),
            v(reference.table_indices(rank)),
            v(frame),
            reference.table,
            w["default_q"],
            w["noise_width"],
            observation_noise,
            wp.uint64(reference.seed),
            v(counter),
            *rings,
        ],
    )


def record_transition(env):
    """Run after EVALUATE, while the sampler can still credit the ending episode."""
    interface = env.imitation_interface
    transition = env.transition
    sampler = interface.g1_reset_sampler
    sampler.accumulate(transition.rewards.torch)
    if sampler.fail_at_bin_exit:
        rank, frame = interface.g1_cursor()
        risk = interface.tracking_risk
        if risk is None:
            # A custom termination need not provide the G1 kernel's risk output.
            risk = interface.g1_task.termination_risk(
                interface.history.states[:, -1:], rank, frame
            ).squeeze(1)
        sampler.record_bin_exits(
            rank,
            frame,
            risk,
            transition.done.torch,
            transition.terminated.torch,
        )
    interface.metrics.record(transition.done.torch)
    interface._log_rewards.copy_(transition.reward_terms.torch.mean(0))


def randomize_startup(ctx, randomize_context, clean_friction):
    """One friction and torso COM offset per environment, fixed afterwards."""

    robot = ctx.entity("robot")
    sim = ctx.scene_data.sim
    context = ctx.state["context"]
    ground_mu = 0.3
    if randomize_context:
        context[:, 0].uniform_(0.3, 1.2)
        width = context.new_tensor([0.025, 0.05, 0.05])
        context[:, 30:33] = (
            2 * torch.rand(ctx.num_worlds, 3, device=context.device) - 1
        ) * width
    else:
        ground_mu = float(clean_friction)
        context[:, 0] = ground_mu
    torso_id = robot.find_bodies("torso_link")[0][0]
    com = robot.data.body_com_pos_b.torch[:, torso_id].clone()
    robot.set_coms_index(
        coms=(com + context[:, 30:33]).unsqueeze(1), body_ids=[torso_id]
    )
    manager = sim.backend_manager
    model = manager.backend.model
    mu = robot._root_view.get_attribute("shape_material_mu", model)[:, 0]
    wp.to_torch(mu)[:] = context[:, :1]
    # MuJoCo combines friction with max(), so the ground is the range floor.
    shape_body = wp.to_torch(model.shape_body)
    wp.to_torch(model.shape_material_mu)[shape_body < 0] = ground_mu
    manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
    sim.forward()
