"""Joint position targets of the policy's action.

``g1_action_target`` follows the MDP2 per-world calling convention.
"""

import warp as wp


@wp.func
def g1_action_target(
    world: int,
    action: wp.array2d(dtype=wp.float32),
    joint_ids: wp.array(dtype=wp.int32),
    default_q: wp.array(dtype=wp.float32),
    joint_offset: wp.array2d(dtype=wp.float32),
    action_scale: wp.array(dtype=wp.float32),
    target: wp.array2d(dtype=wp.float32),
):
    """Joint position targets; ``joint_offset`` is ``context[:, 1:30]``."""
    for j in range(joint_ids.shape[0]):
        target[world, joint_ids[j]] = (
            default_q[j] + joint_offset[world, j] + action_scale[j] * action[world, j]
        )


@wp.kernel
def g1_action_target_kernel(
    action: wp.array2d(dtype=wp.float32),
    joint_ids: wp.array(dtype=wp.int32),
    default_q: wp.array(dtype=wp.float32),
    joint_offset: wp.array2d(dtype=wp.float32),
    action_scale: wp.array(dtype=wp.float32),
    target: wp.array2d(dtype=wp.float32),
):
    g1_action_target(
        wp.tid(), action, joint_ids, default_q, joint_offset, action_scale, target
    )


def joint_position(action, target, context, cache, mask=None):
    w = cache["calibration"]
    wp.launch(
        g1_action_target_kernel,
        dim=len(action),
        device=str(action.device),
        inputs=[
            wp.from_torch(action),
            w["joint_ids"],
            w["default_q"],
            wp.from_torch(context[:, 1:30]),
            w["scale"],
            wp.from_torch(target),
        ],
    )
