import warp as wp
from imitationlab.envs.isaaclab.tasks.locomotion.mdp.kinematics import (
    G1Chain,
    G1Reference,
    GOAL_FRAME_DIM,
    reference_row,
)
from imitationlab.envs.isaaclab.tasks.locomotion.mdp.observations import (
    _write_critic_features,
    _write_goal_frame,
)


@wp.kernel
def g1_critic_features_kernel(
    state: wp.array2d(dtype=wp.float32),
    context: wp.array2d(dtype=wp.float32),
    rank: wp.array(dtype=wp.float32),
    frame: wp.array(dtype=wp.float32),
    ref: G1Reference,
    chain: G1Chain,
    out: wp.array2d(dtype=wp.float32),
):
    """Write the current critic features for each world."""
    w = wp.tid()
    row = reference_row(ref, int(rank[w]), int(frame[w]))
    _write_critic_features(out[w], state[w], context[w], ref, row, chain)


@wp.kernel
def g1_goal_kernel(
    rank: wp.array(dtype=wp.float32),
    frame: wp.array(dtype=wp.float32),
    ref: G1Reference,
    out: wp.array2d(dtype=wp.float32),
):
    """(W, 730); dim (W, 10)."""
    w, h = wp.tid()
    _write_goal_frame(out[w], h * GOAL_FRAME_DIM, ref, int(rank[w]), int(frame[w]), h)
