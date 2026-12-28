"""PPO settings for ``imitation-g1-v1``.

Both command interfaces publish one flat ``features`` term per group, so the
policy reads ``("policy", "features")`` and the critic ``("critic", "features")``.
The packed-data recipe (``experiments/recipes/g1/ppo.args``) adds running input
normalization on top of these defaults.
"""

from isaaclab.utils.configclass import configclass

from imitationlab.envs.isaaclab.tasks.common.agents import TrackingPPOConfig


@configclass
class G1PPOConfig(TrackingPPOConfig):
    def __post_init__(self):
        super().__post_init__()
        self.policy.input_keys = [("policy", "features")]
        self.value_function.input_keys = [("critic", "features")]
        self.ppo.entropy_coeff = 0.005
