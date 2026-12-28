"""Gym registration of the public G1 tracking task, ``imitation-g1-v1``."""

import gymnasium as gym

gym.register(
    id="imitation-g1-v1",
    entry_point="imitationlab.envs.isaaclab.envs.mdp2:MDP2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "imitationlab.envs.isaaclab.tasks.locomotion.config.g1.g1_env_cfg:ImitationG1EnvCfg",
        "agent_cfg_entry_point": f"{__name__}.agents.ppo_cfg:G1PPOConfig",
        "ppo_cfg_entry_point": f"{__name__}.agents.ppo_cfg:G1PPOConfig",
        "mbrl_cfg_entry_point": f"{__name__}.agents.mbrl_cfg:G1MBRLConfig",
    },
)
