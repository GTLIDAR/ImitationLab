# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# ruff: noqa: E402

"""Script to run an environment with zero action agent."""

import argparse

from imitationlab.runners.launch_compat import add_launcher_args, launch_task

# add argparse arguments
parser = argparse.ArgumentParser(description="Zero agent for Isaac Lab environments.")
parser.add_argument(
    "--num-envs", type=int, default=None, help="Number of environments to simulate."
)
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--seed",
    type=int,
    default=42,
    help="Environment seed (the reference sampler needs one).",
)
parser.add_argument(
    "--manifest",
    type=str,
    default=None,
    help="Motion manifest (``env.data.manifest``) for the G1 tracking tasks; they need one.",
)
parser.add_argument(
    "--max-steps",
    type=int,
    default=None,
    help="Stop after this many steps. By default the agent runs until the app closes.",
)
add_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()


import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

import imitationlab.envs.isaaclab.tasks  # noqa: F401


def main():
    """Zero actions agent with Isaac Lab environment."""
    # parse configuration
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
    )
    if args_cli.manifest is not None:
        env_cfg.data.manifest = args_cli.manifest
    env_cfg.seed = args_cli.seed
    # create environment
    with launch_task(env_cfg, args_cli):
        env = gym.make(args_cli.task, cfg=env_cfg)
        sim = env.unwrapped.sim

        # print info (this is vectorized environment)
        print(f"[INFO]: Gym observation space: {env.observation_space}")
        print(f"[INFO]: Gym action space: {env.action_space}")
        # reset environment
        env.reset()
        # simulate environment
        step = 0
        while sim.is_running():
            if args_cli.max_steps is not None and step >= args_cli.max_steps:
                break
            step += 1
            # run everything in inference mode
            with torch.inference_mode():
                # compute zero actions
                actions = torch.zeros(
                    env.action_space.shape, device=env.unwrapped.device
                )
                # apply actions
                env.step(actions)

        # close the simulator
        env.close()


if __name__ == "__main__":
    main()
