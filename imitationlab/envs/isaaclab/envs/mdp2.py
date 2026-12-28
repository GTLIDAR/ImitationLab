"""Run a TaskCfg with Isaac Lab's native MDP2 lifecycle."""

import math
from collections.abc import Callable
from contextlib import nullcontext
from functools import partial
from itertools import groupby
from operator import itemgetter

import gymnasium as gym
import torch
import warp as wp
from isaaclab.utils.seed import configure_seed
from isaaclab_experimental.envs import MDP2RLEnv, MDP2RLEnvCfg as MDP2EnvCfg

from imitationlab.envs.isaaclab.envs._mjwarp_compat import install_mjwarp_compat


class MDP2Env(MDP2RLEnv):
    """Native MDP2 scheduling with the tensor and interface contracts used by our learners."""

    terminal_observation_is_post_step = True
    imitation_interface = None

    def __init__(self, cfg: MDP2EnvCfg, render_mode: str | None = None, **kwargs):
        # Gym callers can supply a config directly, without going through a launcher.
        if hasattr(cfg, "resolve"):
            cfg.resolve()
        install_mjwarp_compat()
        super().__init__(cfg, render_mode=render_mode, **kwargs)
        if hasattr(cfg, "bind"):
            try:
                self.imitation_interface = cfg.bind(self)
            except Exception:
                super().close()
                raise

    def _init_sim(self) -> None:
        scope = getattr(self.cfg, "scene_context", None)
        with scope(self) if scope else nullcontext():
            super()._init_sim()

    def _build(self, task, previous=None):
        # Device tables depend on the live scene and must stay out of saved configs.
        if hasattr(self.cfg, "bind_terms"):
            task = self.cfg.bind_terms(self, task)
        super()._build(task, previous)

    @property
    def max_episode_length(self):
        limit = super().max_episode_length
        if math.isfinite(limit):
            return limit
        return getattr(self.imitation_interface, "episode_limit", limit)

    def _views(self, buffers):
        # Expose frames directly in live and terminal observations.
        observations = super()._views(buffers)
        if isinstance(observations.get("images"), dict):
            observations["images"] = observations["images"]["frames"]
        return observations

    def _bind(self) -> None:
        super()._bind()
        spaces = self.single_observation_space.spaces
        if isinstance(spaces.get("images"), gym.spaces.Dict):
            spaces["images"] = spaces["images"]["frames"]
            self.observation_space = gym.vector.utils.batch_space(
                self.single_observation_space, self.num_envs
            )

    def reset(self, seed: int | None = None, options: dict | None = None):
        interface = self.imitation_interface
        if seed is not None and hasattr(interface, "reseed"):
            seed = configure_seed(seed)
            interface.reseed(seed)
        result = super().reset(seed=seed, options=options)
        if hasattr(interface, "publish_logs"):
            interface.publish_logs()
        return result

    def step(self, action: torch.Tensor):
        interface = self.imitation_interface
        if hasattr(interface, "before_step"):
            interface.before_step()
        result = super().step(action)
        if hasattr(interface, "after_step"):
            interface.after_step()
        if hasattr(interface, "publish_logs"):
            interface.publish_logs()
        if getattr(interface, "clone_transition", False):
            obs, reward, terminated, truncated, extras = result
            return obs, reward.clone(), terminated.clone(), truncated.clone(), extras
        return result

    def close(self) -> None:
        try:
            if not self._is_closed and hasattr(self.imitation_interface, "on_close"):
                self.imitation_interface.on_close()
        finally:
            super().close()

    def _capture_step(self) -> list[Callable[[], None]]:
        # Isaac Lab 3.1 enters a Torch allocator pool inside Warp capture.
        # Torch 2.16 expects a Torch-owned graph at that point. Enter the same
        # pool first, then join the backend's stream once capture has begun.
        if torch.__version__ < (2, 16):
            return super()._capture_step()
        runs = []
        for enabled, group in groupby(self._work, key=itemgetter(0)):
            steps = [fn for _, fn in group]
            if not enabled:
                runs.extend(steps)
                runs.append(self.sim.forward)
                continue

            def record(steps=steps):
                with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(self.device))):
                    for fn in steps:
                        fn()

            with torch.cuda.use_mem_pool(self._pool):
                graph = self.sim.backend_manager.capture(record)
            runs.append(partial(wp.capture_launch, graph))
            self.num_graphs += 1
            if len(steps) == len(self._work):
                self._step_graph = graph
        return runs
