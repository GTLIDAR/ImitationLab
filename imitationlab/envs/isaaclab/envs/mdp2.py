"""Run a tracking TaskCfg with Isaac Lab's native MDP2 lifecycle."""

from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager, nullcontext
from functools import partial
from itertools import groupby
from operator import itemgetter

import torch
import warp as wp
from isaaclab.utils import configclass
from isaaclab_experimental.envs import MDP2RLEnv, MDP2RLEnvCfg

from imitationlab.envs.isaaclab.envs._mjwarp_compat import install_mjwarp_compat

PostStepHook = Callable[["TrackingEnv", tuple], None]
"""Called as ``hook(env, step_result)`` after each step. It must not modify the result."""


@configclass
class TrackingEnvCfg(MDP2RLEnvCfg):
    """Optional setup scope after creating the simulator, before building the scene."""

    scene_context: Callable[[MDP2RLEnv], AbstractContextManager] | None = None


class TrackingEnv(MDP2RLEnv):
    """Preserve upstream scheduling, autoreset and borrowed transition buffers.

    ``post_step_hooks`` are host-side monitors. They live on the instance, not in
    the config, so the config stays serializable.
    """

    terminal_observation_is_post_step: bool = True
    """``extras["final_obs"]`` holds the observations after the step, before reset."""

    post_step_hooks: tuple[PostStepHook, ...] | None = None

    def __init__(
        self,
        cfg: TrackingEnvCfg,
        render_mode: str | None = None,
        *,
        post_step_hooks: Iterable[PostStepHook] | None = None,
        **kwargs,
    ) -> None:
        # Must precede the solver's first kernel launch.
        install_mjwarp_compat()
        super().__init__(cfg, render_mode=render_mode, **kwargs)
        if post_step_hooks:
            self.post_step_hooks = tuple(post_step_hooks)

    def add_post_step_hook(self, hook: PostStepHook) -> None:
        self.post_step_hooks = (*(self.post_step_hooks or ()), hook)

    def step(self, action: torch.Tensor):
        result = super().step(action)
        if self.post_step_hooks is not None:
            for hook in self.post_step_hooks:
                hook(self, result)
        return result

    def _init_sim(self) -> None:
        scope = getattr(self.cfg, "scene_context", None)
        with scope(self) if scope else nullcontext():
            super()._init_sim()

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
