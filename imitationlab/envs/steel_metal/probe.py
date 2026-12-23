"""Synchronous evaluation-guided resets with a private Steel simulation."""

from __future__ import annotations

import time
from typing import Any, Callable

import torch

from imitationlab.algorithms.common.model_based.learner import deployed_policy
from imitationlab.envs.steel_metal.g1 import SteelG1Env
from imitationlab.evaluation.dynamics.g1_eval_probe import EvalProbe, sweep_frames


class SteelEvalProbe(EvalProbe):
    def __init__(self, env, mbrl, run_dir):
        if env.g1_skill is not None:
            raise ValueError("Steel evaluation probes require the explicit interface.")
        if mbrl.eprobe_async or mbrl.eprobe_graph:
            raise ValueError(
                "Steel evaluation probes require eprobe_async=0 and eprobe_graph=False."
            )
        super().__init__(env, mbrl, run_dir, launch=False)
        self.library = env.g1_library
        self.device = env.device
        self.contact_refresh_substeps = env.contact_refresh_substeps

    @torch.no_grad()
    def tick(self, iteration: int, payload_fn: Callable[[], dict[str, Any]]) -> None:
        if iteration < self.start or iteration % self.every:
            return
        t0 = time.perf_counter()
        lead = self._select_sweep()
        data = payload_fn()
        with torch.random.fork_rng(devices=[]):
            env = SteelG1Env(
                self.library,
                self.num_worlds,
                training=False,
                contact_refresh_substeps=self.contact_refresh_substeps,
            )
            try:
                # The deployed policy's task owns its env, so its lifetime is one sweep.
                failures, steps, sweep_s = self._sweep(
                    env, deployed_policy(env, data, self.device), lead
                )
            finally:
                env.close()
        self.apply_result(failures, lead=lead)
        self.metrics.update(
            {
                "eprobe/pass_rate": 1
                - self.metrics["eprobe/failures"] / self.num_worlds,
                "eprobe/steps": float(steps),
                "eprobe/sweep_s": sweep_s,
                "eprobe/start_to_apply_s": time.perf_counter() - t0,
                "eprobe/applied_lag_iters": 0.0,
            }
        )

    def _sweep(self, env, policy, lead):
        t1 = time.perf_counter()
        start, stop = sweep_frames(
            self.lengths, self.ranks, self.tiles, lead, self.tile
        )
        obs, _ = env.reset(self.ranks, start)
        active = start < stop
        failures = torch.full_like(start, -1)
        steps = 0
        while bool(active.any()):
            action = policy.module(*(obs[group][key] for group, key in policy.in_keys))
            finite = action.isfinite().all(-1)
            obs, _, term, trunc, _ = env.step(
                torch.where((active & finite)[:, None], action, 0.0)
            )
            hit = active & (term | ~finite)
            # step_wait increments each eval cursor once and never autoresets.
            failures = torch.where(hit, env.frame - 1, failures)
            active &= ~(hit | trunc) & (env.frame < stop)
            steps += 1
        return failures, steps, time.perf_counter() - t1

    def state_dict(self) -> dict[str, Any]:
        return {
            **super().state_dict(),
            "probe_lead_rng": self.generator.get_state(),
            "probe_metrics": self.log_metrics(),
            # A successful sampled sweep may disable a previously nonuniform focus.
            "inactive_focus": None
            if self.focus_set
            else self.sampler.focus_q.cpu().clone(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        super().load_state_dict(state)
        if "probe_lead_rng" in state:
            self.generator.set_state(state["probe_lead_rng"].cpu())
        if state["eprobe_focus"] is None:
            q = state.get("inactive_focus")
            if q is None:
                q = torch.full_like(self.sampler.focus_q, 1 / self.sampler.num_bins)
            self.sampler.set_focus(q, 0.0)
            self.focus_set = False
        self.metrics = dict(state.get("probe_metrics", {}))
