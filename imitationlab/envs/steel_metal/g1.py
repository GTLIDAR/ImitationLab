"""G1 live observation, reset and transition contract on Steel Metal."""

from __future__ import annotations

import torch

from imitationlab.envs.isaaclab.contracts.g1_reset_sampling import G1ResetSampler
from imitationlab.envs.isaaclab.task_model.g1_math import (
    CONTROL_DT,
    G1MDP,
    RESET_NOISE_WIDTHS,
    soft_joint_limits,
)
from imitationlab.envs.isaaclab.task_model.quat import quat_exp, quat_mul
from imitationlab.envs.steel_metal.physics import SteelG1Physics


class SteelG1Env:
    step_dt = CONTROL_DT
    control_substeps = 4

    def __init__(
        self,
        library,
        num_envs: int,
        *,
        training: bool,
        skill=None,
        seed: int = 0,
        contact_refresh_substeps: int = 2,
        randomize_context: bool = False,
        compile_post_step: bool = False,
        discount: float = 0.99,
        reset_fail_share: float = 0.3,
    ):
        self.device = library.device
        self.batch_size = torch.Size((num_envs,))
        self.physics = SteelG1Physics(
            num_envs,
            self.device,
            contact_refresh_substeps=contact_refresh_substeps,
            randomize_context=randomize_context,
        )
        if compile_post_step:
            self._post_step = torch.compile(
                self._post_step, fullgraph=True, dynamic=False
            )
        self.randomize_context = randomize_context
        self.contact_refresh_substeps = contact_refresh_substeps
        self.seed = seed
        self.training = training
        self.g1_skill = skill
        self.g1_library = library
        self.g1_default_q = self.physics.default_q
        self.g1_action_scale = self.physics.action_scale
        self.g1_mdp = G1MDP(library, self.g1_default_q)
        self.limits = soft_joint_limits(self.device)
        self.g1_reset_sampler = G1ResetSampler(
            library.length,
            num_envs=num_envs,
            discount=discount,
            fail_share=reset_fail_share if training else 0.0,
        )
        self.ids = torch.arange(num_envs, device=self.device)
        self.rank = torch.zeros_like(self.ids)
        self.frame = torch.zeros_like(self.ids)
        self.steps = torch.zeros_like(self.ids)
        self.states = torch.zeros(num_envs, 10, 71, device=self.device)
        self.actions = torch.zeros(num_envs, 10, 29, device=self.device)
        self.proprio = torch.zeros(num_envs, 10, 99, device=self.device)
        self.context = torch.zeros(num_envs, 33, device=self.device)
        self.context[:, 0] = self.physics.friction
        self.reset_width = self.context.new_tensor(
            [value for widths in RESET_NOISE_WIDTHS.values() for value in widths]
        )

    def reset(self, ranks=None, frames=None):
        self._reset(self.ids, ranks, frames)
        return self.observation(), {}

    def _reset(self, ids, ranks=None, frames=None):
        if ranks is None:
            if frames is not None:
                raise ValueError("Explicit reset frames require clip ranks.")
            ranks, frames, bins = self.g1_reset_sampler.sample(len(ids))
        else:
            frames = torch.zeros_like(ranks) if frames is None else frames
            bins = None
        state = self.g1_library.ref_state(ranks, frames).clone()
        if self.training:
            noise = state.new_empty(len(ids), 12).uniform_(-1, 1) * self.reset_width
            state[:, :3] += noise[:, :3]
            state[:, 3:7] = quat_mul(quat_exp(noise[:, 3:6]), state[:, 3:7])
            state[:, 7:13] += noise[:, 6:]
            state[:, 13:42] += torch.empty_like(state[:, 13:42]).uniform_(-0.1, 0.1)
        state[:, 13:42] = state[:, 13:42].clamp(self.limits[:, 0], self.limits[:, 1])
        if self.randomize_context:
            self.context[ids, 1:30] = torch.empty_like(state[:, 13:42]).uniform_(
                -0.01, 0.01
            )
        self.physics.reset(ids, state)
        self.g1_reset_sampler.begin_episodes(ids, ranks, frames, bins=bins)
        self.rank[ids], self.frame[ids], self.steps[ids] = ranks, frames, 0
        self.states[ids] = state[:, None]
        self.actions[ids] = 0
        self.proprio[ids] = self.g1_mdp.proprio(
            state,
            self.actions[ids, -1],
            self.context[ids],
            ranks,
            frames,
            self.training,
        )[:, None]

    def observation(self, ids=slice(None)):
        states = self.states[ids]
        return {
            "state": {
                "root_state": states[:, :, :13].flatten(1),
                "joint_state": states[:, :, 13:].flatten(1),
                "last_action": self.actions[ids].flatten(1),
                "reference_cursor": torch.stack(
                    (self.rank[ids], self.frame[ids], self.steps[ids]), -1
                ).float(),
                "sim_context": self.context[ids],
                "proprio_history": self.proprio[ids].flatten(1),
            }
        }

    def step(self, action):
        self.step_async(action)
        return self.step_wait()

    @torch.no_grad()
    def step_async(self, action):
        """Start the step; ``step_wait`` returns it. The solver runs meanwhile, so
        a learner can update between the two (``mbrl.overlap_env_step``)."""
        self.physics.begin_step(action, self.context[:, 1:30])
        self._action = action

    @torch.no_grad()
    def step_wait(self):
        action = self._action
        failed = self.physics.finish_step()
        state = self.physics.state()
        self.frame += 1
        self.steps += 1
        ref = self.g1_library.gather(self.rank, self.frame)
        state, action, failed, reward, prop, terminated, truncated = self._post_step(
            state, action, failed, ref
        )
        self.states = torch.cat((self.states[:, 1:], state[:, None]), 1)
        self.actions = torch.cat((self.actions[:, 1:], action[:, None]), 1)
        self.proprio = torch.cat((self.proprio[:, 1:], prop[:, None]), 1)
        extras = {}
        if self.training:
            self.g1_reset_sampler.accumulate(reward)
            ids = torch.where(terminated | truncated)[0]
            if len(ids):
                extras["final_obs"] = {
                    "_env_ids": ids,
                    "valid": ~failed[ids],
                    "obs": self.observation(ids),
                }
                self.g1_reset_sampler.end_episodes(ids, terminated[ids])
                self._reset(ids)
        return self.observation(), reward, terminated, truncated, extras

    def _post_step(self, state, action, failed, ref):
        failed = (
            failed | ~torch.isfinite(state).all(-1) | ~torch.isfinite(action).all(-1)
        )
        state = torch.where(failed[:, None], self.states[:, -1], state)
        action = torch.where(failed[:, None], self.actions[:, -1], action)
        reward, _ = self.g1_mdp.reward(
            state, action, self.actions[:, -1], self.rank, self.frame, ref=ref
        )
        terminated = self.g1_mdp.termination(
            state, self.rank, self.frame, hard=True, ref=ref
        )
        truncated = self.frame >= self.g1_library.length[self.rank] - 1
        if self.training:
            truncated |= self.steps >= 500
        prop = self.g1_mdp.proprio(
            state, action, self.context, self.rank, self.frame, self.training, ref=ref
        )
        failed |= ~torch.isfinite(reward) | ~torch.isfinite(prop).all(-1)
        reward = reward.masked_fill(failed, 0)
        prop = torch.where(failed[:, None], self.proprio[:, -1], prop)
        terminated |= failed
        truncated &= ~failed
        return state, action, failed, reward, prop, terminated, truncated

    def make_eval_probe(self, mbrl, run_dir):
        from imitationlab.envs.steel_metal.probe import SteelEvalProbe

        return SteelEvalProbe(self, mbrl, run_dir)

    def close(self):
        self.physics.close()
