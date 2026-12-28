"""``mbrl.overlap_env_step``: each update runs between the two halves of an env step."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import mbrl_harness as harness
from torch import Tensor

from imitationlab.algorithms.common.model_based.config import ModelBasedConfig
from imitationlab.algorithms.common.model_based.speed_options import (
    device_work_submitter,
)

FILL = harness.SMALL["min_replay_steps"]


class TwoHalfEnv(harness.FakeIsaacEnv):
    """Steps in one call or in two halves, and records which."""

    def __init__(self, num_envs: int, device: torch.device | str) -> None:
        super().__init__(num_envs, device)
        self.events: list[Any] = []
        self.in_flight: Tensor | None = None

    def step(self, action: Tensor) -> Any:
        self.events.append("step")
        return super().step(action)

    def step_async(self, action: Tensor) -> None:
        assert self.in_flight is None
        self.in_flight = action
        self.events.append("begin")

    def step_wait(self) -> Any:
        action, self.in_flight = self.in_flight, None
        assert action is not None
        self.events.append("end")
        return harness.FakeIsaacEnv.step(self, action)


def trained(steps_per_iter: float, iterations: int, log_dir: Path, **mbrl: Any):
    """An agent after ``iterations`` iterations, and its env's events: the steps,
    and each update with whether a step was in flight around it."""
    config = ModelBasedConfig(env_steps_per_iter=steps_per_iter, min_replay_steps=FILL)
    agent = harness.make_agent(
        env_cls=TwoHalfEnv,
        frames=harness.frames_for(iterations, mbrl=config),
        log_dir=log_dir,
        overlap_env_step=True,
        env_steps_per_iter=steps_per_iter,
        **mbrl,
    )
    env = agent._isaac
    methods = {"dynamics": "_fit_dynamics", "actor_critic": "_update_actor_critic"}
    for name, method in methods.items():
        update = getattr(agent, method)

        def run(metrics: dict[str, list], _name: str = name, _update: Any = update):
            env.events.append((_name, env.in_flight is not None))
            _update(metrics)

        setattr(agent, method, run)
    agent.train()
    return agent, env.events


DYN, AC = ("dynamics", True), ("actor_critic", True)


@pytest.mark.parametrize(
    ("steps_per_iter", "iteration"),
    [
        (1, ["begin", DYN, AC, "end"]),
        (2, ["begin", DYN, "end", "begin", AC, "end"]),
        (3, ["begin", "end", "begin", DYN, "end", "begin", AC, "end"]),
    ],
)
def test_the_last_steps_of_an_iteration_carry_its_updates(
    steps_per_iter: int, iteration: list[Any], tmp_path: Path
) -> None:
    agent, events = trained(steps_per_iter, 4, tmp_path)
    # The replay fill steps in one call each, and the warm-up fits the model alone.
    assert events[: FILL + 1] == ["step"] * FILL + [("dynamics", False)]
    assert events[FILL + 1 :] == iteration * 3
    steps = FILL + 3 * steps_per_iter
    assert agent.replay.steps == steps
    assert agent._frames_processed == steps * agent._num_envs
    # Every row has the outcome of its step: the fake env's reward is never zero.
    assert (agent.replay.env_reward[:steps] != 0).all()


def test_an_iteration_without_a_step_updates_as_before(tmp_path: Path) -> None:
    # Half a step per iteration: every other iteration has none.
    _agent, events = trained(0.5, 4, tmp_path)
    plain = [("dynamics", False), ("actor_critic", False)]
    beside = ["begin", DYN, AC, "end"]
    assert events[FILL + 1 :] == beside + plain + beside


def test_a_failed_update_leaves_no_step_in_flight(tmp_path: Path) -> None:
    config = ModelBasedConfig(env_steps_per_iter=2, min_replay_steps=FILL)
    agent = harness.make_agent(
        env_cls=TwoHalfEnv,
        frames=harness.frames_for(3, mbrl=config),
        log_dir=tmp_path,
        overlap_env_step=True,
        env_steps_per_iter=2,
    )

    def fail(_metrics: dict[str, list]) -> None:
        raise RuntimeError("update failed")

    agent._update_actor_critic = fail  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="update failed"):
        agent.train()
    assert agent._isaac.in_flight is None
    assert agent._isaac.events[-1] == "end"


def test_the_option_needs_a_two_half_env_and_imagined_rollouts() -> None:
    with pytest.raises(ValueError, match="step_async"):
        harness.make_agent(overlap_env_step=True)
    for source in ("actor_source", "critic_source"):
        with pytest.raises(ValueError, match="overlap_env_step"):
            harness.make_agent(
                env_cls=TwoHalfEnv, overlap_env_step=True, **{source: "real"}
            )


def test_only_mps_work_needs_submitting() -> None:
    submit = device_work_submitter("cpu")
    assert submit() is None
    if torch.backends.mps.is_available():
        x = torch.arange(6.0, device="mps")
        y = x * 2
        device_work_submitter("mps")()
        assert y.sum().item() == 30
