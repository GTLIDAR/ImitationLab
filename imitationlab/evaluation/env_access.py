"""The G1 env surface the evaluation tools read, and how to reach it."""

from __future__ import annotations

from typing import Any, Protocol

from torch import Tensor

#: Termination terms of ``imitation-g1-v1``, the keys of ``last_termination_terms``.
G1_TERMINATION_TERMS = ("time_out", "reference_finished", "tracking_failed")
#: The terms that count as a tracking failure.
G1_FAILURE_TERMS = ("tracking_failed",)


class G1EvalEnvProtocol(Protocol):
    """What the evaluators need from the G1 tracking env.

    Body states are ``(position, quat_wxyz, linear_velocity, angular_velocity)``
    of the link origins of ``G1_TRACKED_BODY_NAMES``, each ``(num_envs, 14, -1)``.
    Positions are relative to ``scene.env_origins``; orientations and velocities
    use world axes. ``g1_state`` and the reference library use the same frame.
    """

    num_envs: int
    device: Any
    step_dt: float
    scene: Any
    cfg: Any
    extras: dict[str, Any]
    common_step_counter: int
    episode_length_buf: Tensor
    g1_library: Any
    g1_default_q: Tensor

    def g1_cursor(self) -> tuple[Tensor, Tensor]:
        """(clip rank, local frame) of every env."""
        ...

    def g1_state(self) -> Tensor:
        """The live 71-D state."""
        ...

    def g1_body_state_w(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Live tracked bodies."""
        ...

    def g1_reference_body_state_w(
        self, rank: Tensor | None = None, frame: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Reference tracked bodies at (rank, frame), by default ``g1_cursor()``."""
        ...

    def last_termination_terms(self) -> dict[str, Tensor]:
        """Per-env bool flags of the latest step, taken before its resets.

        Keys are ``G1_TERMINATION_TERMS``. The tensors stay valid until the next
        ``step``.
        """
        ...

    def expert_trajectory_motion_names(self) -> tuple[str, ...]:
        """Clip names in rank order."""
        ...


def _is_g1_env(env: object) -> bool:
    return hasattr(env, "g1_library") and callable(getattr(env, "g1_cursor", None))


def unwrap_imitation_env(env: object) -> Any:
    """Find the bound G1 interface under Gym or TorchRL wrappers."""
    found = None
    current = env
    visited: set[int] = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        interface = getattr(current, "imitation_interface", None)
        if _is_g1_env(interface):
            return interface
        if _is_g1_env(current):
            found = current
        for name in ("base_env", "_env", "env", "unwrapped"):
            inner = getattr(current, name, None)
            if inner is not None and inner is not current:
                current = inner
                break
        else:
            break
    if found is None:
        raise TypeError(
            "Could not unwrap a G1 env: nothing under the wrappers has "
            "`g1_library` and `g1_cursor`."
        )
    return found
