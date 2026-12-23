"""Bind parsed agent and environment configs before an environment is built.

Both helpers work on whatever the configs declare and import no task package,
so the training and evaluation entry points do not depend on an environment
implementation.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any


def bind_env_config(agent_cfg: Any, env_cfg: Any) -> None:
    """Let the agent config derive what it takes from the environment config.

    ``sync_input_keys`` and ``bind_env_config`` run in that order, each only if
    the agent config has it.
    """
    sync = getattr(agent_cfg, "sync_input_keys", None)
    if callable(sync):
        sync()
    bind = getattr(agent_cfg, "bind_env_config", None)
    if callable(bind):
        bind(env_cfg)


def apply_motion_data(
    env_cfg: Any,
    *,
    manifest: str | Path | None = None,
    cache_dir: str | Path | None = None,
    clips: Sequence[str] | None = None,
    takes: Sequence[str] | None = None,
    cache_refresh: bool | None = None,
    wrap_steps: bool | None = None,
) -> None:
    """Point an env config's ``data`` section at motion data.

    Only the arguments given are applied; ``None`` leaves the config's own
    choice alone.
    """
    data = getattr(env_cfg, "data", None)
    if data is None or not hasattr(data, "manifest"):
        raise TypeError(
            f"{type(env_cfg).__name__} configures no motion data: it has no `data` "
            "section with a `manifest` field."
        )
    if manifest is not None:
        data.manifest = str(manifest)
    if cache_dir is not None:
        data.cache_dir = str(cache_dir)
    if clips is not None:
        data.clips = list(clips)
    if takes is not None:
        data.takes = list(takes)
    if cache_refresh is not None:
        data.cache_refresh = bool(cache_refresh)
    if wrap_steps is not None:
        data.wrap_steps = bool(wrap_steps)
