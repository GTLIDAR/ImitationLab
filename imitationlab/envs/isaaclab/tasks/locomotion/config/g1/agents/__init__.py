"""Agent configurations for G1 tracking tasks."""

from importlib import import_module

# Lazy: the config modules import Isaac Lab, which gym registration must not load.
_EXPORTS = {"G1MBRLConfig": ".mbrl_cfg", "G1PPOConfig": ".ppo_cfg"}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
