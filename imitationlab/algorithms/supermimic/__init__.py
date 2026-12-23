"""Imagined BPTT policy learning."""

from importlib import import_module

_EXPORTS = {
    "SuperMimic": ".learner",
    "MBRL": "imitationlab.algorithms.model_based",
    "ModelBasedConfig": "imitationlab.algorithms.common.model_based.config",
    "ModelBasedTrainerConfig": "imitationlab.algorithms.common.model_based.config",
    "DynamicsTask": "imitationlab.algorithms.common.model_based.task",
    "load_task": "imitationlab.algorithms.common.model_based.task",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
