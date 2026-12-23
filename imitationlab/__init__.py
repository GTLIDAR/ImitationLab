"""Imitation learning with Isaac Lab environments and TorchRL learners."""

from importlib import metadata as _metadata

from ._torch_compat import install_torch_jit_compat_hook

install_torch_jit_compat_hook()

try:
    __version__ = _metadata.version("imitationlab")
except _metadata.PackageNotFoundError:  # running from a source tree without install
    __version__ = "0.0.0+unknown"
