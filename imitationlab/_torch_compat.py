"""Lazy compatibility shims for PyTorch 2.16+ TorchScript APIs.

PyTorch 2.16 removed the top-level ``torch.jit.{script,trace,load,save,freeze}``
exports while keeping the underlying implementations in private submodules.
Isaac Lab 3.1 still decorates math helpers with ``@torch.jit.script``.
Installing a lazy ``sys.meta_path`` hook restores those attributes only when
``torch`` is actually imported, keeping CLI dispatchers torch-free at startup.

For plain Python functions decorated with ``@torch.jit.script``, the shim acts
as an identity passthrough instead of invoking ``torch.jit._script.script``.
This removes the legacy ``ScriptFunction`` boundary so ``torch.compile``
(Dynamo/Inductor) can inline and fuse upstream math helpers, and avoids the
34 startup ``FutureWarning`` emissions from ``isaaclab.utils.math``.
Non-function objects (such as ``torch.nn.Module`` instances used by upstream
actuator tests) still delegate lazily to ``torch.jit._script.script``.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
import types
from types import ModuleType

_JIT_COMPAT_EXPORTS: tuple[tuple[str, str, str], ...] = (
    ("trace", "torch.jit._trace", "trace"),
    ("load", "torch.jit._serialization", "load"),
    ("save", "torch.jit._serialization", "save"),
    ("freeze", "torch.jit._freeze", "freeze"),
)


def _script_compat(obj=None, *args, **kwargs):
    """Return plain Python functions unchanged; lazily script everything else."""
    if obj is None:

        def _decorator(target):
            return _script_compat(target, *args, **kwargs)

        return _decorator
    if isinstance(obj, types.FunctionType):
        return obj
    script_impl = importlib.import_module("torch.jit._script").script
    return script_impl(obj, *args, **kwargs)


_script_compat._imitationlab_passthrough = True  # type: ignore[attr-defined]


def _reload_scripted_math_if_needed() -> None:
    """Reload ``isaaclab.utils.math`` if it was imported before our shim."""
    math_mod = sys.modules.get("isaaclab.utils.math")
    if math_mod is None:
        return
    quat_apply = getattr(math_mod, "quat_apply", None)
    if quat_apply is not None and not isinstance(quat_apply, types.FunctionType):
        importlib.reload(math_mod)


def patch_torch_jit(torch_mod: ModuleType | None = None) -> None:
    """Install ``torch.jit`` shims and replace ``torch.jit.script`` with passthrough."""
    mod = sys.modules.get("torch") if torch_mod is None else torch_mod
    if mod is None:
        return
    jit = getattr(mod, "jit", None)
    if jit is None:
        return
    current_script = getattr(jit, "script", None)
    if not getattr(current_script, "_imitationlab_passthrough", False):
        # Unconditionally override even if a container .pth hook pre-populated
        # torch.jit.script = torch.jit._script.script before imitationlab imported.
        jit.script = _script_compat
        _reload_scripted_math_if_needed()
    for attr_name, submodule_name, source_name in _JIT_COMPAT_EXPORTS:
        if hasattr(jit, attr_name):
            continue
        try:
            submodule = importlib.import_module(submodule_name)
        except ImportError:
            continue
        candidate = getattr(submodule, source_name, None)
        if candidate is not None:
            setattr(jit, attr_name, candidate)


class _TorchJitCompatLoader(importlib.abc.Loader):
    """Wrap the real ``torch`` loader to patch ``torch.jit`` after exec."""

    def __init__(self, wrapped: importlib.abc.Loader, finder: _TorchJitCompatFinder):
        self._wrapped = wrapped
        self._finder = finder

    def create_module(self, spec):
        create = getattr(self._wrapped, "create_module", None)
        return None if create is None else create(spec)

    def exec_module(self, module: ModuleType) -> None:
        try:
            self._wrapped.exec_module(module)
            patch_torch_jit(module)
        finally:
            if self._finder in sys.meta_path:
                sys.meta_path.remove(self._finder)

    def __getattr__(self, name: str):
        return getattr(self._wrapped, name)


class _TorchJitCompatFinder(importlib.abc.MetaPathFinder):
    """Intercept the first ``import torch`` and install ``torch.jit`` shims."""

    def __init__(self) -> None:
        self._active = False

    def find_spec(self, fullname: str, path, target=None):
        if fullname != "torch" or self._active:
            return None
        self._active = True
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            self._active = False
        if spec is None or spec.loader is None:
            return spec
        if not isinstance(spec.loader, _TorchJitCompatLoader):
            spec.loader = _TorchJitCompatLoader(spec.loader, self)
        return spec


_FINDER = _TorchJitCompatFinder()


def install_torch_jit_compat_hook() -> None:
    """Ensure ``torch.jit`` shims are applied now or when ``torch`` imports."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        patch_torch_jit(torch_mod)
        return
    if _FINDER not in sys.meta_path:
        sys.meta_path.insert(0, _FINDER)
