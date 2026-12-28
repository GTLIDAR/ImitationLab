"""Contracts for the PyTorch 2.16+ TorchScript passthrough shim."""

from __future__ import annotations

import types
import warnings

import torch
import torch.nn as nn

from imitationlab._torch_compat import patch_torch_jit


def test_script_decorator_is_passthrough_for_functions() -> None:
    patch_torch_jit(torch)
    assert getattr(torch.jit.script, "_imitationlab_passthrough", False) is True

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        @torch.jit.script
        def add_scaled(x: torch.Tensor, y: torch.Tensor, alpha: float) -> torch.Tensor:
            return x + alpha * y

    assert isinstance(add_scaled, types.FunctionType)
    assert not any(issubclass(w.category, FutureWarning) for w in caught)

    compiled = torch.compile(add_scaled, fullgraph=True)
    x = torch.randn(4, 3)
    y = torch.randn(4, 3)
    torch.testing.assert_close(compiled(x, y, 2.5), x + 2.5 * y)


def test_script_parameterized_decorator_is_passthrough_for_functions() -> None:
    patch_torch_jit(torch)

    @torch.jit.script(optimize=True)
    def double(x: torch.Tensor) -> torch.Tensor:
        return x * 2.0

    assert isinstance(double, types.FunctionType)
    x = torch.arange(4, dtype=torch.float32)
    torch.testing.assert_close(double(x), x * 2.0)


def test_patch_overrides_prepopulated_private_script_hook() -> None:
    from torch.jit import _script

    torch.jit.script = _script.script
    patch_torch_jit(torch)
    assert getattr(torch.jit.script, "_imitationlab_passthrough", False) is True

    @torch.jit.script
    def identity(x: torch.Tensor) -> torch.Tensor:
        return x

    assert isinstance(identity, types.FunctionType)


def test_script_delegates_modules_to_torchscript() -> None:
    patch_torch_jit(torch)
    module = nn.Linear(2, 2)
    scripted = torch.jit.script(module)
    assert isinstance(scripted, torch.jit.ScriptModule)
    x = torch.randn(3, 2)
    torch.testing.assert_close(scripted(x), module(x))
