# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Resolve task overrides for both Hydra and direct Python construction."""

from __future__ import annotations

from typing import Any


def coerce_declared_types(cfg: Any, _seen: set[int] | None = None) -> None:
    """Parse CLI values that arrived as strings into the shape their field declares.

    Isaac Lab parses ``env.foo=bar`` with :func:`ast.literal_eval` and falls
    back to the raw string when that fails, so an unquoted sequence override --
    ``env.data.clips=[walk1,walk2]``, the form every job script writes --
    arrives as the literal string ``"[walk1,walk2]"``. Iterating it then yields
    single characters and dies somewhere with no visible connection to the
    override that caused it.

    Doing this once, driven by the field annotations, is why no individual
    field has to learn to accept its own string form, and why a field added
    later is covered without anyone remembering to handle it.
    """
    seen = _seen if _seen is not None else set()
    if id(cfg) in seen or not hasattr(cfg, "__dataclass_fields__"):
        return
    seen.add(id(cfg))
    for name, spec in cfg.__dataclass_fields__.items():
        value = getattr(cfg, name, None)
        if isinstance(value, str):
            coerced = _coerce_string(value, spec.type)
            if coerced is not value:
                setattr(cfg, name, coerced)
        elif hasattr(value, "__dataclass_fields__"):
            coerce_declared_types(value, seen)


def _coerce_string(value: str, annotation: Any) -> Any:
    text = value.strip()
    parts = tuple(part.strip() for part in str(annotation).split("|"))
    is_sequence = any(
        part.startswith(("list", "tuple", "Sequence", "Iterable")) for part in parts
    )
    if is_sequence and text.startswith("[") and text.endswith("]"):
        items = [item.strip().strip("\"'") for item in text[1:-1].split(",")]
        items = [item for item in items if item]
        return tuple(items) if any(p.startswith("tuple") for p in parts) else items
    return value
