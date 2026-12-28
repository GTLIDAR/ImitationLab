"""Small file helpers for the data tools."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import ModuleType

from imitationlab.envs.isaaclab import motion_manifest


def motion_manifest_schema() -> ModuleType:
    """Return the canonical schema without importing Isaac Lab."""
    return motion_manifest


def sanitize_motion_name(value: str | Path) -> str:
    """Map a relative clip path or name to a manifest motion name.

    Path separators, dashes, and other characters outside ``[A-Za-z0-9_]``
    become ``_``; repeated underscores collapse and edge underscores are
    stripped. An empty result becomes ``"motion"``. Existing manifests depend
    on these names, so do not change the mapping.
    """
    text = value.as_posix() if isinstance(value, Path) else str(value)
    name = re.sub(r"[^A-Za-z0-9_\-/]+", "_", text)
    name = name.replace("/", "__").replace("-", "_")
    name = re.sub(r"_+", "_", name).strip("_")
    return name or "motion"


def write_json(path: Path, payload: object) -> None:
    """Write indented JSON atomically, creating the parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(path.name + ".tmp")
    staged.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    staged.replace(path)
