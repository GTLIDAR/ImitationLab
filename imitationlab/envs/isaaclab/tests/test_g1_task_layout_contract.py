"""Default observation-layout contract of ``imitation-g1-v1``.

The ordered terms and widths of each observation group ARE the checkpoint input
contract: reordering, adding, or removing a term silently changes the actor's
input layout and invalidates every checkpoint trained against it. Both command
interfaces are recorded: the explicit reference, and a frozen command encoder
(``env.skill_encoder_path``), which switches the policy and critic features.

Regenerate the recorded default layout only when a layout change is
intentional:

    REGENERATE_G1_TASK_LAYOUT_DEFAULT=1 pixi run -e isaaclab pytest -q \
        imitationlab/envs/isaaclab/tests/test_g1_task_layout_contract.py

and say so in the commit message.
"""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("isaaclab_experimental.mdp2")

import gymnasium as gym  # noqa: E402

import imitationlab.envs.isaaclab.tasks  # noqa: E402,F401  (registers the gym tasks)
from imitationlab.envs.isaaclab.tasks.mdp2.g1 import G1TrackingEnv  # noqa: E402

DEFAULT_LAYOUT_PATH = Path(__file__).with_name("g1_task_layout_default.json")

TASK = "imitation-g1-v1"
#: Recorded layouts: the task as registered, and with a frozen command encoder.
VARIANTS = {TASK: {}, f"{TASK} (encoder)": {"skill_encoder_path": "encoder.pt"}}


def _load_env_cfg(fields: dict, monkeypatch: pytest.MonkeyPatch):
    """The task's config as the environment sees it: constructed, then resolved.

    The encoder file is read only to pin its weights hash, so that step is
    skipped; the interface switch follows the path alone.
    """
    entry = gym.spec(TASK).kwargs["env_cfg_entry_point"]
    module_name, class_name = entry.split(":")
    cls = getattr(importlib.import_module(module_name), class_name)
    monkeypatch.setattr(cls, "_bind_skill_encoder", lambda self: None)
    cfg = cls(**fields)
    cfg.resolve()
    return cfg


def _task(cfg):
    """The MDP2 task of a resolved config. Building it needs no simulator."""
    env = G1TrackingEnv.__new__(G1TrackingEnv)
    env.cfg = cfg
    # Only the command width depends on the encoder; 256 stands for any latent.
    encoder = SimpleNamespace(command_dim=256)
    env.g1_skill = encoder if cfg.skill_encoder_path else None
    return env._g1_make_task()


def _layout(cfg) -> dict:
    task = _task(cfg)
    return {
        "env_cfg_class": type(cfg).__name__,
        "actions": {
            name: list(action.term.shape)[1:] for name, action in task.actions.items()
        },
        "rewards": sorted(task.rewards),
        "terminations": {
            name: {"time_out": bool(term.time_out)}
            for name, term in task.terminations.items()
        },
        "events": sorted(task.events),
        "anchor_body": _anchor_body(cfg),
        "selection": _selection_surface(cfg),
        "groups": {
            name: [
                [term_name, list(observation.term.shape)[1]]
                for term_name, observation in group.terms.items()
            ]
            for name, group in task.observations.items()
        },
    }


def _anchor_body(cfg) -> str:
    """The body anchor-relative terms are expressed in (the reference channel's)."""
    return cfg.command_interface.reference.anchor_body_name


def _selection_surface(cfg) -> dict:
    """The declared reference-selection settings."""
    selection = cfg.command_interface.reference.selection
    return {
        "schedule": selection.schedule,
        "start_mode": selection.start_mode,
        "start_frame": int(selection.start_frame),
        "random_step_min": int(selection.random_step_min),
        "random_step_max": int(selection.random_step_max),
        "full_trajectory": bool(selection.full_trajectory),
    }


def test_registered_task_layouts_match_default(monkeypatch) -> None:
    assert [spec for spec in gym.registry if spec.startswith("imitation-")] == [TASK]
    current = {
        name: _layout(_load_env_cfg(fields, monkeypatch))
        for name, fields in VARIANTS.items()
    }
    if os.environ.get("REGENERATE_G1_TASK_LAYOUT_DEFAULT") == "1":
        DEFAULT_LAYOUT_PATH.write_text(
            json.dumps(current, indent=2, sort_keys=True) + "\n"
        )
        pytest.skip(f"regenerated {DEFAULT_LAYOUT_PATH.name}")
    assert DEFAULT_LAYOUT_PATH.is_file(), (
        f"{DEFAULT_LAYOUT_PATH} missing; regenerate with "
        "REGENERATE_G1_TASK_LAYOUT_DEFAULT=1"
    )
    recorded = json.loads(DEFAULT_LAYOUT_PATH.read_text())
    assert sorted(current) == sorted(recorded), (
        "Variant set changed. If intentional, regenerate the recorded default "
        "layout and record the reason in the commit message."
    )
    for name in VARIANTS:
        assert current[name] == recorded[name], (
            f"{name}: layout or protocol drift vs the recorded default. If "
            "intentional (checkpoint-breaking!), regenerate it."
        )


def test_reset_start_mode_config_surface(monkeypatch) -> None:
    """The reference selection validates and normalizes its start-frame policy."""
    cfg = _load_env_cfg({}, monkeypatch)
    selection = cfg.command_interface.reference.selection
    assert selection.start_mode in ("auto", "fixed", "random", "adaptive")
    selection.start_mode = " Adaptive "
    selection.resolve()
    assert selection.start_mode == "adaptive"
    selection.start_mode = "bogus"
    with pytest.raises(ValueError, match="start_mode"):
        selection.resolve()
