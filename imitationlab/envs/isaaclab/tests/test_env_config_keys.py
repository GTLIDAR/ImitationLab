"""`train.py` refuses `env.*` overrides that name no declared key.

The guard is safe only if every real task passes it, so each registered task is
merged here as `train.py` merges it, with its presets resolved. A key the
guard does not know would refuse working campaigns, so the options are listed.
"""

from __future__ import annotations

import os
import subprocess
import sys

import gymnasium as gym
import pytest

import imitationlab.envs.isaaclab.tasks  # noqa: F401  (registers the gym tasks & compat shim)
from isaaclab_tasks.utils import resolve_task_config
from imitationlab.paths import REPO_ROOT
from imitationlab.runners.provenance.config_keys import unknown_config_keys

TASK_IDS = sorted(
    spec_id
    for spec_id in gym.registry
    if str((gym.spec(spec_id).kwargs or {}).get("env_cfg_entry_point", "")).startswith(
        "imitationlab.envs.isaaclab"
    )
)

TASK = "imitation-g1-v1"
TASK_OPTIONS = {
    "state_only_observations": "true",
    "self_collision_enabled": "false",
    "reset_fail_share": "0.3",
    "reset_soft_mode": "uniform",
    "reward_kernel_scale": "0.7",
    "reward_heading_velocity": "true",
    "persist_reset_stats": "true",
}
# Expert-window options, with a value a run used.
EXPERT_WINDOW_KEYS = {
    "expert_macro_frame_stride": "5",
    "expert_macro_anchor_mode": "robot_heading",
    "expert_macro_rollout_anchor_mode": "previous_expert_heading",
    "expert_macro_anchor_walk_std": "0.002",
    "expert_macro_anchor_walk_max": "0.1",
    "expert_macro_anchor_jitter": "0.005",
    "expert_macro_anchor_jump_prob": "0.05",
    "expert_macro_anchor_jump": "0.03",
    "achieved_ring_capacity": "101",
}


def _unknown(task_id: str, *overrides: str) -> list[str]:
    env_cfg, _ = resolve_task_config(task_id, None, overrides=list(overrides))
    return unknown_config_keys(env_cfg, prefix="env")


def test_the_scan_found_the_task() -> None:
    assert TASK_IDS == [TASK]


@pytest.mark.parametrize(
    "physics", [(), ("physics=newton_mjwarp",)], ids=["default", "newton"]
)
@pytest.mark.parametrize("task_id", TASK_IDS)
def test_every_registered_task_passes_the_guard(task_id: str, physics: tuple) -> None:
    """Before and after `resolve`, which `train.py` calls later, on both backends."""
    env_cfg, _ = resolve_task_config(task_id, None, overrides=list(physics))
    assert unknown_config_keys(env_cfg, prefix="env") == []
    resolve = getattr(env_cfg, "resolve", None)
    if callable(resolve):
        resolve()
        assert unknown_config_keys(env_cfg, prefix="env") == []


@pytest.mark.parametrize("name", TASK_OPTIONS)
def test_a_mistyped_option_is_reported(name: str) -> None:
    typo = name[:-1]
    assert _unknown(TASK, f"env.{typo}={TASK_OPTIONS[name]}") == [f"env.{typo}"]


@pytest.mark.parametrize("name", TASK_OPTIONS)
def test_the_options_pass(name: str) -> None:
    assert _unknown(TASK, f"env.{name}={TASK_OPTIONS[name]}") == []


def test_the_prefetch_setting_has_one_name() -> None:
    """A top-level key would be overwritten or ignored; the setting lives in `data`."""
    assert _unknown(TASK, "env.reference_prefetch_mode=off") == [
        "env.reference_prefetch_mode"
    ]
    assert _unknown(TASK, "env.data.reference_prefetch_mode=off") == []


@pytest.mark.parametrize("name", EXPERT_WINDOW_KEYS)
def test_the_expert_window_keys_stay_accepted(name: str) -> None:
    env_cfg, _ = resolve_task_config(
        TASK, None, overrides=[f"env.{name}={EXPERT_WINDOW_KEYS[name]}"]
    )
    assert unknown_config_keys(env_cfg, prefix="env") == []
    assert str(getattr(env_cfg, name)) == EXPERT_WINDOW_KEYS[name]


def test_train_py_refuses_a_mistyped_env_override_before_the_simulator() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "imitationlab.runners.train",
            "--task",
            TASK,
            "--algo",
            "MBRL",
            "--headless",
            "--assert-kitless",
            "physics=newton_mjwarp",
            "env.reset_fail_shar=0.3",
        ],
        cwd=REPO_ROOT,
        env=dict(os.environ, WANDB_MODE="disabled", OMNI_KIT_ACCEPT_EULA="YES"),
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode != 0
    assert "env.reset_fail_shar" in result.stderr + result.stdout
    assert "fields that do not exist" in result.stderr + result.stdout
