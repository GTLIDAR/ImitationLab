"""Config binding shared by the training and evaluation entry points."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import pytest

from imitationlab.runners.env_binding import apply_motion_data, bind_env_config


class _Agent:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def sync_input_keys(self) -> None:
        self.calls.append("sync")

    def bind_env_config(self, env_cfg) -> None:
        self.calls.append("bind")


def test_syncs_input_keys_before_binding_the_env_config() -> None:
    agent = _Agent()
    bind_env_config(agent, SimpleNamespace())
    assert agent.calls == ["sync", "bind"]


def test_leaves_an_agent_without_hooks_alone() -> None:
    bind_env_config(object(), SimpleNamespace())


def test_apply_motion_data_sets_only_the_given_fields() -> None:
    data = SimpleNamespace(manifest="old", cache_dir="kept", wrap_steps=True)
    apply_motion_data(SimpleNamespace(data=data), manifest="new.json", wrap_steps=False)
    assert (data.manifest, data.cache_dir, data.wrap_steps) == (
        "new.json",
        "kept",
        False,
    )


def test_apply_motion_data_refuses_a_config_without_a_data_section() -> None:
    with pytest.raises(TypeError, match="configures no motion data"):
        apply_motion_data(SimpleNamespace(), manifest="new.json")


def test_shared_modules_load_no_task_package() -> None:
    """Anything under ``tasks`` imports every task, legacy ones included."""
    code = (
        "import sys\n"
        "import imitationlab.runners.env_binding\n"
        "import imitationlab.evaluation.closed_loop_metrics\n"
        "import imitationlab.evaluation.root_tracking_trace\n"
        "import imitationlab.envs.isaaclab.task_model.g1_kinematics\n"
        "bad = [m for m in sys.modules if m.startswith((\n"
        "    'imitationlab.envs.isaaclab.tasks',\n"
        "    'imitationlab.envs.isaaclab.envs.imitation_rl_env'))]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
