"""The G1 evaluation entry point follows native Gym and TorchRL wrappers."""

from types import SimpleNamespace

import pytest

from imitationlab.evaluation.env_access import unwrap_imitation_env


def test_g1_interface_through_gym_and_torchrl():
    interface = SimpleNamespace(g1_library=object(), g1_cursor=lambda: (0, 3))
    native = SimpleNamespace(imitation_interface=interface)
    wrapped = SimpleNamespace(
        base_env=SimpleNamespace(_env=SimpleNamespace(unwrapped=native))
    )
    assert unwrap_imitation_env(wrapped) is interface
    assert unwrap_imitation_env(interface) is interface
    native.imitation_interface = SimpleNamespace()
    with pytest.raises(TypeError, match="G1"):
        unwrap_imitation_env(wrapped)
