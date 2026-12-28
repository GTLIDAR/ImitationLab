"""Exercise captured live reads past a full window, including partial resets."""

import pytest
import torch

pytest.importorskip("isaaclab_experimental.mdp2")
from imitationlab.envs.isaaclab.tests import test_mdp2_g1 as g1  # noqa: E402

manifest = g1.manifest
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.parametrize("mode", ["resident", "windowed", "host_mapped"]),
]


def test_g1_motion(mode, manifest):
    cfg = g1._cfg(
        manifest,
        motion_storage=mode,
        pinned_reset=True,
        pinned_ranks=[0, 2],
        reset_noise=False,
    )
    with g1._env(cfg) as env:
        env.reset()
        ref = env.reference
        bank = env.g1_library
        assert bank.host_mapped == (mode != "resident")
        assert (ref.window is not None) == (mode == "windowed")
        import warp as wp

        for _ in range(70):
            env.step(torch.zeros((4, 29), device=env.device))
            clip, frame = env.g1_cursor()
            rank = ref.table_indices(clip).long()
            rows = wp.to_torch(ref.table.start)[rank] + frame
            torch.testing.assert_close(
                wp.to_torch(ref.table.states)[rows],
                bank.ref_state(clip, frame),
                rtol=0,
                atol=0,
            )
        assert env.is_captured
        env.reset()
