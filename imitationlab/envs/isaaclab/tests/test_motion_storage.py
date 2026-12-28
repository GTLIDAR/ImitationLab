"""World-local reference windows follow the episode clock."""

import torch

from imitationlab.envs.isaaclab.motion import MotionWindow, episode_frame


def test_partial_reset_backward_cursor_and_clip_tail():
    start, length = torch.tensor([0, 12]), torch.tensor([12, 3])
    data = torch.arange(45).view(15, 3)
    win = MotionWindow(
        start, length, {"q": data, "phase": data[:, 0].contiguous()}, 3, 5, 2
    )
    for ranks, frames, reset in (
        ([0, 0, 0], [1, 3, 8], None),
        ([0, 1, 0], [1, 0, 8], [False, True, False]),
        ([0, 1, 0], [4, 2, 11], None),
        ([0, 0, 0], [0, 2, 7], None),
    ):
        rank, frame = torch.tensor(ranks), torch.tensor(frames)
        win.advance(rank, frame, None if reset is None else torch.tensor(reset))
        for step in range(3):
            local = episode_frame(frame, torch.full_like(frame, step), length[rank] - 1)
            idx = win.offset + local
            expected = data[start[rank] + local]
            assert torch.equal(win.fields["q"][idx], expected)
            assert torch.equal(win.fields["phase"][idx], expected[:, 0])


def test_g1_warp_goal_after_refill():
    import pytest

    wp = pytest.importorskip("warp")
    from imitationlab.envs.isaaclab.task_model.g1_math import G1ReferenceLibrary
    from imitationlab.envs.isaaclab.tests.warp_probes import (
        g1_goal_kernel,
    )
    from imitationlab.envs.isaaclab.tasks.locomotion.mdp.kinematics import (
        make_reference,
    )

    qpos = torch.zeros(52, 36)
    qpos[:, 3] = 1
    qpos[:, 7] = torch.arange(52) / 52
    bank = G1ReferenceLibrary.from_qpos(qpos, [30, 22], device="cpu")
    bank.env_window_open(3, 14)
    win = bank.env_window
    ref = make_reference(bank, body_table=False, window=win)
    out = torch.empty(3, 730)
    for rank, frame in (([1, 0, 1], [0, 2, 19]), ([1, 1, 0], [5, 21, 12])):
        rank, frame = torch.tensor(rank), torch.tensor(frame)
        win.advance(rank, frame)
        wp.launch(
            g1_goal_kernel,
            dim=(3, 10),
            device="cpu",
            inputs=[
                wp.from_torch(win.slots.float()),
                wp.from_torch(frame.float()),
                ref,
                wp.from_torch(out),
            ],
        )
        torch.testing.assert_close(out, bank.goal(rank, frame).reshape_as(out))


def test_manifest_source_frame_rate(tmp_path):
    import numpy as np
    from imitationlab.envs.isaaclab.tests.test_mdp2_g1_bank_and_pretrain import (
        _qpos,
        _write_manifest,
    )
    from imitationlab.envs.isaaclab.tasks.locomotion.mdp.commands.bank import (
        load_g1_bank_data,
    )

    np.savez(tmp_path / "clip.npz", qpos=_qpos(10, 0), fps=25)
    manifest = _write_manifest(
        tmp_path, [dict(name="clip", path="clip.npz", input_fps=25)]
    )
    bank = load_g1_bank_data(manifest=manifest)
    assert bank.qpos.shape[0] > 10
    torch.testing.assert_close(bank.qpos[1, 7], torch.tensor(0.0005))


def test_explicit_placement_overrides_packed_recipe_defaults():
    import pytest

    pytest.importorskip("isaaclab_experimental.mdp2")
    from imitationlab.envs.isaaclab.tasks.locomotion.config.g1.g1_env_cfg import (
        ImitationG1EnvCfg,
    )

    for mode, mapped, size in (
        (None, True, 64),
        ("resident", False, 0),
        ("windowed", True, 64),
        ("host_mapped", True, 0),
    ):
        cfg = ImitationG1EnvCfg(
            library_host_mapped=True, library_env_window=64, motion_storage=mode
        )
        cfg.resolve()
        assert (cfg.library_host_mapped, cfg.library_env_window) == (mapped, size)
