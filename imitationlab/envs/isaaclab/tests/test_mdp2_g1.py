"""Exercise the nominal MDP2 path against G1's geometry and observation contract."""

import os
from pathlib import Path

import pytest
import torch

mdp2 = pytest.importorskip("isaaclab_experimental.mdp2")


def test_g1_named_qpos(tmp_path):
    """Preserve the root pose and order named columns before applying the frame window."""
    import json

    import numpy as np

    from imitationlab.envs.isaaclab.task_model.g1_kinematics import (
        G1_ISAACLAB_JOINT_NAMES,
    )
    from imitationlab.envs.isaaclab.tasks.mdp2.g1 import _load_clip

    path = tmp_path / "motion.npz"
    clip = {"path": path.name, "frame_range": [2, 3]}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"dataset": {"trajectories": {"lafan1_csv": [clip]}}})
    )
    expected = np.arange(4 * 36, dtype=np.float32).reshape(4, 36)
    expected[:, 3:7] = [0.5, -0.5, 0.5, 0.5]
    qpos = np.concatenate((expected[:, :7], expected[:, 7:][:, ::-1]), axis=1)
    names = G1_ISAACLAB_JOINT_NAMES[::-1]
    np.savez(path, qpos=qpos, joint_names=names, fps=50)
    torch.testing.assert_close(_load_clip(manifest), torch.from_numpy(expected[1:3]))
    for invalid in (names[:-1], [*names[:-1], names[0]], [*names[:-1], "unknown"]):
        np.savez(path, qpos=qpos, joint_names=invalid, fps=50)
        with pytest.raises(ValueError, match="joint_names"):
            _load_clip(manifest)


def _first_world(length):
    return (length == 3) & (torch.arange(len(length), device=length.device) == 0)


@pytest.mark.gpu
def test_explicit_g1_tracking():
    """A forced partial timeout must expose both the old end and the new start."""
    manifest = os.environ.get("IMITATIONLAB_G1_MANIFEST")
    if not manifest or not Path(manifest).is_file():
        pytest.skip(
            "Set IMITATIONLAB_G1_MANIFEST to a single-clip 50 Hz LAFAN1 manifest"
        )
    from imitationlab.envs.isaaclab.envs.mdp2 import TrackingEnv
    from imitationlab.envs.isaaclab.task_model.g1_kinematics import (
        G1_ISAACLAB_JOINT_NAMES,
    )
    from imitationlab.envs.isaaclab.task_model.g1_math import G1ReferenceLibrary
    from imitationlab.envs.isaaclab.tasks.mdp2.g1 import _load_clip, build_cfg

    bank = Path(manifest)
    cfg = build_cfg(str(bank), 2, capture=True)
    cfg.task.terminations["partial"] = mdp2.Termination(
        mdp2.Term(torch=_first_world),
        inputs={"length": mdp2.episode_length},
        time_out=True,
    )
    env = TrackingEnv(cfg)
    try:
        obs, _ = env.reset()
        qpos = _load_clip(bank)
        lib = G1ReferenceLibrary.from_qpos(qpos, [len(qpos)], device=env.device)
        rank = torch.zeros(2, device=env.device, dtype=torch.long)
        first = obs["policy"]["features"].clone()
        assert first.shape == (2, 1720)
        assert obs["critic"]["features"].shape == (2, 914)
        robot = env.scene["robot"]
        joints, _ = robot.find_joints(
            list(G1_ISAACLAB_JOINT_NAMES), preserve_order=True
        )
        torch.testing.assert_close(
            robot.data.joint_pos.torch[:, joints],
            qpos[0, 7:]
            .to(env.device)
            .clamp(*robot.data.joint_pos_limits.torch[0, joints].unbind(-1))
            .expand(2, -1),
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(
            robot.data.root_link_lin_vel_w.torch,
            lib.states[:1, 7:10].expand(2, -1),
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(
            first[:, :990].reshape(2, 10, 99),
            first[:, :99].unsqueeze(1).expand(-1, 10, -1),
        )
        for step in range(1, 5):
            action = torch.full((2, 29), 0.01 * step, device=env.device)
            obs, reward, term, trunc, extras = env.step(action)
            assert torch.isfinite(reward).all()
            assert not term.any()
            assert trunc.tolist() == [step == 3, False]
            frames = rank.new_tensor([step % 3, step])
            goal = lib.goal(rank, frames, 10)
            policy = obs["policy"]["features"]
            torch.testing.assert_close(policy[:, 990:], goal)
            torch.testing.assert_close(obs["critic"]["features"][:, 184:], goal)
            torch.testing.assert_close(
                policy[1, :990].view(10, 99)[-1, 64:93], action[1]
            )
            if step == 3:
                final = extras["final_obs"]["policy"]["features"]
                torch.testing.assert_close(final[0, 990:], goal[1])
                torch.testing.assert_close(
                    final[0, :990].view(10, 99)[-1, 64:93], action[0]
                )
                torch.testing.assert_close(policy[0], first[0], atol=1e-5, rtol=1e-5)
        assert env.num_graphs > 0
    finally:
        env.close()
