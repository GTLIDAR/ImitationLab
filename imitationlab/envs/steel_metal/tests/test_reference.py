"""CSV poses, packed-row endpoints and differences in checkpoint joint order."""

import numpy as np
import torch

from imitationlab.envs.isaaclab.task_model.g1_kinematics import G1_ISAACLAB_JOINT_NAMES
from imitationlab.envs.steel_metal.reference import load_reference


def test_csv_clips_keep_their_own_endpoints_and_sdk_joint_order(tmp_path):
    for clip, height in (("b", 3), ("a", 1)):
        rows = np.zeros((4, 36), dtype=np.float32)
        rows[:, 2] = height
        rows[:, 6] = 1  # XYZW in the retargeting, WXYZ in the policy.
        rows[:, 7] = np.arange(4)  # SDK left hip pitch
        rows[:, 13] = -np.arange(4)  # SDK right hip pitch
        np.savetxt(tmp_path / f"{clip}.csv", rows, delimiter=",")
    library, bank, recorded = load_reference(tmp_path, "cpu")
    assert recorded is None
    assert bank["clips"] == ["a", "b"] and bank["lengths"] == [4, 4]
    ranks, frames = torch.tensor([0, 1]), torch.tensor([3, 0])
    states = library.ref_state(ranks, frames)
    torch.testing.assert_close(states[:, 2], torch.tensor([1.0, 3.0]))
    torch.testing.assert_close(states[:, 3], torch.ones(2))
    torch.testing.assert_close(states[:, 7:13], torch.zeros(2, 6))
    for joint, sign in (("left_hip_pitch_joint", 1), ("right_hip_pitch_joint", -1)):
        index = G1_ISAACLAB_JOINT_NAMES.index(joint)
        torch.testing.assert_close(
            states[:, 13 + index], sign * torch.tensor([1.8, 0.0])
        )
        torch.testing.assert_close(states[:, 42 + index], torch.full((2,), sign * 30.0))
