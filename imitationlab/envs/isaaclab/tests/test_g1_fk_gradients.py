"""CPU parity for the G1 pose and twist gradients used by imagined rewards."""

import torch

from imitationlab.envs.isaaclab.task_model.g1_kinematics import (
    G1_TRACKED_BODY_NAMES,
    G1Kinematics,
    axis_angle_matrix,
    quat_wxyz_to_matrix,
)


def _dense_fk(fk, p, rotation, q, v, omega, qd):
    """Compose full Rodrigues matrices and look up each joint by name."""
    bodies = {fk.root_link: (p, rotation, v, omega)}
    for k, joint in enumerate(fk._joints):
        pos, rot, lin, ang = bodies[joint.parent]
        offset = rot @ fk.origin_pos[k]
        lin = lin + torch.linalg.cross(ang, offset)
        rot = rot @ fk.origin_rot[k]
        if joint.kind != "fixed":
            j = fk.joint_names.index(joint.name)
            ang = ang + (rot @ fk.axes[k]) * qd[..., j, None]
            rot = rot @ axis_angle_matrix(fk.axes[k], q[..., j])
        bodies[joint.child] = pos + offset, rot, lin, ang
    tracked = [bodies[name] for name in G1_TRACKED_BODY_NAMES]
    return tuple(torch.stack(field, dim=2) for field in zip(*tracked))


def test_g1_tracked_pose_twist_and_input_gradients() -> None:
    fk = G1Kinematics().double()
    generator = torch.Generator().manual_seed(17)

    def sample(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.float64)

    # Two leading dimensions and strided joint slices like a rollout state.
    p, quat, q, v, omega, qd = sample(2, 3, 71).split((3, 4, 29, 3, 3, 29), -1)
    rotation = quat_wxyz_to_matrix(torch.nn.functional.normalize(quat, dim=-1))
    inputs = tuple(x.requires_grad_() for x in (p, rotation, q, v, omega, qd))
    expected = _dense_fk(fk, *inputs)
    actual = fk.forward_with_velocity(*inputs, G1_TRACKED_BODY_NAMES)
    torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-11)

    weights = tuple(sample(*x.shape) for x in expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, weights),
        torch.autograd.grad(expected, inputs, weights),
        atol=1e-11,
        rtol=1e-11,
    )
