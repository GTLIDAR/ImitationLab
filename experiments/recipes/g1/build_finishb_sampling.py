"""Build the finishB reset distribution from the pinned reference poses alone."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from imitationlab.envs.isaaclab.tasks.locomotion.mdp.commands.finishb_sampling import (
    check_pool,
)


def contact_pool(first_poses):
    """Measure deepest initial floor and self penetrations in the vendor model."""
    import mujoco as mj
    from imitationlab.envs.isaaclab.assets.robots.unitree_joint_order import (
        UNITREE_G1_29DOF_XML_FILE as G1_VENDOR_XML,
    )
    from imitationlab.envs.isaaclab.task_model.g1_kinematics import (
        G1_ISAACLAB_JOINT_NAMES as G1_ISAACLAB_JOINTS,
    )

    spec = mj.MjSpec.from_file(str(G1_VENDOR_XML))
    floor = spec.worldbody.add_geom()
    floor.type = mj.mjtGeom.mjGEOM_PLANE
    floor.size = [10.0, 10.0, 0.1]
    floor.contype = floor.conaffinity = 1
    model = spec.compile()
    data = mj.MjData(model)
    order = [G1_ISAACLAB_JOINTS.index(model.joint(i).name) + 7 for i in range(1, 30)]
    selected = []
    for i, pose in enumerate(first_poses):
        data.qpos[:7] = pose[:7]
        data.qpos[7:] = pose[order]
        mj.mj_fwdPosition(model, data)
        for contact in data.contact:
            ground = model.geom_bodyid[contact.geom].min() == 0
            if -contact.dist > (0.05 if ground else 0.08):
                selected.append(i)
                break
    return np.asarray(selected, dtype=np.int64)


@torch.inference_mode()
def geometry(q, starts, gap, device, chunk=32768):
    """Score low, close-legged or fast-changing poses, retaining the first maximum."""
    scores = np.empty(len(q), dtype=np.float32)
    for i in range(0, len(q), chunk):
        # Two lookback frames for second differences across chunks, never clips.
        a, b = max(i - 2, 0), min(i + chunk, len(q))
        v = torch.as_tensor(q[a:b].copy(), device=device)
        dq = torch.diff(v[:, 7:], dim=0, prepend=v[:1, 7:])
        ddq = torch.diff(dq, dim=0, prepend=dq[:1])
        edges = torch.as_tensor(starts[(starts >= a) & (starts < b)] - a, device=device)
        dq[edges] = 0
        ddq[edges] = 0
        ddq[(edges + 1).clamp_max(len(v) - 1)] = 0
        height = ((0.68 - v[:, 2]) / 0.42).clamp(0, 1)
        proximity = ((0.065 - gap.leg_gap(v[:, 7:])) / 0.065).clamp(0, 1.5)
        speed = (dq.norm(dim=-1) / 0.40).clamp_max(1.5)
        accel = (ddq.norm(dim=-1) / 0.14).clamp_max(1.5)
        scores[i:b] = (height + proximity + speed + accel * 0.65)[i - a :].cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite pose scores")
    best = np.maximum.reduceat(scores, starts)
    lengths = np.diff(np.append(starts, len(q)))
    ties = np.flatnonzero(scores == np.repeat(best, lengths))
    frames = ties[np.searchsorted(ties, starts)] - starts
    weights = 0.25 + best**2
    return frames, weights / weights.mean()


def main():
    from imitationlab.envs.isaaclab.task_model.g1_leg_gap import G1LegSeparator

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.bank / "reference_arrays_manifest.json").read_text())
    info = manifest["traj_info"]
    lengths = np.subtract(info["end_index"], info["start_index"])
    starts = lengths.cumsum() - lengths
    q = np.memmap(args.bank / "qpos.memmap", np.float32, "r").reshape(-1, 36)
    if len(starts) != 129514 or lengths.sum() != len(q):
        raise ValueError("Expected the full contiguous Omni v4 bank")
    pool = contact_pool(q[starts])
    check_pool(pool)
    limits = torch.full((29,), 4.0, device="cuda")
    frames, weights = geometry(
        q, starts, G1LegSeparator(-limits, limits), limits.device
    )
    with args.out.open("xb") as stream:
        np.savez(
            stream,
            frames=frames,
            weights=weights,
            pool=pool,
            persist_id=manifest["key"]["source"]["persist_id"],
        )


if __name__ == "__main__":
    main()
