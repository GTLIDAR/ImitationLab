"""50 Hz G1 pose rows for the Metal backend, in checkpoint joint order."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

from imitationlab.data_tools.reference_arrays.build import validation_errors
from imitationlab.data_tools.reference_arrays.schema import SIDECAR_NAME
from imitationlab.envs.isaaclab.envs.reference_arrays import ReferenceArrayStore
from imitationlab.envs.isaaclab.task_model.g1_kinematics import (
    G1_ISAACLAB_JOINT_NAMES,
    G1_TRACKED_BODY_NAMES,
    G1_URDF_PATH,
)
from imitationlab.envs.isaaclab.task_model.g1_math import CONTROL_DT, G1ReferenceLibrary


def _lafan_qpos(path: Path, columns: list[int]) -> np.ndarray:
    rows = np.loadtxt(path, delimiter=",", dtype=np.float32, ndmin=2)
    if rows.shape[1] != 36 or len(rows) < 2 or not np.isfinite(rows).all():
        raise ValueError(f"{path}: expected at least two finite xyz/xyzw/29-joint rows")
    # The Isaac converter uses arange(0, duration, 1/50) and excludes the end.
    duration = (len(rows) - 1) / 30
    times = torch.arange(0, duration, CONTROL_DT, dtype=torch.float32).numpy()
    indices = np.minimum(times / duration * (len(rows) - 1), len(rows) - 1)
    lo = indices.astype(int)
    hi = np.minimum(lo + 1, len(rows) - 1)
    blend = (indices - lo)[:, None]
    qpos = rows[lo] * (1 - blend) + rows[hi] * blend
    rotations = Slerp(np.arange(len(rows)), Rotation.from_quat(rows[:, 3:7]))
    qpos[:, 3:7] = rotations(indices).as_quat(scalar_first=True)
    return qpos[:-1, [*range(7), *columns]].astype(np.float32)


def open_reference(directory: Path):
    """Read a packed reference bank or the Unitree LAFAN1 G1 CSV directory."""
    if (directory / SIDECAR_NAME).is_file():
        if errors := validation_errors(directory):
            raise ValueError(f"{directory}: {'; '.join(errors)}")
        store = ReferenceArrayStore.open(
            directory, body_names=list(G1_TRACKED_BODY_NAMES), anchor_body="pelvis"
        )
        if tuple(store.joint_names) != G1_ISAACLAB_JOINT_NAMES:
            raise ValueError("Packed bank joint names must match the G1 policy order")
        traj = store.traj_info()
        lengths = np.subtract(traj["end_index"], traj["start_index"]).tolist()
        names = [entry[1] for entry in traj["ordered_traj_list"]]
        qpos = store.array("qpos").float()
        manifest = (directory / SIDECAR_NAME).read_bytes()
        source = {
            "persist_id": json.loads(manifest)["key"]["source"]["persist_id"],
            "bank_sha256": hashlib.sha256(manifest).hexdigest(),
        }
        recorded_positions = store.array("body_pos_w")
    else:
        source = {"format": "lafan1_g1_csv_30hz"}
        recorded_positions = None
        files = sorted(directory.glob("*.csv"))
        if not files:
            raise ValueError(
                f"{directory}: expected a packed bank or G1 LAFAN1 CSV files"
            )
        sdk = [
            motor.attrib["joint"]
            for motor in ElementTree.parse(G1_URDF_PATH.with_suffix(".xml")).findall(
                "actuator/motor"
            )
        ]
        columns = [7 + sdk.index(name) for name in G1_ISAACLAB_JOINT_NAMES]
        lengths = []
        names = [p.stem for p in files]
        with tempfile.TemporaryFile() as poses:
            for path in files:
                clip = _lafan_qpos(path, columns)
                clip.tofile(poses)
                lengths.append(len(clip))
            qpos = torch.from_numpy(
                np.memmap(poses, mode="c", dtype=np.float32, shape=(sum(lengths), 36))
            )
    if (
        not lengths
        or min(lengths) < 2
        or sum(lengths) != len(qpos)
        or qpos.shape[1] != 36
    ):
        raise ValueError("Invalid G1 reference spans or pose width")
    identity = {
        **source,
        "clips": names,
        "lengths": lengths,
        "qpos_sha256": hashlib.sha256(qpos.contiguous().numpy()).hexdigest(),
    }
    return qpos, identity, recorded_positions


def resident_library(qpos, lengths, device):
    library = G1ReferenceLibrary.from_qpos(qpos, lengths, device=device)
    if library.device.type == "mps":
        from imitationlab.envs.steel_metal.kinematics import MetalG1Kinematics

        library.kin = MetalG1Kinematics(library.device)
    return library


def load_reference(directory: Path, device: str):
    qpos, identity, recorded_positions = open_reference(directory)
    return (
        resident_library(qpos, identity["lengths"], device),
        identity,
        recorded_positions,
    )
