"""Batched Steel simulation in G1 policy coordinates."""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import torch

from imitationlab.envs.isaaclab.task_model.g1_drives import (
    DEFAULT_POSITIONS,
    MIMIC_ACTUATORS,
)
from imitationlab.envs.isaaclab.task_model.g1_kinematics import (
    G1_ISAACLAB_JOINT_NAMES,
    G1_TRACKED_BODY_NAMES,
    G1_URDF_PATH,
    quat_wxyz_to_matrix,
)
from imitationlab.envs.isaaclab.task_model.g1_math import CONTROL_DT, rotate


def _joint_value(settings, joint):
    if not isinstance(settings, dict):
        return settings
    return next(
        value for pattern, value in settings.items() if re.fullmatch(pattern, joint)
    )


def _prepare_colliders(tree):
    used = set()
    for body in tree.findall(".//worldbody") + tree.findall(".//body"):
        for geom in body.findall("geom"):
            if (
                geom.get("type") == "mesh"
                and geom.get("contype") == geom.get("conaffinity") == "0"
            ):
                body.remove(geom)
                continue
            used.add(geom.get("mesh"))
            if geom.get("type") == "cylinder":
                # Both MJCF sizes are radius and half-length of the straight segment.
                geom.set("type", "capsule")
            geom.set("friction", "1.0")
    assets = tree.find("asset")
    for mesh in assets.findall("mesh"):
        if mesh.get("name") in used:
            mesh.set("maxhullvert", "64")
        else:
            assets.remove(mesh)


def _load_robot():
    import steel_metal as sm

    source = G1_URDF_PATH.with_suffix(".xml")
    tree = ElementTree.parse(source)
    _prepare_colliders(tree)
    scales = {}
    joints = {j.get("name"): j for j in tree.findall(".//body/joint")}
    for actuator in tree.findall("actuator/motor"):
        name = actuator.attrib["joint"]
        drive = next(
            group
            for group in MIMIC_ACTUATORS.values()
            if any(re.fullmatch(pattern, name) for pattern in group["joint_names_expr"])
        )
        stiffness, damping, effort, armature = (
            _joint_value(drive[key], name)
            for key in ("stiffness", "damping", "joint_effort_limit", "armature")
        )
        actuator.tag = "position"
        actuator.attrib.update(
            kp=str(stiffness), kv=str(damping), forcerange=f"{-effort} {effort}"
        )
        joints[name].set("armature", str(armature))
        joints[name].set(
            "steelVelocityLimit", str(_joint_value(drive["joint_velocity_limit"], name))
        )
        scales[name] = 0.25 * effort / stiffness
    with tempfile.TemporaryDirectory() as tmp:
        tree.find("compiler").set(
            "meshdir", os.path.relpath(source.parent / "meshes", Path(tmp).resolve())
        )
        path = Path(tmp) / source.name
        tree.write(path)
        model = sm.load(path)
    if any(
        entry.attribute in ("steelVelocityLimit", "maxhullvert")
        for entry in model.import_report
    ):
        raise RuntimeError(
            "Rebuild the G1 SteelC library with pixi run -e steel-metal build-steel"
        )
    com = tree.find("worldbody/body/inertial").attrib["pos"]
    return (
        model,
        [scales[name] for name in G1_ISAACLAB_JOINT_NAMES],
        [float(x) for x in com.split()],
    )


class SteelG1Physics:
    """Translate link-origin twists and named PD setpoints at the solver boundary."""

    def __init__(
        self,
        worlds: int,
        device: str,
        *,
        contact_refresh_substeps: int = 2,
        randomize_context: bool = False,
    ):
        import steel_metal as sm

        if contact_refresh_substeps not in (1, 2, 3, 4):
            raise ValueError("contact_refresh_substeps must be between 1 and 4")
        model, scales, com = _load_robot()
        self.device = device
        self._step_in_flight = False
        mu = torch.ones(worlds)
        parameters = None
        if randomize_context:
            mu.uniform_(0.3, 1.2)
            # Steel averages the two materials. The context stores the ground contact coefficient.
            links = (2 * mu - 0.6)[:, None].expand(-1, model.link_count)
            parameters = sm.WorldParameters(link_friction=links.numpy())
        self.friction = mu.to(device)
        self.sim = sm.Sim(
            model,
            worlds,
            preset="newton",
            contacts="pipeline",
            world_parameters=parameters,
            on_failure="isolate",
            dt=CONTROL_DT / 4,
            substeps=4,
            iterations=8,
            # Falls can engage the whole body together with the velocity limits.
            max_rows_per_world=512,
            max_contact_pairs_per_world=128,
        )
        try:
            self.sim.set_contact_refresh_substeps(contact_refresh_substeps)
            if randomize_context:
                self.sim.update_shape_material(-1, 0, friction=0.6)
        except Exception:
            self.sim.close()
            raise
        layouts = [self.sim.joint(n).layout for n in G1_ISAACLAB_JOINT_NAMES]
        self.body_index = [self.sim.link_index(name) for name in G1_TRACKED_BODY_NAMES]
        self.q_index = [link.coords.start for link in layouts]
        self.d_index = [link.dofs.start for link in layouts]
        if (
            self.sim.coords_per_world != 36
            or self.sim.dofs_per_world != 35
            or not all(link.driven for link in layouts)
        ):
            self.sim.close()
            raise ValueError("Steel G1 must have a free pelvis and 29 position drives")
        self.default_q = torch.tensor(
            [
                next(
                    (v for p, v in DEFAULT_POSITIONS.items() if re.fullmatch(p, n)), 0.0
                )
                for n in G1_ISAACLAB_JOINT_NAMES
            ],
            device=device,
        )
        self.action_scale = torch.tensor(scales, device=device)
        self.root_com = torch.tensor(com, device=device)
        self._q_index = torch.tensor(self.q_index, device=device)
        self._d_index = torch.tensor(self.d_index, device=device)
        self._body_index = torch.tensor(self.body_index, device=device)
        # On MPS the solver's Metal buffers are PyTorch tensors, without a copy.
        self._shared = torch.device(device).type == "mps"
        if self._shared:
            self._q, self._qd, self._bodies, self._targets = (
                torch.from_dlpack(buffer)
                for buffer in (
                    self.sim.joint_q,
                    self.sim.joint_qd,
                    self.sim.body_position,
                    self.sim.target_pos,
                )
            )

    def _com_velocity_offset(self, quat, angular):
        r = rotate(quat_wxyz_to_matrix(quat), self.root_com.expand_as(angular))
        return torch.linalg.cross(angular, r)

    def _finish_learner_work(self):
        # Queued PyTorch reads and writes of the shared buffers must run
        # before the solver changes or reads them.
        if self._shared:
            torch.mps.synchronize()

    def _buffers(self):
        if self._step_in_flight:
            raise RuntimeError("Finish the Steel step before reading state")
        if self._shared:
            return self._q, self._qd
        return (
            torch.from_numpy(self.sim.joint_q.numpy().copy()).to(self.device),
            torch.from_numpy(self.sim.joint_qd.numpy().copy()).to(self.device),
        )

    def body_positions(self):
        if self._step_in_flight:
            raise RuntimeError("Finish the Steel step before reading body positions")
        if self._shared:
            return self._bodies[:, self._body_index, :3]
        positions = self.sim.body_position.numpy()[:, self.body_index, :3].copy()
        return torch.from_numpy(positions).to(self.device)

    def state(self):
        # The solver publishes xyz + xyzw at the free-joint anchor and a world COM twist.
        q, qd = self._buffers()
        quat, angular = q[:, [6, 3, 4, 5]], qd[:, 3:6]
        velocity = qd[:, :3] - self._com_velocity_offset(quat, angular)
        return torch.cat(
            (
                q[:, :3],
                quat,
                velocity,
                angular,
                q[:, self._q_index],
                qd[:, self._d_index],
            ),
            dim=-1,
        )

    def reset(self, ids, state):
        if not len(ids):
            return
        if self._step_in_flight:
            self.finish_step()
        state, n = state.to(self.device, dtype=torch.float32), len(ids)
        q = state.new_empty(n, 36)
        qd = state.new_empty(n, 35)
        q[:, :3], q[:, 3:7], q[:, self._q_index] = (
            state[:, :3],
            state[:, [4, 5, 6, 3]],
            state[:, 13:42],
        )
        qd[:, :3] = state[:, 7:10] + self._com_velocity_offset(
            state[:, 3:7], state[:, 10:13]
        )
        qd[:, 3:6], qd[:, self._d_index] = state[:, 10:13], state[:, 42:71]
        host_ids = ids.to("cpu", non_blocking=self._shared)
        self._finish_learner_work()
        worlds = np.ascontiguousarray(host_ids.numpy(), dtype=np.uint32)
        if self._shared:
            import mlx.core as mx

            self.sim.set_state(mx.from_dlpack(q), mx.from_dlpack(qd), worlds=worlds)
        else:
            self.sim.set_state(q.numpy(), qd.numpy(), worlds=worlds)

    def begin_step(self, action, offset):
        """Submit one control step. Until ``finish_step`` the solver owns the
        shared buffers; other work on the device runs beside it."""
        if self._step_in_flight:
            raise RuntimeError("A Steel step is already in flight")
        target = self.default_q + offset + self.action_scale * action
        if self._shared:
            self._targets[:, self._d_index] = target
        else:
            self.sim.target_pos.numpy()[:, self.d_index] = target.cpu().numpy()
        self._finish_learner_work()
        self.sim.step(wait=False)
        self._step_in_flight = True

    def finish_step(self):
        if not self._step_in_flight:
            raise RuntimeError("No Steel step is in flight")
        try:
            self.sim.synchronize()
        finally:
            self._step_in_flight = False
        return torch.from_numpy(self.sim.last_step_failures).to(self.device)

    def step(self, action, offset):
        self.begin_step(action, offset)
        return self.finish_step()

    def close(self):
        try:
            if self._step_in_flight:
                self.finish_step()
            self._finish_learner_work()
        finally:
            self.sim.close()
            # The pinned binding keeps Sim -> Buffer -> ndarray -> Sim alive after
            # close(). Drop its view cache; any external view still owns the Sim.
            self.sim._buffers.clear()
            if self._shared:
                self._q = self._qd = self._bodies = self._targets = None
