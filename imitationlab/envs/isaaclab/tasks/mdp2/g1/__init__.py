"""Nominal 50 Hz G1 explicit tracking on a single LAFAN1 reference."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch
import warp as wp
from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnvCfg
from isaaclab_isaacsim.sim.schemas import PhysxRigidBodyCfg
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from newton import ModelFlags

import isaaclab.sim as sim
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg

from imitationlab.envs.isaaclab.assets.unitree_g1.config import (
    UNITREE_G1_29DOF_MIMIC_ACTION_SCALE,
    UNITREE_G1_29DOF_MIMIC_CFG,
    unitree_g1_29dof_usd_articulation_cfg,
)
from imitationlab.envs.isaaclab.task_model.g1_kinematics import (
    G1_ISAACLAB_JOINT_NAMES,
    G1_TRACKED_BODY_NAMES,
    quat_wxyz_to_matrix,
)
from imitationlab.envs.isaaclab.task_model.g1_math import (
    CONTROL_DT,
    G1MDP,
    G1ReferenceLibrary,
)
from imitationlab.envs.isaaclab.tasks.mdp2.common import reference_clock


def _load_clip(manifest: Path) -> torch.Tensor:
    """Return XYZ, WXYZ and canonical joints. Unnamed files use Isaac order."""
    clips = json.loads(manifest.read_text())["dataset"]["trajectories"]["lafan1_csv"]
    if len(clips) != 1:
        raise ValueError("Explicit G1 tracking needs one LAFAN1 clip.")
    clip = clips[0]
    with np.load(manifest.parent / clip["path"], allow_pickle=False) as data:
        if data["fps"].item() != 50:
            raise ValueError("G1 tracking needs a 50 Hz reference.")
        if "qpos" in data:
            rows = data["qpos"]
        else:
            # Older LAFAN1 clips store the pelvis as the first body.
            rows = np.concatenate(
                (
                    data["body_pos_w"][:, 0],
                    data["body_quat_w"][:, 0],
                    data["joint_pos"],
                ),
                axis=1,
            )
        joints = G1_ISAACLAB_JOINT_NAMES
        if rows.ndim != 2 or rows.shape[1] != 7 + len(joints):
            raise ValueError("Invalid G1 reference pose width.")
        if "joint_names" in data:
            names = data["joint_names"].astype(str)
            if names.shape != (len(joints),) or set(names) != set(joints):
                raise ValueError(
                    "joint_names must contain every G1 joint exactly once."
                )
            columns = {name: i for i, name in enumerate(names, start=7)}
            rows = rows[:, [*range(7), *(columns[name] for name in joints)]]
    # Manifest bounds are one-based and inclusive.
    start, end = clip.get("frame_range", (1, len(rows)))
    if not 1 <= start < end <= len(rows):
        raise ValueError("Invalid G1 reference range.")
    poses = torch.from_numpy(rows[start - 1 : end]).float()
    if not torch.isfinite(poses).all() or (poses[:, 3:7].norm(dim=1) < 1e-6).any():
        raise ValueError("Invalid G1 reference pose.")
    poses[:, 3:7] = torch.nn.functional.normalize(poses[:, 3:7])
    return poses


class _Tracking:
    """Bind the live asset to the same task math as the imagined rollouts."""

    def __init__(self, poses):
        self.poses = poses

    def bind(self, robot, default_q, mask):
        device = default_q.device
        indices, _ = robot.find_joints(
            list(G1_ISAACLAB_JOINT_NAMES), preserve_order=True
        )
        bodies, _ = robot.find_bodies(list(G1_TRACKED_BODY_NAMES), preserve_order=True)
        self.joints = torch.tensor(indices, device=device)
        self.bodies = torch.tensor(bodies, device=device)
        scales = [
            next(
                s
                for pattern, s in UNITREE_G1_29DOF_MIMIC_ACTION_SCALE.items()
                if re.fullmatch(pattern, name)
            )
            for name in G1_ISAACLAB_JOINT_NAMES
        ]
        self.scale = default_q.new_tensor(scales)
        self.library = G1ReferenceLibrary.from_qpos(
            self.poses, [len(self.poses)], device=device
        )
        self.math = G1MDP(self.library, default_q[0, self.joints])
        self.rank = torch.zeros(len(default_q), dtype=torch.long, device=device)
        self.context = default_q.new_zeros((len(default_q), 33))
        # In this scene the only shapes are the G1 and the ground. Match
        # the nominal friction in the critic to both sides of each contact.
        friction = 1.0
        manager = sim.SimulationContext.instance().backend_manager
        wp.to_torch(manager.backend.model.shape_material_mu).fill_(friction)
        manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
        self.context[:, 0] = friction
        state = self.library.ref_state(self.rank, self.rank).clone()
        limits = robot.data.joint_pos_limits.torch[0, self.joints]
        state[:, 13:42].clamp_(limits[:, 0], limits[:, 1])
        self.start = state
        self.start_proprio = self.math.proprio(
            state, torch.zeros_like(state[:, 13:42]), self.context, self.rank, self.rank
        )

    def reset(self, mask, robot, origins, pose, com_vel, q, qd, target, history):
        """Convert link-origin velocity to COM velocity for the MDP2 writer."""
        state = self.start
        quat = state[:, 3:7]
        offset = robot.data.body_com_pos_b.torch[:, 0]
        lever = (quat_wxyz_to_matrix(quat) @ offset[..., None]).squeeze(-1)
        omega = state[:, 10:13]
        linear = state[:, 7:10] + torch.linalg.cross(omega, lever)
        mask = mask[:, None]
        pose.copy_(
            torch.where(
                mask,
                torch.cat((state[:, :3] + origins, quat[:, 1:], quat[:, :1]), -1),
                pose,
            )
        )
        com_vel.copy_(torch.where(mask, torch.cat((linear, omega), -1), com_vel))
        for dst, src in (
            (q, state[:, 13:42]),
            (qd, state[:, 42:]),
            (target, state[:, 13:42]),
        ):
            dst.index_copy_(
                1, self.joints, torch.where(mask, src, dst.index_select(1, self.joints))
            )
        history.copy_(
            torch.where(mask[:, :, None], self.start_proprio[:, None], history)
        )

    def act(self, action, target, mask):
        target.index_copy_(1, self.joints, self.math.default_q + self.scale * action)

    def state(self, robot, origins, pose, q, qd):
        return torch.cat(
            (
                pose[:, :3] - origins,
                pose[:, 6:],
                pose[:, 3:6],
                robot.data.root_link_lin_vel_w.torch,
                robot.data.root_link_ang_vel_w.torch,
                q.index_select(1, self.joints),
                qd.index_select(1, self.joints),
            ),
            -1,
        )

    def append(self, history, state, action, frame):
        # Reset-event update runs once after scoring and before final observations.
        x = self.math.proprio(state, action, self.context, self.rank, frame.long())
        history.copy_(torch.cat((history[:, 1:], x[:, None]), 1))

    def reward(self, robot, origins, state, action, previous, frame):
        data = robot.data
        pos = data.body_pos_w.torch.index_select(1, self.bodies) - origins[:, None]
        quat = data.body_quat_w.torch.index_select(1, self.bodies)
        rot = quat_wxyz_to_matrix(torch.roll(quat, 1, dims=-1))
        body = (
            pos,
            rot,
            data.body_link_lin_vel_w.torch.index_select(1, self.bodies),
            data.body_link_ang_vel_w.torch.index_select(1, self.bodies),
        )
        value, _ = self.math.reward(
            state, action, previous, self.rank, frame.long(), body_state=body
        )
        previous.copy_(action)
        return value / CONTROL_DT

    def failed(self, state, frame):
        return self.math.termination(state, self.rank, frame.long(), hard=True)

    def policy(self, history, frame):
        return torch.cat(
            (history.flatten(1), self.library.goal(self.rank, frame.long(), 10)), -1
        )

    def critic(self, state, frame):
        features = self.math.critic_features(
            state, self.context, self.rank, frame.long()
        )
        return torch.cat((features, self.library.goal(self.rank, frame.long(), 10)), -1)


def _task(poses):
    track = _Tracking(poses)
    robot = mdp2.Entity("robot")
    scene = {"robot": robot, "origins": mdp2.Entity("scene").env_origins}
    commands, quantities = reference_clock(len(poses) - 1)
    frame = mdp2.quantities.frame
    current = {"state": mdp2.quantities.live, "frame": frame}
    quantities["live"] = mdp2.Quantity(
        mdp2.Term(torch=track.state, shape=("worlds", 71)),
        inputs={
            **scene,
            "pose": robot.root_link_pose_w,
            "q": robot.joint_pos,
            "qd": robot.joint_vel,
        },
    )
    history = mdp2.term_state("events.reference", "history")

    def features(fn, width, **inputs):
        term = mdp2.Term(torch=fn, shape=("worlds", width))
        return mdp2.ObservationGroup(
            {"features": mdp2.Observation(term, inputs=inputs)}, concatenate=False
        )

    return mdp2.TaskCfg(
        commands=commands,
        quantities=quantities,
        actions={
            "joint_pos": mdp2.Action(
                mdp2.Term(torch=track.act, shape=("worlds", 29)),
                outputs={"target": robot.joint_pos_target},
            )
        },
        events={
            "bind": mdp2.Event(
                mdp2.Term(torch=track.bind),
                mode=mdp2.EventMode.STARTUP,
                inputs={"robot": robot, "default_q": robot.default_joint_pos},
            ),
            "reference": mdp2.Event(
                mdp2.Term(
                    torch=mdp2.Implementation(track.reset, update=track.append),
                    state={"history": mdp2.State(("worlds", 10, 99), persistent=True)},
                ),
                inputs={**scene, **current, "action": mdp2.last_action},
                outputs={
                    "pose": robot.root_link_pose_w,
                    "com_vel": robot.root_com_vel_w,
                    "q": robot.joint_pos,
                    "qd": robot.joint_vel,
                    "target": robot.joint_pos_target,
                },
            ),
        },
        rewards={
            "replica": mdp2.Reward(
                mdp2.Term(
                    torch=track.reward, state={"previous": mdp2.State(("worlds", 29))}
                ),
                inputs={**scene, **current, "action": mdp2.last_action},
            )
        },
        terminations={
            "time_out": mdp2.TimeLimit(10.0),
            "tracking_failed": mdp2.Termination(
                mdp2.Term(torch=track.failed), inputs=current
            ),
            "reference_finished": mdp2.Termination(
                mdp2.Term(torch=lambda frame: frame >= len(poses) - 1),
                inputs={"frame": frame},
                time_out=True,
            ),
        },
        observations={
            "policy": features(track.policy, 1720, history=history, frame=frame),
            "critic": features(track.critic, 914, **current),
        },
    )


def build_cfg(bank: str, num_envs: int, *, capture: bool) -> MDP2RLEnvCfg:
    """Build a deterministic nominal tracking task with resets at clip start."""
    scene = InteractiveSceneCfg(num_envs=num_envs, env_spacing=0.0)
    scene.ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim.GroundPlaneCfg())
    robot = unitree_g1_29dof_usd_articulation_cfg(UNITREE_G1_29DOF_MIMIC_CFG)
    robot.prim_path = "{ENV_REGEX_NS}/Robot"
    robot.spawn.activate_contact_sensors = False
    robot.spawn.articulation_props = [
        NewtonArticulationCfg(self_collision_enabled=False)
    ]
    robot.spawn.rigid_props = {
        "/.*": [
            PhysxRigidBodyCfg(
                disable_gravity=False, linear_damping=0.0, angular_damping=0.0
            )
        ]
    }
    scene.robot = robot
    physics = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=500,
            nconmax=128,
            cone="pyramidal",
            integrator="implicitfast",
            use_mujoco_contacts=True,
        ),
        num_substeps=4,
    )
    return MDP2RLEnvCfg(
        scene=scene,
        sim=sim.SimulationCfg(dt=CONTROL_DT, physics=physics),
        decimation=1,
        task=_task(_load_clip(Path(bank))),
        capture=capture,
        compute_final_obs=True,
    )
