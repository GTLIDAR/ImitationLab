"""G1 motion and MDP equations of ``imitation-g1-v1``, independent of the simulator runtime.
License notice: ``third_party/licenses/supermimic_vibed.txt``.

Reimplemented from ``zita-ch/supermimic_vibed`` at commit ``0525a23``
(MIT license), specifically ``motion.py``, ``mdp.py`` and ``kinematics.py``.
No code from the reference checkout is imported or executed. Joint coordinates
use this repository's canonical named order; the reference uses SDK order.

The input bank is this repository's 50 Hz qpos arrays. Velocities are derived
again within each clip by central differences (one-sided at its endpoints),
as in the replica. Body velocities are FK link-origin twists, never COM
velocities. By default only the 71-D physical states are resident; body FK is
evaluated on gathered rows, avoiding a second full BONES body-state bank. A run
on a small bank can ask for tables of goals and body states (``mbrl.goal_table``,
``mbrl.reference_body_table``), which hold the same numbers.

``G1MDP(reward_kernel_scale=k)`` multiplies the six tracking-kernel widths by
``k``, as NDM Gym's ``--reward_std_scale`` does (``training_reward_cfg`` in
``ndm_gym/train.py`` at ``05ea9f3``; MIT notices in
``third_party/licenses/ndm_gym.txt``). At ``k = 1`` the arithmetic is the
unscaled one bit for bit.

``G1MDP(reward_heading_velocity=True)`` turns the reference body velocities by
the same heading offset as the re-anchored pose targets before the two velocity
terms compare them, as upstream SuperMimic ``5fb9229`` does. Off by default.

``drift_weight``, ``semi_implicit_drift``, ``structured_targets`` and
``structured_integrate`` (``mbrl.dynamics_structured``) port the drift, ``targets`` and
``integrate`` of NDM Gym's ``SemiImplicitIncrementWorldModel``
(``ndm_gym/worldmodels/semi_implicit.py`` at ``05ea9f3``, itself from BlinkMimic
``d264658``; same MIT notices) to this module's 71-D state and WXYZ quaternions.
``mirror_joint_map`` and ``G1Mirror`` (``mbrl.dynamics_mirror``) port ``Mirror`` of
``ndm_gym/algos/blinkmimic.py`` (same notices), by joint name. ``G1MDP.reward``'s
``contact`` argument adds ``g1_contact``'s term as ``ndm_gym/tasks/tracking.py``'s
``reward(..., contact=...)`` does (same notices).
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from imitationlab.envs.isaaclab.task_model.g1_kinematics import (
    G1_ISAACLAB_JOINT_NAMES,
    G1_TRACKED_BODY_NAMES,
    G1_URDF_PATH,
    G1Kinematics,
    matrix_to_rot6d,
    quat_wxyz_to_matrix,
)
from imitationlab.envs.isaaclab.task_model.g1_contact import contact_term
from imitationlab.envs.isaaclab.task_model.quat import (
    quat_exp,
    quat_mul,
    quat_normalize,
)
from imitationlab.envs.isaaclab.task_model.rotations import mat_to_quat

STATE_DIM = 71
"""Physical state: pelvis position (env-local), quaternion (w, x, y, z), world linear
and angular velocity of the pelvis link origin, joint positions and velocities in
``G1_ISAACLAB_JOINT_NAMES`` order."""
ACTION_DIM = 29
INCREMENT_DIM = 70


def unpack(state: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    return (
        state[..., 0:3],
        state[..., 3:7],
        state[..., 7:10],
        state[..., 10:13],
        state[..., 13:42],
        state[..., 42:71],
    )


def pack(
    p: Tensor, quat: Tensor, v: Tensor, w: Tensor, q: Tensor, qd: Tensor
) -> Tensor:
    return torch.cat((p, quat, v, w, q, qd), dim=-1)


CONTROL_DT = 0.02
RESET_NOISE_WIDTHS = {
    "position": (0.05, 0.05, 0.01),
    "rotation": (0.1, 0.1, 0.2),
    "linear_velocity": (0.5, 0.5, 0.2),
    "angular_velocity": (0.52, 0.52, 0.78),
}
REFERENCE_TABLE_LIMIT_BYTES = 8 * 2**30
"""Largest table of one kind: LAFAN1 needs 1.2 GiB of goals, a BONES bank about 129."""
TABLE_CHUNK = 4096
"""Rows per call when a table is built. The computation it replaces rounds differently
at some batch shapes: on an RTX A4500, 34 of 98.7M goal entries of LAFAN1 differ between
batches of 65536 and 135168, by at most 1e-6 relative. Batches of 777, 4096 and 135168
agree with each other, so this size matches what training computes there."""
PROPRIO_DIM = 99
GOAL_FRAME_DIM = 73
GOAL_FRAME_JOINT_POS = 3 + 6 + 3 + 3
"""Where the reference joint positions start in one goal frame of ``G1ReferenceLibrary.goal``:
after the position, the rotation (6D) and the linear and angular velocities."""
CONTEXT_DIM = 33
OBS_NOISE_WIDTH = (
    (0.01,) * 29 + (0.5,) * 29 + (0.2,) * 3 + (0.05,) * 3 + (0.0,) * 29 + (0.05,) * 6
)
# OBS_SCALE in the replica's mdp.py is unused by its actual Policy/train path.
# The task deliberately emits the raw noisy observation; the actor owns normalization.
REWARD_WEIGHTS = {
    "body_pos": 1.0,
    "body_ori": 1.0,
    "body_lin_vel": 1.0,
    "body_ang_vel": 1.0,
    "root_pos": 0.5,
    "root_ori": 0.5,
    "action_rate": -0.1,
    "joint_limit": -2.0,
}
REWARD_STDS = {
    "body_pos": 0.3,  # m
    "body_ori": 0.4,  # rad
    "body_lin_vel": 1.0,  # m/s
    "body_ang_vel": 3.14,  # rad/s
    "root_pos": 0.3,  # m
    "root_ori": 0.4,  # rad
}
"""Widths of the Gaussian tracking rewards."""


def rotate(rotation: Tensor, vector: Tensor) -> Tensor:
    return (rotation @ vector.unsqueeze(-1)).squeeze(-1)


def heading(rotation: Tensor) -> Tensor:
    """Replica heading, including its epsilon at a vertical projected axis."""
    x, y = rotation[..., 0, 0], rotation[..., 1, 0]
    norm = torch.sqrt(x.square() + y.square() + 1e-9)
    c, s = x / norm, y / norm
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, zero, s, c, zero, zero, zero, one), -1).reshape(
        *c.shape, 3, 3
    )


def rotation_vector(rotation: Tensor) -> Tensor:
    """Shortest SO(3) log, stable for the endpoint finite difference near pi."""
    quat = mat_to_quat(rotation)
    xyz = quat[..., 1:]
    sine = xyz.norm(dim=-1, keepdim=True)
    angle = 2 * torch.atan2(sine, quat[..., :1])
    scale = torch.where(
        sine < 1e-6, 2 / quat[..., :1].clamp_min(1e-6), angle / (sine + 1e-12)
    )
    return xyz * scale


def rotation_error_sq(a: Tensor, b: Tensor) -> Tensor:
    """The replica's clamped squared geodesic angle, including its zero floor."""
    cosine = ((a * b).sum((-1, -2)) - 1) / 2
    return cosine.clamp(-1 + 1e-6, 1 - 1e-6).acos().square()


def normalize_context(context: Tensor) -> Tensor:
    return torch.cat(
        (
            (context[..., :1] - 0.75) / 0.45,
            context[..., 1:30] / 0.01,
            context[..., 30:33] / 0.05,
        ),
        -1,
    )


def invariant_features(state: Tensor) -> Tensor:
    p, quat, v, w, q, qd = unpack(state)
    rotation = quat_wxyz_to_matrix(quat)
    transpose = rotation.transpose(-1, -2)
    return torch.cat(
        (
            p[..., 2:3],
            matrix_to_rot6d(heading(rotation).transpose(-1, -2) @ rotation),
            rotate(transpose, v),
            rotate(transpose, w),
            q,
            qd,
        ),
        -1,
    )


def increment(state: Tensor, next_state: Tensor) -> Tensor:
    """Replica local-coordinate state difference (71 physical, 70 tangent)."""
    p, quat, v, w, q, qd = unpack(state)
    pn, quatn, vn, wn, qn, qdn = unpack(next_state)
    rotation = quat_wxyz_to_matrix(quat)
    rt = rotation.transpose(-1, -2)
    return torch.cat(
        (
            rotate(heading(rotation).transpose(-1, -2), pn - p),
            rotation_vector(rt @ quat_wxyz_to_matrix(quatn)),
            rotate(rt, vn - v),
            rotate(rt, wn - w),
            qn - q,
            qdn - qd,
        ),
        -1,
    )


def integrate(state: Tensor, residual: Tensor) -> Tensor:
    p, quat, v, w, q, qd = unpack(state)
    rotation = quat_wxyz_to_matrix(quat)
    return pack(
        p + rotate(heading(rotation), residual[..., :3]),
        quat_normalize(quat_mul(quat, quat_exp(residual[..., 3:6]))),
        v + rotate(rotation, residual[..., 6:9]),
        w + rotate(rotation, residual[..., 9:12]),
        q + residual[..., 12:41],
        qd + residual[..., 41:70],
    )


def state_error(predicted: Tensor, truth: Tensor) -> Tensor:
    return increment(truth, predicted)


def drift_weight(substeps: int) -> float:
    """``mbrl.dynamics_structured``: the weight c of the new velocity in the position change of one
    control step of ``substeps`` semi-implicit substeps whose velocity changes linearly from
    v to v': sum_k k / n^2 = (n + 1) / (2 n), 0.625 for the task's four Newton substeps."""
    if substeps < 1:
        raise ValueError(f"A control step needs at least one substep, got {substeps}.")
    return (substeps + 1) / (2 * substeps)


def semi_implicit_drift(
    state: Tensor,
    v1: Tensor,
    w1: Tensor,
    qd1: Tensor,
    weight: float,
    dt: float = CONTROL_DT,
) -> tuple[Tensor, Tensor, Tensor]:
    """The position change dt ((1 - c) v + c v') that the old and new velocities imply, in
    the frames of ``increment``: the heading frame for the root position, the body frame
    for the rotation vector, joint coordinates for the joints."""
    _, quat, v, w, _, qd = unpack(state)
    rotation = quat_wxyz_to_matrix(quat)
    a, b = dt * (1 - weight), dt * weight
    return (
        rotate(heading(rotation).transpose(-1, -2), a * v + b * v1),
        rotate(rotation.transpose(-1, -2), a * w + b * w1),
        a * qd + b * qd1,
    )


def structured_targets(state: Tensor, next_state: Tensor, weight: float) -> Tensor:
    """The semi-implicit model's outputs (70) for ``state -> next_state``: the velocity
    increments of ``increment``, and for the positions the corrections on top of the drift."""
    inc = increment(state, next_state)
    _, _, v1, w1, _, qd1 = unpack(next_state)
    gp, gth, gq = semi_implicit_drift(state, v1, w1, qd1, weight)
    return torch.cat(
        (
            inc[..., :3] - gp,
            inc[..., 3:6] - gth,
            inc[..., 6:12],
            inc[..., 12:41] - gq,
            inc[..., 41:70],
        ),
        -1,
    )


def structured_integrate(state: Tensor, output: Tensor, weight: float) -> Tensor:
    """The next state from the semi-implicit model's denormalized outputs: new velocities
    first, then positions by the drift plus the corrections (``integrate``)."""
    _, quat, v, w, _, qd = unpack(state)
    rotation = quat_wxyz_to_matrix(quat)
    v1 = v + rotate(rotation, output[..., 6:9])
    w1 = w + rotate(rotation, output[..., 9:12])
    qd1 = qd + output[..., 41:70]
    gp, gth, gq = semi_implicit_drift(state, v1, w1, qd1, weight)
    return integrate(
        state,
        torch.cat(
            (
                output[..., :3] + gp,
                output[..., 3:6] + gth,
                output[..., 6:12],
                output[..., 12:41] + gq,
                output[..., 41:70],
            ),
            -1,
        ),
    )


def joint_limits(
    device: torch.device | str, dtype: torch.dtype = torch.float32
) -> Tensor:
    """Hard URDF joint limits in the bank's canonical named order."""
    nodes = {
        node.attrib["name"]: node.find("limit")
        for node in ET.parse(G1_URDF_PATH).getroot().findall("joint")
    }
    return torch.tensor(
        [
            [float(nodes[name].attrib[bound]) for bound in ("lower", "upper")]
            for name in G1_ISAACLAB_JOINT_NAMES
        ],
        device=device,
        dtype=dtype,
    )


def soft_joint_limits(
    device: torch.device | str, dtype: torch.dtype = torch.float32, factor: float = 0.9
) -> Tensor:
    limits = joint_limits(device, dtype)
    mid = limits.mean(-1, keepdim=True)
    return mid + factor * (limits - mid)


def mirror_joint_map(
    names: tuple[str, ...] = G1_ISAACLAB_JOINT_NAMES,
) -> tuple[list[int], list[float]]:
    """``mbrl.dynamics_mirror``: each joint's left-right partner (its index in ``names``) and the
    sign of its mirrored angle, by name, since this repository's joint order is not
    NDM Gym's. Roll and yaw axes reverse under the reflection, the waist's too (-1);
    pitch, knee and elbow axes do not (+1)."""
    perm, sign = [], []
    for name in names:
        partner = (
            name.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
        )
        perm.append(names.index(partner))
        sign.append(
            -1.0 if any(f"_{axis}_" in name for axis in ("roll", "yaw")) else 1.0
        )
    return perm, sign


class G1Mirror:
    """``mbrl.dynamics_mirror``: the reflection M = diag(1, -1, 1) of the world's y axis on the
    71-D state, the 29 joint coordinates (also the actions, normalized setpoints, when
    the default pose and the action scale are symmetric) and the 33-D context.

    Positions and linear velocities map to M x, rotations to M R M, which on a WXYZ
    quaternion is (w, -x, y, -z), angular velocities (pseudo-vectors) to -M w, joints
    to their partners (``mirror_joint_map``). In the context the friction stays, the
    joint offsets mirror as joints and the torso's lateral COM offset changes sign.
    Every map is a permutation with signs, so it is exact and its own inverse.
    """

    def __init__(self, device: torch.device | str) -> None:
        perm, sign = mirror_joint_map()
        self.perm = torch.tensor(perm, device=device)
        self.sign = torch.tensor(sign, device=device)
        self.vector = torch.tensor([1.0, -1.0, 1.0], device=device)
        self.quat = torch.tensor([1.0, -1.0, 1.0, -1.0], device=device)

    def actor_reflection(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Signed permutations matching G1MDP.proprio and G1ReferenceLibrary.goal."""
        v, j = self.vector, self.sign
        rotation = (v[:, None] * v[:2]).flatten()
        proprio = (j, j, -v, v, j, rotation)
        goal = (v, rotation, v, -v, j, j)
        fields = proprio * 10 + goal * 10
        indices = []
        offset = 0
        for signs in fields:
            local = (
                self.perm if signs is j else torch.arange(len(signs), device=v.device)
            )
            indices.append(offset + local)
            offset += len(signs)
        return torch.cat(indices), torch.cat(fields), self.perm, j

    def joints(self, x: Tensor) -> Tensor:
        return x[..., self.perm] * self.sign

    def state(self, state: Tensor) -> Tensor:
        p, quat, v, w, q, qd = unpack(state)
        return pack(
            p * self.vector,
            quat * self.quat,
            v * self.vector,
            -w * self.vector,
            self.joints(q),
            self.joints(qd),
        )

    def context(self, context: Tensor) -> Tensor:
        return torch.cat(
            (
                context[..., :1],
                self.joints(context[..., 1:30]),
                context[..., 30:33] * self.vector,
            ),
            -1,
        )


@dataclass
class G1ReferenceFrames:
    root_pos: Tensor
    root_rot: Tensor
    root_lin_vel: Tensor
    root_ang_vel: Tensor
    joint_pos: Tensor
    joint_vel: Tensor
    body_pos: Tensor
    body_rot: Tensor
    body_lin_vel: Tensor
    body_ang_vel: Tensor
    valid: Tensor


class G1ReferenceLibrary:
    """Compact qpos-derived 50 Hz bank shared by the live env and task model."""

    def __init__(
        self,
        env: Any,
        device: torch.device | str,
        chunk: int = 65536,
        *,
        host_mapped: bool = False,
        managed: bool = False,
        host_shared: bool = False,
        shared_file: str = "",
        state_builder=None,
        _packed_qpos: Tensor | None = None,
    ) -> None:
        """``host_mapped`` (env ``library_host_mapped``): keep ``states`` in host
        memory registered with CUDA (``HostMappedTensor``) and expose its device alias,
        so every gather reads the rows over PCIe inside the kernel and the bank takes no
        GPU memory (47.5M rows of the full BONES-SEED bank are 13.5 GiB). ``managed``
        (env ``library_managed``): the rows on CUDA managed memory instead
        (``ManagedTensor``): pages the GPU reads migrate to it and stay as read-only
        duplicates, so the hot clips are served from device memory. Values and indices
        are the same either way, so reads equal the resident library bit for bit."""
        tm = env.trajectory_manager
        self.device = torch.device(device)
        self.host_mapped = bool(host_mapped)
        self.shared_file = str(shared_file)
        self._shared_rows: Any = None
        if (host_shared or shared_file) and not host_mapped:
            raise ValueError(
                "a shared reference library requires library_host_mapped=true."
            )
        self.managed = bool(managed)
        if self.host_mapped and self.managed:
            raise ValueError("library_host_mapped and library_managed are exclusive.")
        self._host_mapping: Any = None
        self.start = tm.start.to(device=self.device, dtype=torch.long)
        self.length = tm.length.to(device=self.device, dtype=torch.long)
        if chunk < 1 or self.start.numel() == 0 or bool((self.length < 2).any()):
            raise ValueError(
                "The reference library requires a nonempty bank with at least two frames per clip and a positive chunk."
            )
        expected = torch.cat((self.length.new_zeros(1), self.length.cumsum(0)[:-1]))
        if not torch.equal(self.start, expected):
            raise ValueError("Reference clips must form a contiguous, zero-based bank.")
        names = tuple(
            getattr(tm, "reference_joint_names", ()) or G1_ISAACLAB_JOINT_NAMES
        )
        if names != G1_ISAACLAB_JOINT_NAMES:
            raise ValueError("The qpos joint order must be G1_ISAACLAB_JOINT_NAMES.")
        self.body_names = G1_TRACKED_BODY_NAMES
        self.kin = G1Kinematics().to(self.device)
        self.goal_table: Tensor | None = None
        self.body_table: tuple[Tensor, Tensor, Tensor, Tensor] | None = None
        self.num_rows = int((self.start + self.length).max().item())
        if state_builder is not None:
            self.states = state_builder(self)
            return
        if self.host_mapped:
            if self.device.type != "cuda":
                raise ValueError(
                    "library_host_mapped maps host rows into a CUDA device."
                )
            from imitationlab.envs.isaaclab.envs.host_mapped import HostMappedTensor

            if host_shared or shared_file:
                from imitationlab.envs.isaaclab.task_model.shared_host_rows import (
                    SharedHostRows,
                )

                self._shared_rows = SharedHostRows(self.num_rows, 71, path=shared_file)
                self.shared_file = self._shared_rows.path
                host = self._shared_rows.host
            else:
                host = torch.zeros(self.num_rows, 71)
            self._host_mapping = HostMappedTensor(host, self.device)
            self.states = self._host_mapping.device_view
        elif self.managed:
            if self.device.type != "cuda":
                raise ValueError("library_managed is read through a CUDA device.")
            from imitationlab.envs.isaaclab.envs.managed import ManagedTensor

            self._host_mapping = ManagedTensor(
                (self.num_rows, 71), torch.float32, self.device
            )
            self.states = self._host_mapping.tensor
            # The fill writes from the device: keep the pages home on the host for it,
            # so no 13 GiB migrates in; afterwards let the reads pull their pages.
            self._host_mapping.prefer_host(True)
        else:
            self.states = torch.zeros(self.num_rows, 71, device=self.device)
        if shared_file:
            # The trainer publishes this descriptor only after construction and
            # a device synchronization. Never rewrite the shared rows here.
            return

        def read(span):
            # Slice packed rows directly so a mapped bank needs no host gather.
            if _packed_qpos is not None:
                return _packed_qpos[span]
            index = torch.arange(span.start, span.stop, device=tm.storage_device)
            return tm.rb[index]["qpos"]

        for lo in range(0, self.num_rows, chunk):
            hi = min(lo + chunk, self.num_rows)
            self.states[lo:hi].copy_(self.state_chunk(read, lo, hi))
        if self.managed:
            torch.cuda.synchronize(self.device)
            self._host_mapping.prefer_host(False)
            self._host_mapping.read_mostly(True)
        if host_shared:
            torch.cuda.synchronize(self.device)

    def state_chunk(self, read_qpos, lo: int, hi: int) -> Tensor:
        """Build physical states from a contiguous range of host or device qpos."""
        # One halo on either side. The endpoint of a clip uses a one-sided difference.
        base = max(0, lo - 1)
        block = read_qpos(slice(base, min(self.num_rows, hi + 1))).to(
            self.device, torch.float32
        )
        index = torch.arange(lo, hi, device=self.device)
        rank = torch.searchsorted(self.start, index, right=True) - 1
        first = self.start[rank]
        prev = (index - 1).maximum(first)
        nxt = (index + 1).minimum(first + self.length[rank] - 1)
        a, b = block[prev - base], block[nxt - base]
        dt = ((nxt - prev).float() * CONTROL_DT)[:, None]
        ang = rotation_vector(
            quat_wxyz_to_matrix(b[:, 3:7]) @ quat_wxyz_to_matrix(a[:, 3:7]).mT
        )
        q = block[lo - base : hi - base]
        return torch.cat(
            (
                q[:, :7],
                (b[:, :3] - a[:, :3]) / dt,
                ang / dt,
                q[:, 7:],
                (b[:, 7:] - a[:, 7:]) / dt,
            ),
            -1,
        )

    @classmethod
    def from_qpos(
        cls,
        qpos: Tensor,
        lengths: Tensor | list[int],
        *,
        host_mapped: bool = False,
        managed: bool = False,
        host_shared: bool = False,
        shared_file: str = "",
        state_builder=None,
        device=None,
    ) -> G1ReferenceLibrary:
        """Build from already ordered 50 Hz rows (also useful for CPU tests)."""
        from types import SimpleNamespace

        lens = torch.as_tensor(lengths, device=qpos.device, dtype=torch.long)
        starts = torch.cat((lens.new_zeros(1), lens.cumsum(0)[:-1]))
        if int(lens.sum()) != len(qpos):
            raise ValueError("Clip lengths must cover every qpos row exactly.")

        class Rows:
            def __getitem__(self, index: Tensor) -> dict[str, Tensor]:
                return {"qpos": qpos[index]}

        tm = SimpleNamespace(
            start=starts, length=lens, rb=Rows(), storage_device=qpos.device
        )
        return cls(
            SimpleNamespace(trajectory_manager=tm),
            device or qpos.device,
            state_builder=state_builder,
            _packed_qpos=qpos
            if isinstance(qpos, Tensor) and qpos.is_contiguous()
            else None,
            host_mapped=host_mapped,
            managed=managed,
            host_shared=host_shared,
            shared_file=shared_file,
        )

    #: The rows and tables are files the device reads in place (Steel Metal's
    #: ``map_reference``): they take no device memory.
    file_mapped: bool = False

    @property
    def num_trajectories(self) -> int:
        """Clips in the bank."""
        return int(len(self.length))

    def resident_bytes(self) -> int:
        """Bytes of the rows and tables on the device; a host-mapped or managed bank's
        rows live in host memory (managed: migrating as read) and count 0 here."""
        if self.file_mapped:
            return 0
        tables = (
            *(self.body_table or ()),
            *(() if self.goal_table is None else (self.goal_table,)),
        )
        rows = () if (self.host_mapped or self.managed) else (self.states,)
        return sum(t.numel() * t.element_size() for t in (*rows, *tables))

    def _bank_rows(self) -> tuple[Tensor, Tensor]:
        """Rank and frame of every bank row."""
        index = torch.arange(self.num_rows, device=self.device)
        rank = torch.searchsorted(self.start, index, right=True) - 1
        return rank, index - self.start[rank]

    def _check_table_size(self, name: str, row_floats: int) -> None:
        size = self.num_rows * row_floats * 4
        if size > REFERENCE_TABLE_LIMIT_BYTES:
            raise ValueError(
                f"mbrl.{name}: {self.num_rows} rows need {size / 2**30:.1f} GiB, above "
                f"the limit of {REFERENCE_TABLE_LIMIT_BYTES / 2**30:.0f} GiB."
            )

    @torch.no_grad()
    def build_goal_table(self, count: int = 10, chunk: int = TABLE_CHUNK) -> None:
        """``mbrl.goal_table``: ``goal`` of every row, computed once by the same code,
        which ``goal`` then reads. Frames past a clip clamp to its last row, whose
        goal they share."""
        if self.goal_table is not None:
            if self.goal_table.shape[1] != count * GOAL_FRAME_DIM:
                raise ValueError("The bank's goal table holds another goal length.")
            return
        self._check_table_size("goal_table", count * GOAL_FRAME_DIM)
        rank, frame = self._bank_rows()
        table = torch.empty(self.num_rows, count * GOAL_FRAME_DIM, device=self.device)
        for lo in range(0, self.num_rows, chunk):
            hi = min(lo + chunk, self.num_rows)
            table[lo:hi] = self.goal(rank[lo:hi], frame[lo:hi], count)
        self.goal_table = table

    @torch.no_grad()
    def build_body_table(self, chunk: int = TABLE_CHUNK) -> None:
        """``mbrl.reference_body_table``: the body poses and twists ``gather`` computes by
        FK, of every row, which ``gather`` then reads."""
        if self.body_table is not None:
            return
        self._check_table_size("reference_body_table", len(self.body_names) * 18)
        rank, frame = self._bank_rows()
        parts = []
        for lo in range(0, self.num_rows, chunk):
            ref = self.gather(rank[lo : lo + chunk], frame[lo : lo + chunk])
            parts.append(
                (ref.body_pos, ref.body_rot, ref.body_lin_vel, ref.body_ang_vel)
            )
        self.body_table = tuple(torch.cat(column) for column in zip(*parts))

    # -- rollout window (``mbrl.reference_window``) ----------------------------------
    #: While a window is open, ``rank`` arguments are window slots (0..B-1), not bank
    #: ranks, and every read comes from ``win_states``; see ``open_window``.
    win_active: bool = False
    win_states: Tensor | None = None
    win_rows: Tensor | None = None
    win_start: Tensor | None = None
    win_length: Tensor | None = None

    def open_window(self, rank: Tensor, frame: Tensor, length: int) -> Tensor:
        """Gather the rows of ``length`` consecutive frames from ``frame`` of each clip
        ``rank`` (both (B,)) once, and serve every read until ``close_window`` from
        them: ``mbrl.reference_window``.

        Afterwards a read's ``rank`` is the window slot b (``torch.arange(B)``, which
        this returns) and its ``frame`` is a bank frame of that clip, at or after
        ``frame[b]``. The row a read gets is the row the bank would give: a frame past
        the clip's end clamps to its last row, which the window holds when the clip
        ends inside it, and a read is never past the window's end, so ``_index``
        keeps its formula with ``win_start[b] = b * length - frame[b]`` and
        ``win_length[b] = length[rank[b]]``. ``valid`` flags and ``frames_left`` use
        the clip length as before. ``bank_rows`` maps a window index back to its bank
        row (for tables indexed by bank row). One gather of B * ``length`` rows
        replaces a gather per step and per goal frame, which on a host-mapped bank
        read over PCIe every time. Values are the bank's, bit for bit.
        """
        if self.win_active:
            raise RuntimeError("A reference window is already open.")
        if rank.ndim != 1 or frame.shape != rank.shape or length < 1:
            raise ValueError(
                "open_window needs (B,) ranks and frames and a positive length."
            )
        frames = frame.unsqueeze(1) + torch.arange(length, device=frame.device)
        rows, _ = self._bank_index(rank, frames)  # bank rows, whatever chunk is active
        self.win_rows = rows.reshape(-1)
        self.win_states = self.states[self.win_rows]
        slots = torch.arange(rank.shape[0], device=rank.device)
        self.win_start = slots * length - frame
        self.win_length = self.length[rank]
        self.win_active = True
        return slots

    def close_window(self) -> None:
        self.win_active = False
        self.win_states = self.win_rows = self.win_start = self.win_length = None

    # -- per-env chunk (env ``library_env_window``) -------------------------------
    #: Frames past the cursor an env step reads: the goal's 10 future frames (the
    #: latent task's skill frames f+1..f+10), plus one of margin.
    ENV_LOOKAHEAD = 12
    env_win_active: bool = False
    env_window = None

    def env_window_open(self, num_envs: int, length: int) -> None:
        """Hold, per env, ``length`` consecutive rows of its clip on the device: the
        env's reads of the current frame and its look-ahead (``ENV_LOOKAHEAD``) come
        from this chunk instead of the bank while ``env_win_active`` (env
        ``library_env_window``). ``env_window_refill`` (re)fills chosen envs'
        chunks from a new (clip, frame), ``env_window_advance`` refills the envs whose
        cursor got within the look-ahead of their chunk's end, so every read at or
        after the cursor is held. Reads arrive with one row per env, in env order,
        with the clips' true ranks (``_index`` maps them by position); other shapes
        read the bank. Values are the bank's, bit for bit; only chunk refills cross
        PCIe on a host-mapped bank.
        """
        if length < self.ENV_LOOKAHEAD + 2:
            raise ValueError(
                f"library_env_window needs at least {self.ENV_LOOKAHEAD + 2} frames, got {length}."
            )
        from imitationlab.envs.isaaclab.motion import MotionWindow

        window = self.env_window = MotionWindow(
            self.start,
            self.length,
            {"states": self.states},
            num_envs,
            length,
            self.ENV_LOOKAHEAD,
        )
        window.advance(torch.zeros_like(window.rank), window.base)

    def env_window_refill(self, mask: Tensor, rank: Tensor, frame: Tensor) -> None:
        self.env_window.advance(rank, frame, mask)

    def env_window_advance(self, rank: Tensor, frame: Tensor) -> None:
        self.env_window.advance(rank, frame)

    def env_window_activate(self, on: bool) -> None:
        if on and self.env_window is None:
            raise RuntimeError("env_window_activate: open the env window first.")
        self.env_win_active = bool(on)

    def bank_rows(self, index: Tensor) -> Tensor:
        """The bank row of an ``_index`` result (identity without a window)."""
        if self.win_active:
            return self.win_rows[index]
        if self.env_win_active and self._env_indexed:
            return self.env_window.rows[index]
        return index

    _env_indexed: bool = False  # the last ``_index`` call used the env chunk

    def _rows(self, index: Tensor) -> Tensor:
        if self.win_active:
            return self.win_states[index]
        if self.env_win_active and self._env_indexed:
            return self.env_window.fields["states"][index]
        return self.states[index]

    def _bank_index(self, rank: Tensor, frame: Tensor) -> tuple[Tensor, Tensor]:
        """``_index`` on the bank itself, whatever window is open."""
        while rank.ndim < frame.ndim:
            rank = rank.unsqueeze(-1)
        length = self.length[rank]
        return self.start[rank] + frame.clamp_min(0).minimum(length - 1), (
            frame >= 0
        ) & (frame < length)

    def _index(self, rank: Tensor, frame: Tensor) -> tuple[Tensor, Tensor]:
        while rank.ndim < frame.ndim:
            rank = rank.unsqueeze(-1)
        if self.win_active:
            self._env_indexed = False
            length = self.win_length[rank]
            return self.win_start[rank] + frame.clamp_min(0).minimum(length - 1), (
                frame >= 0
            ) & (frame < length)
        n = 0 if self.env_window is None else len(self.env_window.base)
        if self.env_win_active and rank.shape[0] == n and frame.shape[0] == n:
            # One row per env in env order: the chunk index ``slot * K + (frame -
            # base)``; a frame past the clip's end clamps to its last row, which the
            # chunk holds as the bank does (``env_window_refill`` gathered it clamped).
            self._env_indexed = True
            k = self.env_window.size
            slots = torch.arange(n, device=rank.device).view(
                n, *([1] * (rank.ndim - 1))
            )
            length = self.length[rank]
            held = frame.clamp_min(0).minimum(
                length - 1
            ) - self.env_window.base.view_as(slots)
            return slots * k + held.clamp(0, k - 1), (frame >= 0) & (frame < length)
        self._env_indexed = False
        return self._bank_index(rank, frame)

    def ref_state(self, rank: Tensor, frame: Tensor) -> Tensor:
        index, _ = self._index(rank, frame)
        return self._rows(index)

    state = ref_state

    def gather(
        self, rank: Tensor, frame: Tensor, *, bodies: tuple[str, ...] | None = None
    ) -> G1ReferenceFrames:
        """Read reference rows, optionally computing kinematics only for selected bodies."""
        index, valid = self._index(rank, frame)
        p, quat, v, w, q, qd = unpack(self._rows(index))
        rotation = quat_wxyz_to_matrix(quat)
        if self.body_table is None:
            bp, br, bv, bw = self.kin.forward_with_velocity(
                p, rotation, q, v, w, qd, self.body_names if bodies is None else bodies
            )
        else:
            rows = self.bank_rows(index)
            if bodies is None:
                bp, br, bv, bw = (part[rows] for part in self.body_table)
            else:
                indices = self.body_index(bodies)
                bp, br, bv, bw = (
                    part[rows[..., None], indices] for part in self.body_table
                )
        return G1ReferenceFrames(p, rotation, v, w, q, qd, bp, br, bv, bw, valid)

    def body_index(self, names: list[str] | tuple[str, ...]) -> Tensor:
        return torch.tensor(
            [self.body_names.index(name) for name in names], device=self.device
        )

    def frames_left(self, rank: Tensor, frame: Tensor) -> Tensor:
        while rank.ndim < frame.ndim:
            rank = rank.unsqueeze(-1)
        lengths = self.win_length if self.win_active else self.length
        return lengths[rank] - 1 - frame

    def goal(self, rank: Tensor, frame: Tensor, count: int = 10) -> Tensor:
        """73 features per future frame, in the current reference heading.

        ``frame`` is not negative. With a table, ``count`` must be the table's.
        """
        if self.goal_table is not None:
            if count * GOAL_FRAME_DIM != self.goal_table.shape[1]:
                raise ValueError(f"The goal table does not hold {count} frames.")
            return self.goal_table[self.bank_rows(self._index(rank, frame)[0])]
        future = frame.unsqueeze(-1) + torch.arange(1, count + 1, device=frame.device)
        current = self.ref_state(rank, frame)
        state = self.ref_state(rank, future)
        p, quat, v, w, q, qd = unpack(state)
        rotation = quat_wxyz_to_matrix(quat)
        current_rotation = quat_wxyz_to_matrix(current[..., 3:7])
        ht = heading(current_rotation).transpose(-1, -2).unsqueeze(-3)
        valid = (self.frames_left(rank, future) >= 0).unsqueeze(-1)
        feat = torch.cat(
            (
                rotate(ht, p - current[..., None, :3]),
                matrix_to_rot6d(ht @ rotation),
                torch.where(valid, rotate(rotation.transpose(-1, -2), v), 0.0),
                torch.where(valid, rotate(rotation.transpose(-1, -2), w), 0.0),
                q,
                torch.where(valid, qd * 0.1, 0.0),
            ),
            -1,
        )
        return feat.flatten(-2)


def gaussian_tracking(error_sq: Tensor, std: float, scale: float) -> Tensor:
    """Torch kernel shared by the native paired term and standalone models."""
    width = std * scale
    return torch.exp(-error_sq / (width * width))


def _identity(value: Tensor) -> Tensor:
    return value


@dataclass(frozen=True)
class G1Reward:
    """A stateless Torch callable with the resolved names of its error inputs."""

    compute: Callable[..., Tensor]
    inputs: dict[str, str]
    params: dict[str, float]
    weight: float


def _standalone_rewards(weights, stds, scale):
    """Offline models have no Isaac Lab config. Keep their original defaults."""
    penalties = {"action_rate": "action_change", "joint_limit": "joint_limit_excess"}
    return {
        name: G1Reward(
            gaussian_tracking,
            {"error_sq": f"{name}_error"},
            {"std": stds[name], "scale": scale},
            weight,
        )
        if name in stds
        else G1Reward(_identity, {"value": penalties[name]}, {}, weight)
        for name, weight in weights.items()
    }


class G1MDP:
    """Shared scalar reward/termination equations and noiseless feature views."""

    def __init__(
        self,
        library: G1ReferenceLibrary,
        default_q: Tensor,
        limits: Tensor | None = None,
        reward_kernel_scale: float = 1.0,
        reward_heading_velocity: bool = False,
        reward_weights: dict[str, float] | None = None,
        reward_stds: dict[str, float] | None = None,
        reward_terms: dict[str, G1Reward] | None = None,
        unsupported_rewards: tuple[str, ...] = (),
    ) -> None:
        self.library = library
        self.reward_kernel_scale = float(reward_kernel_scale)
        self.reward_heading_velocity = bool(reward_heading_velocity)
        self.reward_stds = dict(REWARD_STDS if reward_stds is None else reward_stds)
        if self.reward_stds.keys() != REWARD_STDS.keys():
            raise ValueError(f"Expected the widths of {sorted(REWARD_STDS)}.")
        self.unsupported_rewards = unsupported_rewards
        if reward_terms is None:
            weights = REWARD_WEIGHTS if reward_weights is None else reward_weights
            if weights.keys() != REWARD_WEIGHTS.keys():
                raise ValueError("Expected all eight G1 reward components.")
            reward_terms = _standalone_rewards(
                weights, self.reward_stds, self.reward_kernel_scale
            )
        elif reward_weights is not None:
            raise ValueError("Configured reward terms already specify their weights.")
        self.reward_terms = reward_terms
        # Keep disabled columns for diagnostics and checkpoint metadata.
        self.reward_weights = dict.fromkeys(REWARD_WEIGHTS, 0.0)
        self.reward_weights.update(
            {name: term.weight for name, term in reward_terms.items()}
        )
        self.kin = library.kin
        self.body_names = library.body_names
        self.default_q = default_q
        hard = (
            joint_limits(default_q.device, default_q.dtype)
            if limits is None
            else limits
        )
        middle, half = hard.mean(-1), (hard[:, 1] - hard[:, 0]) * 0.45
        self.soft_lo, self.soft_hi = middle - half, middle + half
        self.noise_width = default_q.new_tensor(OBS_NOISE_WIDTH)

    def proprio(
        self,
        state: Tensor,
        action: Tensor,
        context: Tensor,
        rank: Tensor,
        frame: Tensor,
        noise: bool = False,
        ref: G1ReferenceFrames | None = None,
    ) -> Tensor:
        _, quat, _, omega, q, qd = unpack(state)
        rotation = quat_wxyz_to_matrix(quat)
        ref_rotation = (
            ref.root_rot
            if ref is not None
            else quat_wxyz_to_matrix(self.library.ref_state(rank, frame)[..., 3:7])
        )
        obs = torch.cat(
            (
                q - self.default_q - context[..., 1:30],
                qd,
                rotate(rotation.transpose(-1, -2), omega),
                -rotation[..., 2, :],
                action,
                matrix_to_rot6d(rotation.transpose(-1, -2) @ ref_rotation),
            ),
            -1,
        )
        return obs + (2 * torch.rand_like(obs) - 1) * self.noise_width if noise else obs

    obs = proprio

    def body_states(self, state: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        p, quat, v, w, q, qd = unpack(state)
        return self.kin.forward_with_velocity(
            p, quat_wxyz_to_matrix(quat), q, v, w, qd, self.body_names
        )

    @staticmethod
    def heading_offset(rotation: Tensor, ref: G1ReferenceFrames) -> Tensor:
        """Yaw from the reference root to the robot root, (..., 1, 3, 3)."""
        return heading(rotation @ ref.root_rot.transpose(-1, -2)).unsqueeze(-3)

    @classmethod
    def reanchor(
        cls, p: Tensor, rotation: Tensor, ref: G1ReferenceFrames
    ) -> tuple[Tensor, Tensor]:
        """Reference body poses moved to the robot's root xy and heading.

        The reference root keeps its height, roll and pitch.
        """
        delta = cls.heading_offset(rotation, ref)
        origin = torch.cat((p[..., :2], ref.root_pos[..., 2:3]), -1)
        return (
            origin.unsqueeze(-2)
            + rotate(delta, ref.body_pos - ref.root_pos.unsqueeze(-2)),
            delta @ ref.body_rot,
        )

    def reward(
        self,
        state: Tensor,
        action: Tensor,
        previous_action: Tensor,
        rank: Tensor,
        frame: Tensor,
        body_state: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
        ref: G1ReferenceFrames | None = None,
        contact: tuple[float, Tensor, Tensor] | None = None,
        include_local_aux: bool = False,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compare physical state with explicit TARGET frame, return dt-scaled terms.

        The simulator supplies its measured body poses/link twists through
        ``body_state``; the differentiable model uses FK from physical state.
        ``contact`` (weight, foot body slots, reference contact at the target
        frame (..., feet)) adds the model-only foot-contact term
        (``mbrl.contact_reward``, ``g1_contact``) on the same FK body states.
        """
        if contact is not None and body_state is not None:
            raise ValueError(
                "The contact term belongs to the model's reward, not the simulator's."
            )
        ref = self.library.gather(rank, frame) if ref is None else ref
        bp, br, bv, bw = self.body_states(state) if body_state is None else body_state
        p, quat, _, _, q, _ = unpack(state)
        rotation = quat_wxyz_to_matrix(quat)
        target_pos, target_rot = self.reanchor(p, rotation, ref)
        target_lin_vel, target_ang_vel = ref.body_lin_vel, ref.body_ang_vel
        if self.reward_heading_velocity:
            # Velocity targets turn with the same heading offset as the pose
            # targets, so a yaw offset is scored once, by root_ori, and not
            # again by the two velocity terms (upstream SuperMimic 5fb9229 and
            # mjlab#1274).
            delta = self.heading_offset(rotation, ref)
            target_lin_vel = rotate(delta, target_lin_vel)
            target_ang_vel = rotate(delta, target_ang_vel)
        errors = {
            "body_pos_error": (target_pos - bp).square().sum(-1).mean(-1),
            "body_ori_error": rotation_error_sq(target_rot, br).mean(-1),
            "body_lin_vel_error": (target_lin_vel - bv).square().sum(-1).mean(-1),
            "body_ang_vel_error": (target_ang_vel - bw).square().sum(-1).mean(-1),
            "root_pos_error": (ref.root_pos - p).square().sum(-1),
            "root_ori_error": rotation_error_sq(ref.root_rot, rotation),
            "action_change": (action - previous_action).square().sum(-1),
            "joint_limit_excess": (
                torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)
            ).sum(-1),
        }
        if self.unsupported_rewards:
            raise ValueError(
                f"No differentiable G1 implementation for {self.unsupported_rewards}"
            )
        parts = {}
        for name, term in self.reward_terms.items():
            inputs = {argument: errors[key] for argument, key in term.inputs.items()}
            value = term.compute(**inputs, **term.params)
            if not isinstance(value, Tensor) or value.shape != state.shape[:-1]:
                raise ValueError(f"G1 reward {name} must return one scalar per state.")
            if (
                torch.is_grad_enabled()
                and not value.requires_grad
                and any(x.requires_grad for x in inputs.values())
            ):
                raise ValueError(
                    f"G1 reward {name} detached its differentiable inputs."
                )
            parts[name] = value * term.weight * CONTROL_DT
        for name in REWARD_WEIGHTS:
            if name not in parts:
                parts[name] = torch.zeros_like(errors["root_pos_error"])
        total = torch.stack(tuple(parts.values()), -1).sum(-1)
        if contact is not None:
            weight, feet, reference = contact
            parts["contact"] = (
                weight
                * contact_term(bp[..., feet, :], bv[..., feet, :], reference)
                * CONTROL_DT
            )
            total = total + parts["contact"]
        if include_local_aux:
            # Training auxiliary only: unrotated root-relative 14-body MPJPE proxy.
            disp = (bp - p.unsqueeze(-2)) - (ref.body_pos - ref.root_pos.unsqueeze(-2))
            local_sq = disp.square().sum(-1).mean(-1)
            parts["local_aux"] = -torch.log1p(local_sq / 0.06**2) * (0.98 * CONTROL_DT)
        return total, parts

    def termination(
        self,
        state: Tensor,
        rank: Tensor,
        frame: Tensor,
        hard: bool = False,
        ref: G1ReferenceFrames | None = None,
    ) -> Tensor:
        if ref is None:
            row = self.library.ref_state(rank, frame)
            height, rotation = row[..., 2], quat_wxyz_to_matrix(row[..., 3:7])
        else:
            height, rotation = ref.root_pos[..., 2], ref.root_rot
        ez = (height - state[..., 2]).abs()
        er = (
            rotation[..., 2, 2] - quat_wxyz_to_matrix(state[..., 3:7])[..., 2, 2]
        ).abs()
        if hard:
            return (ez > 0.25) | (er > 0.8)
        return 1 - (1 - torch.sigmoid((ez - 0.25) / 0.02)) * (
            1 - torch.sigmoid((er - 0.8) / 0.04)
        )

    @staticmethod
    def _tilt_rate(rotation: Tensor, omega: Tensor) -> Tensor:
        # With world angular velocity, dR[:, 2]/dt = omega x R[:, 2].
        return omega[..., 0] * rotation[..., 1, 2] - omega[..., 1] * rotation[..., 0, 2]

    def critic_features(
        self,
        state: Tensor,
        context: Tensor,
        rank: Tensor,
        frame: Tensor,
        *,
        failure: bool = False,
        feet: tuple[int, int] | None = None,
    ) -> Tensor:
        ref = self.library.gather(rank, frame)
        p, quat, v, w, q, _ = unpack(state)
        rotation = quat_wxyz_to_matrix(quat)
        bp, br = self.kin(p, rotation, q, self.body_names)
        target, _ = self.reanchor(p, rotation, ref)
        ht = heading(rotation).transpose(-1, -2)
        extra = ()
        if failure:
            # Reference minus state, matching termination before abs. Project
            # at constant error rate over five control steps (100 ms).
            z = ref.root_pos[..., 2] - p[..., 2]
            r = ref.root_rot[..., 2, 2] - rotation[..., 2, 2]
            dz = ref.root_lin_vel[..., 2] - v[..., 2]
            dr = self._tilt_rate(ref.root_rot, ref.root_ang_vel) - self._tilt_rate(
                rotation, w
            )
            dt = 5 * CONTROL_DT
            extra = (
                torch.stack(
                    (
                        z,
                        r,
                        z.abs(),
                        r.abs(),
                        dz,
                        dr,
                        0.25 - (z + dt * dz).abs(),
                        0.8 - (r + dt * dr).abs(),
                    ),
                    -1,
                ),
            )
        if feet is not None:
            # Lowest surface of the four 5 mm spheres per ankle-roll link.
            # Minimize analytically over +/- y at each heel and toe.
            heights = []
            for index in feet:
                x, y, z = br[..., index, 2, :].unbind(-1)
                heel = -0.05 * x - 0.025 * y.abs()
                toe = 0.12 * x - 0.03 * y.abs()
                heights.append(
                    bp[..., index, 2] - 0.005 - 0.03 * z + torch.minimum(heel, toe)
                )
            clearance = torch.stack(heights, -1)
            # Same height response as dynamics foot support, at the current pose.
            extra += (clearance, torch.sigmoid((0.003 - clearance) * 180.0))
        return torch.cat(
            (
                invariant_features(state),
                ref.joint_pos - q,
                rotate(ht.unsqueeze(-3), target - bp).flatten(-2),
                rotate(ht, ref.root_pos - p),
                matrix_to_rot6d(rotation.transpose(-1, -2) @ ref.root_rot),
                normalize_context(context),
                *extra,
            ),
            -1,
        )


def pack_reference_rows(
    library: G1ReferenceLibrary,
    rank: Tensor,
    frame: Tensor,
    *,
    field_order: tuple[str, ...],
    field_shapes: dict[str, tuple[int, ...]],
    out: Tensor,
) -> Tensor:
    """The reference arrays' runtime row (``qpos``, ``qvel``, ``body_pos_w``,
    ``body_quat_w``, ``body_lin_vel_w``, ``body_ang_vel_w`` in ``field_order``, packed
    as the data plane packs them) of frame ``frame`` of clip ``rank`` (both (N,)),
    derived from the library's 71-float rows: the root pose, velocities and joints are
    the row's, the tracked bodies come from the library's forward kinematics (the
    reward's reference bodies), their quaternions scalar-first as in the arrays.
    Written into ``out`` (N, width) in place and returned. Velocities are the
    library's central differences, not the dataset's own, so the row equals the
    arrays' only in ``qpos``.
    """
    index, _ = library._index(rank, frame)
    p, quat, v, w, q, qd = unpack(library._rows(index))
    if library.body_table is None:
        bp, br, bv, bw = library.kin.forward_with_velocity(
            p, quat_wxyz_to_matrix(quat), q, v, w, qd, library.body_names
        )
    else:
        rows = library.bank_rows(index)
        bp, br, bv, bw = (part[rows] for part in library.body_table)
    parts = {
        "qpos": torch.cat((p, quat, q), -1),
        "qvel": torch.cat((v, w, qd), -1),
        "body_pos_w": bp,
        "body_quat_w": mat_to_quat(br),
        "body_lin_vel_w": bv,
        "body_ang_vel_w": bw,
    }
    n = int(rank.shape[0])
    width = sum(math.prod(tuple(field_shapes[name])) for name in field_order)
    if tuple(out.shape) != (n, width):
        raise ValueError(
            f"pack_reference_rows: the layout has width {width} for {n} rows, out is {tuple(out.shape)}."
        )
    for name in field_order:
        shape = tuple(field_shapes[name])
        if tuple(parts[name].shape[1:]) != shape:
            raise ValueError(
                f"pack_reference_rows: {name} is {tuple(parts[name].shape[1:])}, the layout wants {shape}."
            )
    offset = 0
    for name in field_order:
        size = math.prod(tuple(field_shapes[name]))
        out[:, offset : offset + size].copy_(parts[name].reshape(n, size))
        offset += size
    return out
