"""Offline expert macro-transitions for ``imitation-g1-v1``, from data alone.

:class:`StandaloneG1MacroSampler` serves skill-encoder pretraining without an
environment or a physics scene. Joints are always in
``G1_ISAACLAB_JOINT_NAMES`` order, the order the frozen encoder reads at
tracking time. Quaternions are WXYZ.

A macro state is the concatenation of the configured terms for one frame. Poses
are expressed in an anchor frame taken from the window's current frame:

- ``expert_macro_anchor_mode=robot``: the anchor body's full pose.
- every other mode: its yaw frame at its x/y (``expert_macro_origin=xyz`` also
  takes its height). Offline data has no robot, so ``robot_pos_heading`` uses
  the reference's heading too. ``reference_heading`` fixes the origin to ``xyz``
  and the heading to ``forward``.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import torch
from tensordict import TensorDict
from torch import Tensor

from imitationlab.encoders.anchor_modes import canonical_anchor_mode
from imitationlab.envs.isaaclab.envs.reference_arrays import copy_to_device_parallel
from imitationlab.envs.isaaclab.task_model.g1_kinematics import (
    G1_ISAACLAB_JOINT_NAMES,
    matrix_to_rot6d,
    quat_wxyz_to_matrix,
)
from imitationlab.envs.isaaclab.task_model.g1_math import G1ReferenceLibrary
from imitationlab.envs.isaaclab.task_model.rotations import mat_to_quat
from imitationlab.envs.isaaclab.tasks.mdp2.g1.bank import (
    G1BankData,
    load_g1_bank_data,
)

__all__ = ["StandaloneG1MacroSampler", "supports_standalone_sampling"]

logger = logging.getLogger(__name__)

_JOINTS = len(G1_ISAACLAB_JOINT_NAMES)
_DEFAULT_TERMS = ("expert_motion", "expert_anchor_pos_b", "expert_anchor_ori_b")
_ROOT_VELOCITY_TERMS = ("expert_root_lin_vel_b", "expert_root_ang_vel_b")
_EE_TERMS = ("expert_ee_pos_b", "expert_ee_ori_b")
_KEYPOINT_TERMS = ("expert_keypoint_pos_b", "expert_keypoint_ori_b")


def supports_standalone_sampling(env_cfg: Any) -> bool:
    """Whether the config's data can be read without building an environment.

    A clip manifest or prebuilt reference arrays can. A Zarr cache or persisted
    replay (``cache_dir``, ``persist_dir``) and a custom trajectory selector
    cannot.
    """
    data = getattr(env_cfg, "data", None)
    if data is None:
        return False
    selection = env_cfg.command_interface.reference.selection
    if getattr(selection, "custom_fn", None) is not None:
        return False
    if data.reference_arrays_dir is not None:
        return data.manifest is None
    return (
        data.manifest is not None
        and data.cache_dir is None
        and data.persist_dir is None
    )


def _macro_terms(configured: Any) -> tuple[str, ...]:
    """``expert_macro_state_terms``; Hydra may deliver the list as a string."""
    if not configured:
        return _DEFAULT_TERMS
    if isinstance(configured, str):
        configured = [
            part.strip()
            for part in configured.strip().strip("[]").split(",")
            if part.strip()
        ]
    terms = tuple(str(name) for name in configured)
    known = {
        "expert_motion",
        "expert_motion_qpos",
        "expert_anchor_pos_b",
        "expert_anchor_ori_b",
        *_ROOT_VELOCITY_TERMS,
        *_EE_TERMS,
        *_KEYPOINT_TERMS,
    }
    unknown = [name for name in terms if name not in known]
    if not terms or unknown:
        raise ValueError(f"Unknown expert_macro_state_terms {unknown or terms}.")
    return terms


def _choice(name: str, value: Any, allowed: tuple[str, ...]) -> str:
    text = str(value).strip()
    if text not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {text!r}.")
    return text


def _heading_matrix(quat: Tensor, heading: str) -> Tensor:
    """Yaw-only rotation of ``quat`` (..., 4).

    ``twist`` is the quaternion's twist about z. ``forward`` is the yaw of the
    body x-axis projected onto the ground, as the explicit goal takes it.
    """
    w, x, y, z = quat.unbind(-1)
    zero = torch.zeros_like(w)
    if heading == "forward":
        yaw = torch.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))
        twist = torch.stack((torch.cos(yaw / 2), zero, zero, torch.sin(yaw / 2)), -1)
    else:
        twist = torch.stack((w, zero, zero, z), -1)
        norm = torch.linalg.vector_norm(twist, dim=-1, keepdim=True)
        twist = twist / norm.clamp(min=1e-9)
    return quat_wxyz_to_matrix(twist)


class StandaloneG1MacroSampler:
    """The offline half of the imitation interface, over a :class:`G1BankData`."""

    def __init__(
        self,
        env_cfg: Any,
        *,
        device: torch.device | str | None = None,
        bank: G1BankData | None = None,
    ) -> None:
        """Read the macro settings from ``env_cfg`` and load its data."""
        self.device = torch.device(env_cfg.sim.device if device is None else device)
        self.cfg = env_cfg
        if bank is None:
            data = env_cfg.data
            arrays = data.reference_arrays_dir
            bank = load_g1_bank_data(
                manifest=None if arrays is not None else data.manifest,
                reference_arrays_dir=arrays,
                clips=data.clips,
                takes=data.takes,
                persist_id=data.persist_id if arrays is not None else None,
            )
        self.bank = bank
        self._lengths = bank.lengths.to(self.device)
        self._starts = bank.starts.to(self.device)

        reference = env_cfg.command_interface.reference
        self._anchor = str(reference.anchor_body_name).strip()
        self._ee_bodies = tuple(str(n) for n in reference.ee_body_names)
        self._keypoint_bodies = tuple(str(n) for n in reference.keypoint_body_names)

        self._terms = _macro_terms(getattr(env_cfg, "expert_macro_state_terms", None))
        self._stride = int(getattr(env_cfg, "expert_macro_frame_stride", 1))
        if self._stride < 1:
            raise ValueError("expert_macro_frame_stride must be >= 1.")
        self._mode = canonical_anchor_mode(
            getattr(env_cfg, "expert_macro_anchor_mode", "robot")
        )
        if self._mode == "reference_heading":
            self._origin, self._heading = "xyz", "forward"
        else:
            self._origin = _choice(
                "expert_macro_origin",
                getattr(env_cfg, "expert_macro_origin", "xy"),
                ("xy", "xyz"),
            )
            self._heading = _choice(
                "expert_macro_heading",
                getattr(env_cfg, "expert_macro_heading", "twist"),
                ("twist", "forward"),
            )
        # The explicit goal's conventions are defined on the library's rows
        # (pelvis anchor, central-difference velocities).
        self._from_library = self._heading == "forward" or bool(
            set(self._terms) & set(_ROOT_VELOCITY_TERMS)
        )
        if self._from_library:
            if self._anchor != "pelvis":
                raise ValueError("The reference library's rows anchor at the pelvis.")
            if set(self._terms) & {*_EE_TERMS, *_KEYPOINT_TERMS}:
                raise ValueError(
                    "End-effector and keypoint terms are not available with the "
                    "forward heading or root velocity terms."
                )

        # The anchor first, then the bodies of the selected terms.
        names = [self._anchor]
        if set(self._terms) & set(_EE_TERMS):
            names += self._ee_bodies
        if set(self._terms) & set(_KEYPOINT_TERMS):
            names += self._keypoint_bodies
        self._body_names = tuple(dict.fromkeys(names))
        # NPZ body columns without names follow the config's dataset order.
        self._bank_body_names = bank.body_names
        if bank.body_pos_w is not None and not bank.body_names:
            self._bank_body_names = tuple(env_cfg.reference_body_names)

        self._library: G1ReferenceLibrary | None = None
        self._split_cache: dict[tuple[str, float, int], Tensor] = {}
        if self.device.type == "cuda":
            data = env_cfg.data
            cache = getattr(data, "macro_cache_device", None) or data.storage_device
            if torch.device(str(cache)).type == "cuda":
                self._move_rows_to_device()

    # -- data -------------------------------------------------------------------

    def _stored_body_columns(self) -> list[int] | None:
        """Columns of the selected bodies in the bank, or ``None`` if not stored."""
        if self.bank.body_pos_w is None or not set(self._body_names) <= set(
            self._bank_body_names
        ):
            return None
        return [self._bank_body_names.index(n) for n in self._body_names]

    def _move_rows_to_device(self) -> None:
        """Hold the rows windows read on the device; otherwise they stay on the host."""
        bank = self.bank

        def move(source: Any, columns: list[int] | None = None) -> Tensor:
            return copy_to_device_parallel(
                source,
                device=self.device,
                transform=None if columns is None else lambda x: x[:, columns],
            )

        columns = self._stored_body_columns()
        stored = columns is not None
        needs_qvel = "expert_motion" in self._terms and bank.qvel is not None
        self.bank = replace(
            bank,
            qpos=move(bank.qpos),
            qvel=move(bank.qvel) if needs_qvel else None,
            body_pos_w=move(bank.body_pos_w, columns) if stored else None,
            body_quat_w=move(bank.body_quat_w, columns) if stored else None,
            body_names=self._body_names if stored else (),
        )
        self._bank_body_names = self._body_names if stored else ()

    @property
    def library(self) -> G1ReferenceLibrary:
        """The bank's 71-D rows and FK, built on first use."""
        if self._library is None:
            cfg = self.cfg
            self._library = G1ReferenceLibrary.from_qpos(
                self.bank.qpos,
                self.bank.lengths,
                device=self.device,
                host_mapped=bool(getattr(cfg, "library_host_mapped", False)),
                managed=bool(getattr(cfg, "library_managed", False)),
                host_shared=bool(getattr(cfg, "library_host_shared", False)),
                shared_file=str(getattr(cfg, "library_shared_file", None) or ""),
            )
        return self._library

    def _rows(self, source: Any, indices: Tensor) -> Tensor:
        return source[indices.to(source.device)].to(self.device, torch.float32)

    def _body_poses(self, indices: Tensor, qpos: Tensor) -> tuple[Tensor, Tensor]:
        """World positions and rotation matrices of the selected bodies."""
        columns = self._stored_body_columns()
        if columns is not None:
            index = torch.tensor(columns, device=self.device)
            pos = self._rows(self.bank.body_pos_w, indices).index_select(2, index)
            quat = self._rows(self.bank.body_quat_w, indices).index_select(2, index)
            return pos, quat_wxyz_to_matrix(quat)
        if self._body_names == ("pelvis",):
            return qpos[..., None, :3], quat_wxyz_to_matrix(qpos[..., None, 3:7])
        # No stored states for these bodies: forward kinematics of the qpos.
        flat = qpos.reshape(-1, qpos.shape[-1])
        pos, rot = self.library.kin(
            flat[:, :3],
            quat_wxyz_to_matrix(flat[:, 3:7]),
            flat[:, 7:],
            self._body_names,
        )
        shape = (*qpos.shape[:-1], len(self._body_names))
        return pos.reshape(*shape, 3), rot.reshape(*shape, 3, 3)

    def _window_indices(
        self, ranks: Tensor, local_steps: Tensor, past: int, future: int
    ) -> Tensor:
        """Bank rows (B, past + 1 + future), clamped to each clip."""
        offsets = torch.arange(-past, future + 1, device=self.device) * self._stride
        steps = local_steps.unsqueeze(1) + offsets.unsqueeze(0)
        last = (self._lengths.index_select(0, ranks) - 1).unsqueeze(1)
        steps = torch.minimum(steps.clamp(min=0), last)
        return self._starts.index_select(0, ranks).unsqueeze(1) + steps

    # -- macro states ---------------------------------------------------------

    def _macro_sequence(self, indices: Tensor, current: int) -> Tensor:
        """Macro states (B, T, D) of the rows ``indices``, anchored at ``current``."""
        batch, steps = indices.shape
        values: dict[str, Tensor] = {}
        if self._from_library:
            rows = self._rows(self.library.states, indices)
            joint_pos, joint_vel = rows[..., 13:42], rows[..., 42:71]
            anchor_pos = rows[..., :3]
            anchor_rot = quat_wxyz_to_matrix(rows[..., 3:7])
            anchor_quat = rows[:, current, 3:7]
            # Each frame's root velocity in that frame's own body frame.
            for name, velocity in zip(
                _ROOT_VELOCITY_TERMS, (rows[..., 7:10], rows[..., 10:13]), strict=True
            ):
                values[name] = (anchor_rot.mT @ velocity[..., None]).squeeze(-1)
        else:
            qpos = self._rows(self.bank.qpos, indices)
            joint_pos = qpos[..., 7:]
            joint_vel = None
            if "expert_motion" in self._terms:
                if self.bank.qvel is None:
                    raise KeyError(
                        f"{self.bank.source_path} has no qvel, which the macro term "
                        "'expert_motion' needs."
                    )
                joint_vel = self._rows(self.bank.qvel, indices)[..., 6:]
            body_pos, body_rot = self._body_poses(indices, qpos)
            anchor_pos, anchor_rot = body_pos[:, :, 0], body_rot[:, :, 0]

        origin = anchor_pos[:, current]
        if self._mode == "robot":
            frame = anchor_rot[:, current]
        else:
            if not self._from_library:
                anchor_quat = self._anchor_quat(indices[:, current])
            frame = _heading_matrix(anchor_quat, self._heading)
            if self._origin == "xy":
                origin = torch.cat((origin[:, :2], torch.zeros_like(origin[:, 2:])), -1)
        inverse = frame.mT[:, None, None]

        def positions(pos: Tensor) -> Tensor:
            """(B, T, N, 3) world -> anchor frame."""
            offset = pos - origin[:, None, None]
            return (inverse @ offset[..., None]).squeeze(-1)

        def rotations(rot: Tensor) -> Tensor:
            """(B, T, N, 3, 3) world -> anchor frame, as 6-D."""
            return matrix_to_rot6d(inverse @ rot)

        values["expert_motion_qpos"] = joint_pos
        if joint_vel is not None:
            values["expert_motion"] = torch.cat((joint_pos, joint_vel), -1)
        values["expert_anchor_pos_b"] = positions(anchor_pos[:, :, None])
        values["expert_anchor_ori_b"] = rotations(anchor_rot[:, :, None])
        for terms, names in (
            (_EE_TERMS, self._ee_bodies),
            (_KEYPOINT_TERMS, self._keypoint_bodies),
        ):
            if set(self._terms) & set(terms):
                columns = [self._body_names.index(n) for n in names]
                values[terms[0]] = positions(body_pos[:, :, columns])
                values[terms[1]] = rotations(body_rot[:, :, columns])
        return torch.cat(
            [values[term].reshape(batch, steps, -1) for term in self._terms], -1
        )

    def _anchor_quat(self, indices: Tensor) -> Tensor:
        """WXYZ world quaternion (B, 4) of the anchor body at rows ``indices``."""
        columns = self._stored_body_columns()
        if columns is not None:
            return self._rows(self.bank.body_quat_w, indices)[:, columns[0]]
        qpos = self._rows(self.bank.qpos, indices)
        if self._anchor == "pelvis":
            return qpos[:, 3:7]
        _, rot = self._body_poses(indices[:, None], qpos[:, None])
        return mat_to_quat(rot[:, 0, 0])

    # -- splits -----------------------------------------------------------------

    def _split_ranks(self, split: str | None, fraction: float, seed: int) -> Tensor:
        """Clip ranks of ``all``, ``train`` or ``eval``, fixed by ``seed``."""
        name = "all" if split is None else str(split).strip().lower() or "all"
        ranks = torch.arange(len(self.bank.motion_names), device=self.device)
        if name == "all":
            return ranks
        if name not in {"train", "eval"}:
            raise ValueError(
                f"Expert macro split must be 'all', 'train' or 'eval', got {split!r}."
            )
        fraction = float(fraction)
        if not 0.0 < fraction < 1.0:
            raise ValueError(f"eval_fraction must be in (0, 1), got {fraction!r}.")
        count = len(ranks)
        if count < 2:
            logger.warning("One trajectory only; the %s split uses it.", name)
            return ranks
        key = (name, fraction, int(seed))
        if key not in self._split_cache:
            generator = torch.Generator().manual_seed(int(seed))
            order = torch.randperm(count, generator=generator)
            held_out = min(max(1, round(count * fraction)), count - 1)
            chosen = order[:held_out] if name == "eval" else order[held_out:]
            self._split_cache[key] = chosen.sort().values.to(self.device)
        return self._split_cache[key]

    def _explicit_ranks(self, trajectory_ranks: Sequence[int] | Tensor) -> Tensor:
        ranks = torch.as_tensor(
            trajectory_ranks, device=self.device, dtype=torch.long
        ).reshape(-1)
        count = len(self.bank.motion_names)
        if ranks.numel() == 0:
            raise ValueError("trajectory_ranks must select at least one rank.")
        if bool(((ranks < 0) | (ranks >= count)).any()):
            raise ValueError(f"trajectory_ranks out of range [0, {count - 1}].")
        return ranks

    # -- the interface the offline trainer calls ---------------------------------

    def sample_expert_macro_transition_batch(
        self,
        batch_size: int,
        horizon_steps: int,
        split: str | None = None,
        eval_fraction: float = 0.1,
        split_seed: int = 0,
        trajectory_ranks: Sequence[int] | Tensor | None = None,
        state_history_steps: int = 0,
    ) -> TensorDict:
        """Uniform clip, then uniform frame.

        ``batch["hl"]`` holds ``state`` (B, D), ``future_window`` (B, H, D),
        ``target`` (B, D), ``traj_rank``, ``local_step`` and, with history,
        ``state_history`` (B, history + 1, D). ``trajectory_ranks`` overrides
        ``split``.
        """
        batch_size, horizon_steps = int(batch_size), int(horizon_steps)
        history = int(state_history_steps)
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0.")
        if horizon_steps <= 0:
            raise ValueError("horizon_steps must be > 0.")
        if history < 0:
            raise ValueError("state_history_steps must be >= 0.")
        ranks = (
            self._split_ranks(split, eval_fraction, split_seed)
            if trajectory_ranks is None
            else self._explicit_ranks(trajectory_ranks)
        )
        choice = torch.randint(0, ranks.numel(), (batch_size,), device=self.device)
        traj_rank = ranks.index_select(0, choice)
        lengths = self._lengths.index_select(0, traj_rank)
        local_step = torch.floor(
            torch.rand(batch_size, device=self.device) * lengths.float()
        ).long()
        indices = self._window_indices(traj_rank, local_step, history, horizon_steps)
        sequence = self._macro_sequence(indices, history)
        hl = {
            "state": sequence[:, history].contiguous(),
            "future_window": sequence[:, history + 1 :].contiguous(),
            "target": sequence[:, -1].contiguous(),
            "traj_rank": traj_rank,
            "local_step": local_step,
        }
        if history > 0:
            hl["state_history"] = sequence[:, : history + 1].contiguous()
        hl = TensorDict(hl, batch_size=[batch_size], device=self.device)
        return TensorDict({"hl": hl}, batch_size=[batch_size], device=self.device)

    def expert_macro_feature_slices(
        self, horizon_steps: int
    ) -> dict[str, tuple[int, int]]:
        """[start, end) of every term inside one macro state."""
        if int(horizon_steps) <= 0:
            raise ValueError("horizon_steps must be > 0.")
        ee, keypoints = len(self._ee_bodies), len(self._keypoint_bodies)
        widths = {
            "expert_motion": 2 * _JOINTS,
            "expert_motion_qpos": _JOINTS,
            "expert_anchor_pos_b": 3,
            "expert_anchor_ori_b": 6,
            "expert_root_lin_vel_b": 3,
            "expert_root_ang_vel_b": 3,
            "expert_ee_pos_b": 3 * ee,
            "expert_ee_ori_b": 6 * ee,
            "expert_keypoint_pos_b": 3 * keypoints,
            "expert_keypoint_ori_b": 6 * keypoints,
        }
        slices, start = {}, 0
        for term in self._terms:
            slices[term] = (start, start + widths[term])
            start += widths[term]
        return slices

    def expert_trajectory_motion_names(self) -> list[str]:
        return list(self.bank.motion_names)

    def expert_macro_frame_stride(self) -> int:
        return self._stride

    def expert_macro_anchor_mode(self) -> str:
        return self._mode

    def close(self) -> None:
        self._library = None
