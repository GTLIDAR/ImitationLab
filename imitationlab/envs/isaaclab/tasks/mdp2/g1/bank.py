"""Multi-clip G1 reference banks, loaded from data alone (no simulator).

Two inputs give the same :class:`G1BankData`: a clip manifest of NPZ files, or a
prebuilt reference-array directory. Manifest clips are read with the clip loader
that builds the training cache, so frame ranges, joint order, quaternion
normalization, derived velocities and trajectory order match the cache path. As
there, the last frame of every trajectory is dropped (a trajectory holds ``T - 1``
transitions).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor

from imitationlab.data_tools.lafan1.loader import Lafan1CsvLoader
from imitationlab.data_tools.reference_arrays.schema import SIDECAR_NAME
from imitationlab.envs.isaaclab.envs.reference_arrays import ReferenceArrayStore
from imitationlab.envs.isaaclab.task_model.g1_kinematics import (
    G1_ISAACLAB_JOINT_NAMES,
)
from imitationlab.envs.isaaclab.task_model.g1_math import G1ReferenceLibrary
from imitationlab.paths import recipes_root

__all__ = [
    "G1BankData",
    "LoadedG1Bank",
    "load_g1_bank_data",
    "load_g1_reference_library",
    "resolve_excluded_ranks",
]

_CONTROL_FPS = 50.0
_QUAT_NORM_TOLERANCE = 1.0e-2
# imitationlab/envs/isaaclab/tasks/mdp2/g1/bank.py -> repository root.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[6]

SourceKind = Literal["manifest", "reference_arrays"]


@dataclass(frozen=True)
class G1BankData:
    """Contiguous 50 Hz G1 rows; clip ``r`` is ``[starts[r], starts[r] + lengths[r])``.

    ``qpos`` is (rows, 36): position, WXYZ quaternion, joints in
    ``G1_ISAACLAB_JOINT_NAMES`` order. Body arrays are (rows, bodies, 3 or 4) in
    ``body_names`` order with WXYZ quaternions, or ``None`` when the source has
    no body states. Packed sources stay memory mapped.
    """

    qpos: Any
    qvel: Any | None
    body_pos_w: Any | None
    body_quat_w: Any | None
    body_names: tuple[str, ...]
    lengths: Tensor
    starts: Tensor
    motion_names: tuple[str, ...]
    persist_id: str | None
    source_kind: SourceKind
    source_path: str
    store: ReferenceArrayStore | None = None

    @property
    def num_rows(self) -> int:
        return int(self.lengths.sum())


@dataclass(frozen=True)
class LoadedG1Bank:
    library: G1ReferenceLibrary
    motion_names: tuple[str, ...]
    persist_id: str | None
    source_kind: SourceKind
    source_path: str
    store: ReferenceArrayStore | None = None


class _RowView:
    """``source[rows]`` without materializing it (a clip subset of a mapped array)."""

    def __init__(self, source: Tensor, rows: Tensor) -> None:
        self.source = source
        self.rows = rows
        self.device = source.device
        self.dtype = source.dtype
        self.shape = (len(rows), *source.shape[1:])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: Any) -> Tensor:
        return self.source[self.rows[index]]


class _ClipReader(Lafan1CsvLoader):
    """The clip loader's per-file conversion, without its eager Zarr pass."""

    def _get_trajectories(self, *args: Any, **kwargs: Any) -> tuple[list, dict]:
        return [], {}

    def _discover_metadata(self) -> None:
        return None


def load_g1_bank_data(
    *,
    manifest: str | Path | None = None,
    reference_arrays_dir: str | Path | None = None,
    clips: Sequence[str] | None = None,
    takes: Sequence[str] | None = None,
    persist_id: str | None = None,
) -> G1BankData:
    """Read one of ``manifest`` or ``reference_arrays_dir``.

    ``clips`` selects motions by name and sets their rank order. ``takes`` selects
    trajectories (``trajectory_0``, ...) inside them. ``persist_id``, for packed
    arrays, must match the identity recorded in the directory.
    """
    if (manifest is None) == (reference_arrays_dir is None):
        raise ValueError("Give exactly one of manifest or reference_arrays_dir.")
    if clips is not None and len(clips) == 0:
        raise ValueError("clips must name at least one motion, or be None.")
    if manifest is not None:
        return _load_manifest(manifest, clips, takes, persist_id)
    return _load_arrays(reference_arrays_dir, clips, takes, persist_id)


def _read_manifest(manifest: str | Path) -> tuple[Path, list[dict[str, Any]]]:
    """Manifest entries with absolute paths; relative ones are beside the manifest."""
    manifest_file = Path(manifest).expanduser().resolve()
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Clip manifest not found: {manifest_file}")
    payload = json.loads(manifest_file.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        listed = payload.get("dataset", {}).get("trajectories", {}).get("lafan1_csv")
        if listed is None:
            listed = payload.get("lafan1_csv", payload.get("motions", payload))
    else:
        listed = payload
    if not isinstance(listed, list) or not listed:
        raise ValueError(
            "Manifest must define a non-empty `dataset.trajectories.lafan1_csv` "
            f"list: {manifest_file}"
        )
    entries = []
    for index, entry in enumerate(listed):
        source = entry.get("path") or entry.get("file")
        if source is None or "input_fps" not in entry:
            raise ValueError(
                f"Manifest entry #{index} must include `path` and `input_fps`."
            )
        path = (manifest_file.parent / Path(str(source)).expanduser()).resolve()
        normalized = {
            "name": str(entry.get("name") or path.stem),
            "path": str(path),
            "input_fps": float(entry["input_fps"]),
        }
        if "frame_range" in entry:
            normalized["frame_range"] = entry["frame_range"]
        entries.append(normalized)
    return manifest_file, entries


def _validate_clip_file(path: Path, input_fps: float) -> None:
    """Refuse what the loader would silently resample or renormalize."""
    if path.suffix.lower() != ".npz":
        raise ValueError(f"G1 reference clips must be NPZ files, got {path}.")
    if not path.is_file():
        raise FileNotFoundError(f"Motion clip is missing: {path}.")
    with np.load(path, allow_pickle=False) as data:
        fps = float(np.asarray(data["fps"]).reshape(-1)[0]) if "fps" in data else None
        if abs(input_fps - _CONTROL_FPS) > 1e-6 or (
            fps is not None and abs(fps - _CONTROL_FPS) > 1e-6
        ):
            raise ValueError(
                f"{path}: G1 references must be 50 Hz (manifest input_fps="
                f"{input_fps}, file fps={fps})."
            )
        if "qpos" in data:
            qpos = data["qpos"]
            if qpos.ndim != 2 or qpos.shape[1] != 7 + len(G1_ISAACLAB_JOINT_NAMES):
                raise ValueError(f"{path}: invalid G1 qpos shape {qpos.shape}.")
            quat, values = qpos[:, 3:7], (qpos,)
        else:
            if "joint_pos" not in data:
                raise ValueError(f"{path}: needs 'qpos' or 'joint_pos'.")
            if "root_pos" in data and "root_quat" in data:
                pos, quat = data["root_pos"], data["root_quat"]
            elif "body_pos_w" in data and "body_quat_w" in data:
                pos, quat = data["body_pos_w"], data["body_quat_w"]
                pos = pos[:, 0] if pos.ndim == 3 else pos
                quat = quat[:, 0] if quat.ndim == 3 else quat
            else:
                raise ValueError(f"{path}: has no root pose.")
            values = (pos, quat, data["joint_pos"])
        if not all(np.isfinite(value).all() for value in values):
            raise ValueError(f"{path}: non-finite reference pose.")
        if (np.abs(np.linalg.norm(quat, axis=-1) - 1) > _QUAT_NORM_TOLERANCE).any():
            raise ValueError(f"{path}: root quaternions are not unit length.")
        if "joint_names" in data:
            names = [str(name) for name in data["joint_names"].tolist()]
            if sorted(names) != sorted(G1_ISAACLAB_JOINT_NAMES):
                raise ValueError(
                    f"{path}: joint_names must contain every G1 joint exactly once."
                )


def _load_manifest(
    manifest: str | Path,
    clips: Sequence[str] | None,
    takes: Sequence[str] | None,
    persist_id: str | None,
) -> G1BankData:
    manifest_file, entries = _read_manifest(manifest)
    for entry in entries:
        _validate_clip_file(Path(entry["path"]), float(entry["input_fps"]))
    loader_kwargs = {
        "dataset_name": "lafan1",
        "control_freq": _CONTROL_FPS,
        "sim": {"dt": 1.0 / _CONTROL_FPS},
        "decimation": 1,
        "joint_names": list(G1_ISAACLAB_JOINT_NAMES),
        "canonical_joint_names": list(G1_ISAACLAB_JOINT_NAMES),
    }

    # One reader per entry: joint and body order are properties of each file.
    grouped: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        kwargs = dict(loader_kwargs)
        kwargs["dataset"] = {"trajectories": {"lafan1_csv": [entry]}}
        reader = _ClipReader(kwargs)
        (source,) = reader.motion_sources
        trajectory, _, _ = reader._load_motion(source)
        reader._infer_or_validate_names(trajectory)
        trajectory = reader._canonicalize_joint_order(trajectory)
        trajectory["_body_names"] = tuple(reader._body_names or ())
        grouped.setdefault(source.motion_name, []).append(trajectory)

    selected = list(grouped) if clips is None else [str(name) for name in clips]
    missing = [name for name in selected if name not in grouped]
    if missing:
        raise ValueError(f"{manifest_file} does not declare clips {missing}.")

    names: list[str] = []
    rows: list[dict[str, Any]] = []
    for name in selected:
        available = {f"trajectory_{i}": t for i, t in enumerate(grouped[name])}
        for take in list(available) if takes is None else takes:
            if take not in available:
                raise ValueError(f"Motion {name!r} has no take {take!r}.")
            names.append(name)
            rows.append(available[take])

    lengths = [len(row["qpos"]) - 1 for row in rows]
    if min(lengths) < 2:
        raise ValueError("Every G1 reference clip needs at least three frames.")

    def joined(key: str) -> Tensor:
        return torch.from_numpy(
            np.concatenate([np.asarray(row[key][:-1], np.float32) for row in rows])
        )

    # Body states are kept only when every clip has them with one column order.
    body_names = rows[0]["_body_names"]
    has_bodies = all(
        "body_pos_w" in row and "body_quat_w" in row for row in rows
    ) and all(row["_body_names"] == body_names for row in rows)
    length_tensor = torch.tensor(lengths, dtype=torch.long)
    return G1BankData(
        qpos=joined("qpos"),
        qvel=joined("qvel"),
        body_pos_w=joined("body_pos_w") if has_bodies else None,
        body_quat_w=joined("body_quat_w") if has_bodies else None,
        body_names=body_names if has_bodies else (),
        lengths=length_tensor,
        starts=length_tensor.cumsum(0) - length_tensor,
        motion_names=tuple(names),
        persist_id=persist_id,
        source_kind="manifest",
        source_path=str(manifest_file),
    )


def _load_arrays(
    directory: str | Path,
    clips: Sequence[str] | None,
    takes: Sequence[str] | None,
    persist_id: str | None,
) -> G1BankData:
    directory = Path(directory).expanduser().resolve()
    sidecar_path = directory / SIDECAR_NAME
    if not sidecar_path.is_file():
        raise FileNotFoundError(f"No {SIDECAR_NAME} in {directory}.")
    key = json.loads(sidecar_path.read_text(encoding="utf-8"))["key"]
    # ``open`` checks a consumer's body set; this consumer takes the stored one.
    store = ReferenceArrayStore.open(
        directory,
        body_names=[str(name) for name in key.get("body_names", [])],
        anchor_body=key.get("anchor_body") or "pelvis",
        persist_id=persist_id,
    )
    if store.joint_names and tuple(store.joint_names) != G1_ISAACLAB_JOINT_NAMES:
        raise ValueError("The qpos joint order must be G1_ISAACLAB_JOINT_NAMES.")

    traj_info = store.traj_info()
    spans = list(
        zip(
            traj_info["ordered_traj_list"],
            traj_info["start_index"],
            traj_info["end_index"],
            strict=True,
        )
    )
    if clips is not None:
        by_motion: dict[str, list] = {}
        for span in spans:
            by_motion.setdefault(str(span[0][1]), []).append(span)
        missing = [name for name in clips if name not in by_motion]
        if missing:
            raise ValueError(f"{directory} does not hold clips {missing}.")
        spans = [span for name in clips for span in by_motion[name]]
    if takes is not None:
        spans = [span for span in spans if str(span[0][2]) in set(takes)]
        if not spans:
            raise ValueError(f"{directory} holds none of the takes {list(takes)}.")

    starts = torch.tensor([int(start) for _, start, _ in spans], dtype=torch.long)
    lengths = torch.tensor(
        [int(end) - int(start) for _, start, end in spans], dtype=torch.long
    )
    if int(lengths.min()) < 2:
        raise ValueError("Every G1 reference clip needs at least two rows.")
    packed_starts = lengths.cumsum(0) - lengths
    total = int(lengths.sum())
    rows = None
    if not torch.equal(starts, packed_starts):
        rows = torch.arange(total) + (starts - packed_starts).repeat_interleave(lengths)

    def view(name: str) -> Any | None:
        if name not in store.available_arrays:
            return None
        array = store.array(name)
        return array[:total] if rows is None else _RowView(array, rows)

    qpos = view("qpos")
    if qpos is None or qpos.shape[1] != 7 + len(G1_ISAACLAB_JOINT_NAMES):
        raise ValueError(f"{directory} does not hold 36-wide G1 qpos.")
    source = key.get("source")
    return G1BankData(
        qpos=qpos,
        qvel=view("qvel"),
        body_pos_w=view("body_pos_w"),
        body_quat_w=view("body_quat_w"),
        body_names=tuple(store.body_names),
        lengths=lengths,
        starts=packed_starts,
        motion_names=tuple(str(entry[1]) for entry, _, _ in spans),
        persist_id=source.get("persist_id") if isinstance(source, dict) else None,
        source_kind="reference_arrays",
        source_path=str(directory),
        store=store,
    )


def load_g1_reference_library(
    *,
    manifest: str | Path | None = None,
    reference_arrays_dir: str | Path | None = None,
    clips: Sequence[str] | None = None,
    takes: Sequence[str] | None = None,
    persist_id: str | None = None,
    device: torch.device | str = "cpu",
    num_envs: int | None = None,
    library_host_mapped: bool = False,
    library_managed: bool = False,
    library_host_shared: bool = False,
    library_shared_file: str = "",
    library_env_window: int = 0,
) -> LoadedG1Bank:
    """Load a bank and build its ``G1ReferenceLibrary``.

    The ``library_*`` options are the environment fields of the same names.
    """
    env_window = int(library_env_window or 0)
    if env_window and not num_envs:
        raise ValueError("library_env_window needs num_envs.")
    data = load_g1_bank_data(
        manifest=manifest,
        reference_arrays_dir=reference_arrays_dir,
        clips=clips,
        takes=takes,
        persist_id=persist_id,
    )
    library = G1ReferenceLibrary.from_qpos(
        data.qpos,
        data.lengths,
        device=device,
        host_mapped=library_host_mapped,
        managed=library_managed,
        host_shared=library_host_shared,
        shared_file=library_shared_file,
    )
    if env_window:
        library.env_window_open(int(num_envs), env_window)
    return LoadedG1Bank(
        library=library,
        motion_names=data.motion_names,
        persist_id=data.persist_id,
        source_kind=data.source_kind,
        source_path=data.source_path,
        store=data.store,
    )


def resolve_excluded_ranks(
    motion_names: Sequence[str], exclude_names_file: str | Path
) -> list[int]:
    """Ranks named by ``reset_exclude_names_file``.

    One name per line, ``#`` starts a comment; a relative path is taken from the
    repository root, falling back to installed recipe data files for
    ``experiments/recipes/...`` paths and finally the current working directory.
    An empty setting excludes nothing.
    """
    if not str(exclude_names_file):
        return []
    path = Path(exclude_names_file)
    if not path.is_absolute():
        candidate = _REPOSITORY_ROOT / path
        if candidate.is_file():
            path = candidate
        elif path.parts[:2] == ("experiments", "recipes"):
            try:
                installed = recipes_root().joinpath(*path.parts[2:])
            except FileNotFoundError:
                path = candidate
            else:
                path = installed if installed.is_file() else candidate
        elif not path.is_file():
            path = candidate
    names = [line.split("#")[0].strip() for line in path.read_text().splitlines()]
    rank_of = {name: rank for rank, name in enumerate(motion_names)}
    missing = [name for name in names if name and name not in rank_of]
    if missing:
        raise ValueError(
            f"{path}: {len(missing)} names are not in the bank, e.g. {missing[:3]}."
        )
    return sorted({rank_of[name] for name in names if name})
