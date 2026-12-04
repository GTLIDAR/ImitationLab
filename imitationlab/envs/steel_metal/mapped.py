"""Reference rows and tables in files that the GPU reads in place.

An Apple GPU addresses host memory, so a read-only file mapping can back a Metal
buffer, and PyTorch gathers from that buffer as from any MPS tensor. The rows then
sit in the file cache instead of process memory: the system can drop them and read
them again, and every process that maps a file shares its pages.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import fcntl
import hashlib
import json
import math
import mmap
import os
import tempfile
import weakref
from collections.abc import Callable, Iterable, Sequence
from contextlib import ExitStack, suppress
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from imitationlab.envs.isaaclab.task_model.g1_kinematics import (
    G1_ISAACLAB_JOINT_NAMES,
    G1_TRACKED_BODY_NAMES,
    G1_URDF_PATH,
)
from imitationlab.envs.isaaclab.task_model.g1_math import (
    CONTROL_DT,
    GOAL_FRAME_DIM,
    TABLE_CHUNK,
    G1ReferenceLibrary,
)
from imitationlab.envs.steel_metal.kinematics import MetalG1Kinematics

_STORAGE_MODE_SHARED = 0


@lru_cache(maxsize=1)
def _metal():
    """The call that wraps host pages in a buffer of the system GPU, and the
    largest buffer that GPU takes."""
    objc = ctypes.CDLL(ctypes.util.find_library("objc"))
    framework = ctypes.CDLL(ctypes.util.find_library("Metal"))
    framework.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]

    def message(result: type, *arguments: type) -> Callable[..., int | None]:
        return ctypes.CFUNCTYPE(result, ctypes.c_void_p, ctypes.c_void_p, *arguments)(
            ("objc_msgSend", objc)
        )

    device = framework.MTLCreateSystemDefaultDevice()
    if not device:
        raise RuntimeError("This machine has no Metal device.")
    new_buffer = message(
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_void_p,
    )
    selector = objc.sel_registerName(
        b"newBufferWithBytesNoCopy:length:options:deallocator:"
    )
    limit = message(ctypes.c_ulong)(device, objc.sel_registerName(b"maxBufferLength"))

    def wrap(address: int, length: int) -> int | None:
        return new_buffer(device, selector, address, length, _STORAGE_MODE_SHARED, None)

    release = message(None)
    selector_release = objc.sel_registerName(b"release")

    def dispose(buffer, pages):
        torch.mps.synchronize()
        release(buffer, selector_release)
        pages.close()

    return wrap, int(limit or 0), dispose


def _file_bytes(shape: Sequence[int]) -> int:
    """A Metal buffer over host pages covers whole pages: a file ends on one."""
    size = math.prod(shape) * 4
    return size + -size % mmap.PAGESIZE


class _Pages:
    """A file's pages as a Metal buffer, for ``torch.from_dlpack``."""

    def __init__(self, path: Path, shape: tuple[int, ...]) -> None:
        wrap, limit, dispose = _metal()
        size = path.stat().st_size
        if size != _file_bytes(shape):
            raise ValueError(f"{path} does not hold float32 rows of shape {shape}.")
        if size > limit:
            raise ValueError(
                f"{path}: {size / 2**30:.1f} GiB is above the GPU's largest buffer, "
                f"{limit / 2**30:.1f} GiB."
            )
        with path.open("rb") as file:
            pages = mmap.mmap(file.fileno(), 0, prot=mmap.PROT_READ)
        self.buffer = wrap(np.frombuffer(pages, dtype=np.uint8).ctypes.data, size)
        if not self.buffer:
            pages.close()
            raise RuntimeError(f"Metal did not map {path}.")
        weakref.finalize(self, dispose, self.buffer, pages).atexit = False
        self.shape = shape

    def __dlpack_device__(self) -> tuple[int, int]:
        from steel_metal import _dlpack

        return (_dlpack.KDL_METAL, 0)

    def __dlpack__(self, *, max_version: tuple[int, int] | None = None, **_: object):
        # The solver's own producer: its buffers reach PyTorch the same way.
        from steel_metal import _dlpack

        return _dlpack.export_capsule(
            data=self.buffer,
            device=self.__dlpack_device__(),
            shape=self.shape,
            owner=self,
            versioned=max_version is not None and max_version[0] >= 1,
            read_only=True,
        )


def map_rows(path: Path, shape: Sequence[int]) -> Tensor:
    """The float32 rows of ``path`` as an MPS tensor that reads the file's pages.
    Nothing may write to it: the pages are read-only."""
    return torch.from_dlpack(_Pages(path, tuple(int(n) for n in shape)))


def _remove(name: str) -> None:
    with suppress(FileNotFoundError):
        os.unlink(name)


def write_rows(paths: Sequence[Path], chunks: Iterable[Sequence[Tensor]]) -> None:
    """Write consecutive float32 rows, one file per tensor of a chunk. The files
    appear only once they are whole."""
    with ExitStack() as stack:
        names, files, sizes = [], [], [0] * len(paths)
        for path in paths:
            handle, name = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.")
            stack.callback(_remove, name)
            names.append(name)
            files.append(stack.enter_context(os.fdopen(handle, "wb")))
        for chunk in chunks:
            for i, (file, part) in enumerate(zip(files, chunk, strict=True)):
                rows = np.ascontiguousarray(part.cpu().numpy(), dtype=np.float32)
                file.write(rows.data)
                sizes[i] += rows.nbytes
        for file, size in zip(files, sizes, strict=True):
            file.write(bytes(-size % mmap.PAGESIZE))
            file.flush()
            os.fsync(file.fileno())
            file.close()
        for name, path in zip(names, paths, strict=True):
            os.replace(name, path)


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class _Shards:
    def __init__(self, parts, shape):
        self.parts, self.shape = parts, shape

    def __getitem__(self, rows):
        # All row IDs have been clipped by the library. Keep the gather shape
        # static: boolean indexing would synchronize MPS to count each subset.
        first, *rest = self.parts
        result = first[rows.clamp_max(len(first) - 1)]
        start = len(first)
        tail = (1,) * (first.ndim - 1)
        for part in rest:
            local = (rows - start).clamp(0, len(part) - 1)
            mask = (rows >= start).reshape(*rows.shape, *tail)
            result = torch.where(mask, part[local], result)
            start += len(part)
        return result


class _Cache:
    def __init__(self, directory, key, limit):
        self.directory, self.limit = directory, limit
        self.path = directory / "manifest.json"
        self.manifest = {"key": key, "tables": {}}
        try:
            saved = json.loads(self.path.read_bytes())
            self.saved = (
                saved["tables"]
                if saved["key"] == key and isinstance(saved["tables"], dict)
                else {}
            )
        except (OSError, KeyError, TypeError, ValueError):
            self.saved = {}

    def table(self, name, shape, compute):
        row_bytes = 4 * math.prod(shape[1:])
        capacity = (self.limit // mmap.PAGESIZE * mmap.PAGESIZE) // row_bytes
        if capacity < 1:
            raise ValueError(f"Shard limit cannot hold one page-rounded {name} row")
        saved = self.saved.get(name, {})
        if not isinstance(saved, dict) or not isinstance(saved.get("shards"), list):
            saved = {}
        records, parts = [], []
        for lo in range(0, shape[0], capacity):
            hi = min(lo + capacity, shape[0])
            dims = (hi - lo, *shape[1:])
            filename = f"{name}.f32" if capacity >= shape[0] else f"{name}.{lo}.f32"
            path = self.directory / filename
            record = dict(file=filename, start=lo, end=hi, bytes=_file_bytes(dims))
            checksum = None
            if (
                saved.get("shape") == list(shape)
                and path.is_file()
                and path.stat().st_size == record["bytes"]
            ):
                checksum = _digest(path)
            if checksum is None or {**record, "sha256": checksum} not in saved.get(
                "shards", []
            ):
                write_rows(
                    [path],
                    (
                        (compute(i, min(i + TABLE_CHUNK, hi)),)
                        for i in range(lo, hi, TABLE_CHUNK)
                    ),
                )
                checksum = _digest(path)
            records.append({**record, "sha256": checksum})
            parts.append(map_rows(path, dims))
        self.manifest["tables"][name] = dict(shape=list(shape), shards=records)
        return parts[0] if len(parts) == 1 else _Shards(parts, shape)

    def publish(self):
        with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as stream:
            json_bytes = json.dumps(self.manifest, sort_keys=True).encode()
            stream.write(json_bytes)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(stream.name, self.path)
        fd = os.open(self.directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


@torch.no_grad()
def mapped_library(
    qpos,
    lengths,
    qpos_sha256,
    directory,
    *,
    goal_frames=0,
    body_table=True,
    max_shard_bytes=None,
):
    limit = _metal()[1]
    if max_shard_bytes is not None:
        limit = min(limit, max_shard_bytes)
    key = dict(
        schema_version=2,
        qpos_sha256=qpos_sha256,
        lengths=list(lengths),
        joint_names=list(G1_ISAACLAB_JOINT_NAMES),
        body_names=list(G1_TRACKED_BODY_NAMES),
        urdf_sha256=_digest(G1_URDF_PATH),
        control_dt=CONTROL_DT,
        goal_frames=goal_frames,
        body_table=body_table,
        shard_bytes=limit,
    )
    directory = (
        directory / hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    )
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cache = _Cache(directory, key, limit)

        def build(lib):
            return cache.table(
                "states",
                (len(qpos), 71),
                lambda lo, hi: lib.state_chunk(qpos.__getitem__, lo, hi),
            )

        lib = G1ReferenceLibrary.from_qpos(
            qpos, lengths, device="mps", state_builder=build
        )
        lib.kin = MetalG1Kinematics(lib.device)
        lib.file_mapped = True

        def cursor(lo, hi):
            index = torch.arange(lo, hi, device=lib.device)
            rank = torch.searchsorted(lib.start, index, right=True) - 1
            return rank, index - lib.start[rank]

        if goal_frames:
            lib.goal_table = cache.table(
                f"goal{goal_frames}",
                (len(qpos), goal_frames * GOAL_FRAME_DIM),
                lambda lo, hi: lib.goal(*cursor(lo, hi), goal_frames),
            )
        if body_table:

            def body(name, lo, hi):
                return getattr(lib.gather(*cursor(lo, hi)), name)

            lib.body_table = tuple(
                cache.table(
                    name,
                    (len(qpos), len(lib.body_names), *tail),
                    lambda lo, hi, n=name: body(n, lo, hi),
                )
                for name, tail in (
                    ("body_pos", (3,)),
                    ("body_rot", (3, 3)),
                    ("body_lin_vel", (3,)),
                    ("body_ang_vel", (3,)),
                )
            )
        cache.publish()
    return lib
