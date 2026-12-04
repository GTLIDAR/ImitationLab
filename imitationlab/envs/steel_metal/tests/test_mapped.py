"""Reference rows and tables read by the GPU from files, against the resident library."""

import hashlib
import json
import mmap
import os

import numpy as np
import pytest
import torch

from imitationlab.envs.isaaclab.task_model.g1_math import (
    TABLE_CHUNK,
    G1ReferenceLibrary,
)
from imitationlab.envs.isaaclab.task_model.quat import quat_exp
from imitationlab.envs.steel_metal.kinematics import MetalG1Kinematics
from imitationlab.envs.steel_metal.mapped import map_rows, mapped_library, write_rows

pytestmark = pytest.mark.skipif(
    not os.getenv("STEEL_METAL_LIB") or not torch.backends.mps.is_available(),
    reason="requires local SteelC and Metal",
)

LENGTHS = [40, 7, TABLE_CHUNK + 900]  # more than one table chunk
FILES = [
    "body_ang_vel.f32",
    "body_lin_vel.f32",
    "body_pos.f32",
    "body_rot.f32",
    "goal10.f32",
    "states.f32",
]


def qpos(seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    rows = torch.zeros(sum(LENGTHS), 36)
    rows[:, :2] = torch.randn(len(rows), 2, generator=generator).cumsum(0) * 0.01
    rows[:, 2] = 0.8
    rows[:, 3:7] = quat_exp(torch.randn(len(rows), 3, generator=generator) * 0.3)
    rows[:, 7:] = torch.randn(len(rows), 29, generator=generator) * 0.2
    return rows


def library(seed: int = 0) -> G1ReferenceLibrary:
    built = G1ReferenceLibrary.from_qpos(qpos(seed).to("mps"), LENGTHS)
    built.kin = MetalG1Kinematics(built.device)
    return built


def tables(built: G1ReferenceLibrary) -> list[torch.Tensor]:
    assert built.goal_table is not None and built.body_table is not None
    return [built.states, built.goal_table, *built.body_table]


def test_mapped_rows_are_the_files_rows_on_the_gpu(tmp_path):
    rows = torch.randn(1000, 7)  # 28,000 bytes: not a whole number of pages
    path = tmp_path / "rows.f32"
    write_rows([path], [(rows[:600],), (rows[600:],)])
    assert path.stat().st_size % mmap.PAGESIZE == 0
    assert [entry.name for entry in tmp_path.iterdir()] == ["rows.f32"]
    mapped = map_rows(path, rows.shape)
    assert mapped.device.type == "mps" and mapped.shape == rows.shape
    index = torch.tensor([999, 0, 512], device="mps")
    assert torch.equal(mapped[index].cpu(), rows[index.cpu()])
    assert torch.equal(mapped.cpu(), rows)
    with pytest.raises(ValueError, match="shape"):
        map_rows(path, (5000, 7))


def test_a_failed_write_leaves_no_file(tmp_path):
    def chunks():
        yield (torch.zeros(4, 3),)
        raise RuntimeError("no more rows")

    with pytest.raises(RuntimeError, match="no more rows"):
        write_rows([tmp_path / "rows.f32"], chunks())
    assert list(tmp_path.iterdir()) == []


def build(tmp_path, rows, lengths, **kwargs):
    return mapped_library(
        rows, lengths, hashlib.sha256(rows.numpy()).hexdigest(), tmp_path, **kwargs
    )


def test_a_mapped_library_reads_what_the_resident_one_does(tmp_path):
    resident = library()
    resident.build_goal_table(10)
    resident.build_body_table()
    mapped = build(tmp_path, qpos(), LENGTHS, goal_frames=10)
    manifest = next(tmp_path.glob("*/manifest.json"))
    assert sorted(p.name for p in manifest.parent.glob("*.f32")) == FILES
    assert mapped.resident_bytes() == 0 < resident.resident_bytes()
    for held, expected in zip(tables(mapped), tables(resident), strict=True):
        assert torch.equal(held, expected)
    cache_dir = manifest.parent
    files = {p: p.stat().st_ino for p in cache_dir.glob("*.f32")}
    goal = cache_dir / "goal10.f32"
    stale = np.fromfile(goal, dtype=np.float32)
    stale[len(stale) // 2] += 1
    stale.tofile(cache_dir / "stale")
    os.replace(cache_dir / "stale", goal)
    rebuilt = build(tmp_path, qpos(), LENGTHS, goal_frames=10)
    assert torch.equal(rebuilt.goal_table, resident.goal_table)
    assert [p for p, inode in files.items() if p.stat().st_ino != inode] == [goal]


def test_multishard_gathers_and_windows(tmp_path):
    lengths = [40, 7, 100]
    rows = qpos()[: sum(lengths)]
    resident = G1ReferenceLibrary.from_qpos(rows.to("mps"), lengths)
    resident.kin = MetalG1Kinematics(resident.device)
    mapped = build(
        tmp_path, rows, lengths, goal_frames=10, max_shard_bytes=mmap.PAGESIZE
    )
    resident.build_goal_table(10)
    resident.build_body_table()
    manifest = json.loads(next(tmp_path.glob("*/manifest.json")).read_text())
    for table in manifest["tables"].values():
        assert len(table["shards"]) > 1
        assert max(s["bytes"] for s in table["shards"]) <= mmap.PAGESIZE
    rank = torch.tensor([0, 1, 2, 2], device="mps")
    frame = torch.tensor([37, 6, 9, 98], device="mps")
    for lib in (mapped, resident):
        lib.open_window(rank, frame, 12)
    slots = torch.arange(4, device="mps")
    assert torch.equal(mapped.goal(slots, frame), resident.goal(slots, frame))
    for lib in (mapped, resident):
        lib.close_window()
        lib.env_window_open(4, 16)
        lib.env_window_refill(rank >= 0, rank, frame)
        lib.env_window_activate(True)
    for key in ("body_pos", "body_rot", "body_lin_vel", "body_ang_vel"):
        assert torch.equal(
            getattr(mapped.gather(rank, frame), key),
            getattr(resident.gather(rank, frame), key),
        )
    assert torch.equal(mapped.ref_state(rank, frame), resident.ref_state(rank, frame))


def test_mapping_outlives_views_then_releases(tmp_path, monkeypatch):
    from imitationlab.envs.steel_metal import mapped as storage

    wrap, limit, dispose = storage._metal()
    released = []

    def release(buf, pages):
        dispose(buf, pages)
        released.append(pages.closed)

    monkeypatch.setattr(storage, "_metal", lambda: (wrap, limit, release))
    path = tmp_path / "mapped.f32"
    rows = torch.arange(24, dtype=torch.float32).view(6, 4)
    write_rows([path], [(rows,)])
    tensor = map_rows(path, rows.shape)
    view = tensor[1:]
    del tensor
    assert released == [] and torch.equal(view.cpu(), rows[1:])
    del view
    assert released == [True]


@pytest.mark.parametrize("calibrated", [True, False])
def test_contact_floor_matches_whole_bank_with_oversized_clip(
    tmp_path, calibrated, monkeypatch
):
    from imitationlab.envs.isaaclab.task_model import g1_contact as c

    lengths = [9, 19, 79, 17]
    rows = qpos()[: sum(lengths)]
    rows[:, 2] += torch.sin(torch.arange(len(rows))) * 0.05
    lib = build(tmp_path, rows, lengths, body_table=False)
    rank, frame = lib._bank_rows()
    ref = lib.gather(rank, frame)
    feet = lib.body_index(c.FEET)
    z = ref.body_pos[:, feet, 2]
    speed = ref.body_lin_vel[:, feet, :2].norm(dim=-1)
    expected = z < c.CONTACT_Z
    if calibrated:
        floor = c.clip_quantile(z, lib.start, lib.length, c.FLOOR_QUANTILE)
        expected = (z < floor[rank] + c.FLOOR_MARGIN) & (speed < c.STANCE_SPEED)
    gather = lib.gather

    def bounded(rank, frame):
        assert len(rank) <= 32
        return gather(rank, frame)

    monkeypatch.setattr(lib, "gather", bounded)
    assert torch.equal(c.reference_contact(lib, calibrated, chunk=32), expected)
