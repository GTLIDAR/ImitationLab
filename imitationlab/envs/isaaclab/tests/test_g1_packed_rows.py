"""CPU parity for packed G1 reference rows and indexed trajectory storage."""

from types import SimpleNamespace

import pytest
import torch

from imitationlab.envs.isaaclab.task_model import g1_contact as contact
from imitationlab.envs.isaaclab.task_model.g1_math import G1ReferenceLibrary


def test_packed_qpos_slices_match_indexed_replay_across_chunk_boundary(monkeypatch):
    # The second clip straddles the default chunk boundary. Both chunks need a halo.
    lengths = torch.tensor([65534, 4, 2])
    qpos = torch.arange(int(lengths.sum()) * 36).reshape(-1, 36).float() / 1000
    qpos[:, 3:7] = torch.nn.functional.normalize(qpos[:, 3:7])

    class Replay:
        def __getitem__(self, index):
            assert isinstance(index, torch.Tensor)
            return {"qpos": qpos[index]}

    tm = SimpleNamespace(
        start=lengths.cumsum(0) - lengths,
        length=lengths,
        rb=Replay(),
        storage_device="cpu",
    )
    expected = G1ReferenceLibrary(SimpleNamespace(trajectory_manager=tm), "cpu")
    state_chunk = G1ReferenceLibrary.state_chunk

    def check_view(self, read, lo, hi):
        assert read(slice(lo, hi)).data_ptr() == qpos[lo:].data_ptr()
        return state_chunk(self, read, lo, hi)

    monkeypatch.setattr(G1ReferenceLibrary, "state_chunk", check_view)
    packed = G1ReferenceLibrary.from_qpos(qpos, lengths)
    assert torch.equal(packed.states, expected.states)


def test_indexed_subset_preserves_row_order():
    qpos = torch.arange(6 * 36, dtype=torch.float64).reshape(6, 36)
    qpos[:, 3:7] = torch.tensor([1, 0, 0, 0])
    rows = torch.tensor([4, 5, 1, 2])

    class Subset:
        device = qpos.device

        def __len__(self):
            return len(rows)

        def __getitem__(self, index):
            assert isinstance(index, torch.Tensor)
            return qpos[rows[index]]

    subset = G1ReferenceLibrary.from_qpos(Subset(), [2, 2])
    packed = G1ReferenceLibrary.from_qpos(qpos[rows], [2, 2])
    assert torch.equal(subset.states, packed.states)


@pytest.mark.parametrize("table", [False, True])
def test_contact_subset_matches_full_body_gather(table):
    lengths = [7, 29, 51, 5]
    qpos = torch.randn(sum(lengths), 36) * 0.05
    qpos[:, 2] += 0.79
    qpos[:, 3] += 1
    qpos[:, 3:7] = torch.nn.functional.normalize(qpos[:, 3:7])
    lib = G1ReferenceLibrary.from_qpos(qpos, lengths)
    rank, frame = lib._bank_rows()
    all_bodies = lib.gather(rank, frame)
    feet = lib.body_index(contact.FEET)
    if table:
        lib.build_body_table()
    subset = lib.gather(rank.view(-1, 4), frame.view(-1, 4), bodies=contact.FEET)
    for name in ("body_pos", "body_lin_vel", "body_rot", "body_ang_vel"):
        expected = getattr(all_bodies, name)[:, feet]
        torch.testing.assert_close(getattr(subset, name).flatten(0, 1), expected)
    height = all_bodies.body_pos[:, feet, 2]
    speed = all_bodies.body_lin_vel[:, feet, :2].norm(dim=-1)
    floor = contact.clip_quantile(height, lib.start, lib.length, contact.FLOOR_QUANTILE)
    for fix in (False, True):
        expected = height < contact.CONTACT_Z
        if fix:
            expected = (height < floor[rank] + contact.FLOOR_MARGIN) & (
                speed < contact.STANCE_SPEED
            )
        for chunk in (None, 32):
            actual = contact.reference_contact(lib, fix, chunk)
            assert torch.equal(actual, expected)
