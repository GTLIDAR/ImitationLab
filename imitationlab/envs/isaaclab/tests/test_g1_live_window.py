"""Live G1 collection shares the simulator's window and leaves arbitrary reads alone."""

import os
from types import SimpleNamespace

import pytest
import torch

from imitationlab.envs.isaaclab.motion import MotionWindow
from imitationlab.envs.isaaclab.task_model.g1_math import G1ReferenceLibrary
from imitationlab.envs.isaaclab.task_model.g1_task import G1TrackingTask


def _task(device="cpu"):
    lengths = [170, 30, 2]
    q = torch.sin(torch.arange(sum(lengths) * 36).reshape(-1, 36) * 0.007)
    q[:, 3:7] = torch.nn.functional.normalize(q[:, 3:7], dim=1)
    bank = G1ReferenceLibrary.from_qpos(
        q, lengths, device=device, host_mapped=device != "cpu"
    )
    env = SimpleNamespace(
        num_envs=3,
        g1_library=bank,
        step_dt=0.02,
        g1_default_q=torch.zeros(29),
        reference=SimpleNamespace(window=None),
    )
    return G1TrackingTask(env, device)


def test_collection_is_private_and_requires_live_explicit_goals():
    task = _task()
    lib = task.library
    assert task.collection_obs_fn() == task.policy_obs_from_parts
    lib.env_window_open(3, 64)
    assert task.collection_obs_fn() == task.policy_obs_from_parts
    window = task.isaac_env.reference.window = lib.env_window
    task.goal_mode = "z"
    assert task.collection_obs_fn() == task.policy_obs_from_parts
    task.goal_mode = "explicit"
    window.lookahead = task.goal_frames - 1
    assert task.collection_obs_fn() == task.policy_obs_from_parts
    window.lookahead = lib.ENV_LOOKAHEAD
    live = task.collection_obs_fn()
    assert not lib.env_win_active
    rank, frame = torch.tensor([1, 0, 2]), torch.tensor([20, 80, 1])
    window.advance(rank, frame)
    args = (torch.zeros(3, 10, 99), torch.zeros(3, 71), rank, frame)
    expected = task.policy_obs_from_parts(*args)
    assert torch.equal(live(*args), expected)
    assert not lib._env_indexed

    # Replay has the same batch size but arbitrary order and a different cursor.
    past = frame - 1
    direct = lib.goal(rank, past)
    slots = lib.open_window(rank, past, 43)
    assert torch.equal(live(*args), expected)
    assert torch.equal(lib.goal(slots, past), direct)
    lib.close_window()
    window.fields["states"].fill_(float("nan"))
    assert torch.isnan(live(*args)).any()
    assert torch.equal(task.policy_obs_from_parts(*args), expected)
    assert torch.equal(lib.goal(rank, past), direct)


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
)
def test_compiled_collection_across_reset_and_window_boundaries(device):
    gpu = device != "cpu"
    if gpu and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    task = _task(device)
    lib = task.library
    lib.env_window_open(3, 64)
    window = task.isaac_env.reference.window = lib.env_window
    live = torch.compile(
        task.collection_obs_fn(),
        fullgraph=True,
        dynamic=False,
        backend="inductor" if gpu else "eager",
    )
    prop = torch.zeros(3, 10, 99, device=device)
    state = torch.zeros(3, 71, device=device)
    rank = torch.zeros(3, 2, device=device)[:, 1]
    frame = torch.zeros(3, 3, dtype=torch.int32, device=device)[:, 2]
    mask = torch.zeros(3, 4, dtype=torch.bool, device=device)[:, 1]

    def step():
        window.advance(rank, frame, mask)
        window.advance(rank, frame)
        return live(prop, state, rank.long(), frame.long())

    if gpu:
        for _ in range(3):
            step()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = step()

    for t in (1, 51, 52, 53, 103, 104):
        mask[1:] = t == 52
        if t == 52:
            rank[1], rank[2] = 1, 2
        frame[0] = t
        frame[1] = min(t - 52, 29) if t >= 52 else t
        frame[2] = 1 if t >= 52 else t
        if gpu:
            graph.replay()
        else:
            output = step()
        expected = task.policy_obs_from_parts(prop, state, rank.long(), frame.long())
        torch.testing.assert_close(output, expected, atol=2e-5, rtol=1e-5)
        assert window.base[0] == 52 * (t // 52)
        assert torch.equal(window.fields["states"], lib.states[window.rows])
        assert torch.equal(
            window.offset.long(), window.slots * window.size - window.base
        )
        assert torch.equal(window.length.long(), lib.length[rank.long()])


@pytest.mark.skipif(
    os.getenv("TRITON_INTERPRET") != "1", reason="CPU Triton interpreter"
)
def test_packed_refill_matches_torch():
    pytest.importorskip("triton")
    from imitationlab.envs.isaaclab.motion._refill import _launch

    lengths = torch.tensor([1, 90, 75])
    states = torch.arange(166 * 71).view(-1, 71).float()
    args = (torch.tensor([0, 1, 91]), lengths, {"states": states}, 4, 64, 12)
    win, baseline = MotionWindow(*args), MotionWindow(*args)
    rank = torch.zeros(4, 2)[:, 1]
    frame = torch.zeros(4, 3)[:, 2]
    for ranks, frames, reset in (
        ([1, 0, 1, 2], [0, -1, 2, 74], None),
        ([1, 1, 1, 2], [51, 8, 54, 75], None),
        ([-1, -2, -3, 0], [1, 100, 0, 0], [True, False, True, False]),
        ([-1, 1, 0, 2], [0, 2, 0, 0], None),
    ):
        rank.copy_(torch.tensor(ranks))
        frame.copy_(torch.tensor(frames))
        mask = None if reset is None else torch.tensor(reset).repeat_interleave(3)[::3]
        _launch(win, rank, frame, mask)
        baseline.advance(rank, frame, mask)
        for key in ("rows", "rank", "base", "length", "offset"):
            assert torch.equal(getattr(win, key), getattr(baseline, key))
        assert torch.equal(win.fields["states"], baseline.fields["states"])


def test_strided_bank_fallback():
    states = torch.arange(90).reshape(15, 6)[:, ::2]
    win = MotionWindow(
        torch.tensor([0]), torch.tensor([15]), {"states": states}, 2, 5, 2
    )
    win.advance(torch.zeros(2), torch.tensor([0, 13]))
    assert torch.equal(
        win.fields["states"], states[[0, 1, 2, 3, 4, 13, 14, 14, 14, 14]]
    )
