"""CPU checks of finishB bank preprocessing and reset ownership."""

from types import SimpleNamespace as NS

import numpy as np
import torch

from experiments.recipes.g1.build_finishb_sampling import geometry
from imitationlab.envs.isaaclab.tasks.locomotion.mdp.commands import (
    finishb_sampling as sampling,
)


def test_chunk_and_clip_edges():
    poses = np.zeros((9, 36), np.float32)
    poses[:, 2] = 0.68
    poses[4:, 7] = 3.0
    poses[7:, 8] = 0.4
    gap = NS(leg_gap=lambda q: torch.ones(len(q)))
    for chunk in (2, 3, 9):
        frames, weights = geometry(poses, np.array([0, 4]), gap, "cpu", chunk)
        np.testing.assert_array_equal(frames, [0, 3])
        expected = np.array([0.25, 0.25 + (1 + 1.5 * 0.65) ** 2])
        np.testing.assert_allclose(weights, expected / expected.mean(), rtol=1e-6)


def fixture(n):
    idx = torch.arange(n)
    ref = NS(
        pinned=False,
        explicit=None,
        device="cpu",
        length=torch.full((129514,), 500),
        env_index=idx,
        reset_counter=idx + 1,
        seed=47,
        draw_starts=lambda mask, sampler: (idx * 0, idx * 0, idx - 100),
    )
    sampler = NS(
        fail_at_bin_exit=True,
        ep_step=idx + 1,
        record_bin_exits=lambda *args: None,
        bin_ids=lambda ranks, frames: ranks + frames,
    )
    interface = NS(
        reference=ref, g1_reset_sampler=sampler, metrics=NS(errors=torch.ones(n, 1))
    )
    env = NS(
        cfg=NS(
            reset_exclude_names_file=None,
            start_gap=0.01,
            reset_noise=True,
            self_collision_enabled=True,
            data=NS(persist_id="test-bank"),
        ),
        state=NS(caches={"events.history": {"separate": lambda q, mask, start: mask}}),
    )
    return interface, env


def test_mixture(monkeypatch, tmp_path):
    interface, env = fixture(7)
    path = tmp_path / "starts.npz"
    np.savez(
        path,
        frames=np.full(129514, 200),
        weights=np.ones(129514),
        pool=np.arange(809),
        persist_id="test-bank",
    )
    monkeypatch.setattr(sampling, "check_pool", lambda pool: None)

    def uniform(seed, stream, *args, width, dtype):
        draws = torch.zeros((7, width), dtype=dtype)
        if stream == 27031:
            draws[:, 0] = torch.tensor([0.1, 0.2, 0.99, 0.99, 0.6, 0.6, 0.99])
        else:
            assert stream == 49173
            draws[[3, 5], 0] = 0.8
        return draws

    monkeypatch.setattr(sampling, "uniform", uniform)
    sampling.install(interface, env, path)
    sampler = interface.g1_reset_sampler
    ref = interface.reference
    separate = env.state.caches["events.history"]["separate"]
    mask = torch.tensor([True] * 6 + [False])
    assert ref.draw_starts(mask, sampler)[2][1] == -99
    idx = ref.env_index

    def observe(risk):
        sampler.record_bin_exits(
            idx + 10, idx + 300, torch.full((7,), risk), ~mask, ~mask
        )

    observe(0.5)
    ranks, frames, bins = ref.draw_starts(mask, sampler)
    assert ranks.tolist() == [0, 10, 0, 0, 0, 0, 0]
    assert frames.tolist() == [125, 225, 0, 0, 0, 0, 0]
    assert bins.tolist() == [125, 235, 0, 0, -96, -95, -94]
    assert separate(None, mask, frames).tolist() == [
        True,
        True,
        False,
        True,
        False,
        True,
        False,
    ]
    for _ in range(512):
        observe(0.1)
    assert ref.draw_starts(mask, sampler)[1][1] == 225
    observe(0.1)
    assert ref.draw_starts(mask, sampler)[2][1] == -99
    ref.explicit = (idx, idx)
    assert torch.equal(ref.draw_starts(mask, sampler)[2], idx - 100)
    assert torch.equal(separate(None, mask, frames), mask)
