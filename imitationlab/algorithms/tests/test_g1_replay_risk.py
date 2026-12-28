"""CPU-only replay sampler checks using the native G1 risk and frame bounds."""

from types import SimpleNamespace

import torch
import pytest

from imitationlab.algorithms.common.model_based.config import (
    ModelBasedConfig,
    ModelBasedTrainerConfig,
    validate_options,
)
from imitationlab.algorithms.common.model_based.replay import SequenceReplay
from imitationlab.algorithms.common.model_based.metrics import DEVICE_COUNTS
from imitationlab.algorithms.supermimic.rollout import ImaginedRollouts
from imitationlab.envs.isaaclab.task_model.g1_math import G1ReferenceLibrary
from imitationlab.envs.isaaclab.task_model.g1_task import G1TrackingTask


def _make_sampler(n=32, capacity=32, head=50):
    obj = ImaginedRollouts()
    obj.task = object.__new__(G1TrackingTask)
    lib = obj.task.library = object.__new__(G1ReferenceLibrary)
    lib.win_active = lib.env_win_active = False
    lib.env_window = None
    lib.states = torch.zeros(128, 71)
    lib.start, lib.length = torch.tensor([0]), torch.tensor([128])
    obj.device = torch.device("cpu")
    obj.config = SimpleNamespace(mbrl=ModelBasedConfig())
    assert not obj.config.mbrl.replay_risk_share
    obj._num_envs = n
    obj._device_counts = torch.zeros(len(DEVICE_COUNTS))
    rp = obj.replay = SequenceReplay(n, capacity, 71, 29, 1, obj.device)
    rp.steps = head
    rp.use_device_head(fill=True)
    t = torch.arange(rp.oldest, head)
    rp.frame[t % capacity] = t[:, None]
    rp.episode_step.copy_(rp.frame)
    rp.state[..., 3] = 1
    return obj


def test_risk_requires_valid_rollout_and_task():
    task = _make_sampler().task
    cfg = ModelBasedTrainerConfig(
        mbrl=ModelBasedConfig(no_sync=True, fused_adam=True, replay_risk_share=0.0625)
    )
    validate_options(cfg, task)
    for value in (-0.1, 1.01, float("nan")):
        cfg.mbrl.replay_risk_share = value
        with pytest.raises(ValueError, match="replay_risk_share"):
            validate_options(cfg, task)
    cfg.mbrl.replay_risk_share = 0.0625
    task = SimpleNamespace(valid_imagination_start=task.valid_imagination_start)
    with pytest.raises(ValueError, match="replay_risk_share"):
        validate_options(cfg, task)
    cfg.mbrl.no_sync = False
    with pytest.raises(ValueError, match="replay_risk_share"):
        validate_options(cfg, _make_sampler().task)


def test_risk_tail_wrap_and_eligibility():
    obj = _make_sampler()
    rp = obj.replay
    # At tau=30 the replay head has wrapped, +8 lands at physical slot 6.
    tau, env = torch.full((32,), 30), torch.arange(32)
    tau[20] = 46
    rp.frame[30, 16] = 100  # only 27 frames left
    rp.frame[30, 22] = 99  # exact H=28 eligibility
    rp.episode_step[6, 17] = 1  # reset
    rp.state[6, 16:18, 2] = 0.2
    rp.state[5, 18, 2] = 0.2
    rp.state[7, 19, 2] = 0.2
    rp.state[22, 20, 2] = 0.2
    rp.episode_step[22, 20] = 54  # stale ring entry past head
    rp.state[6, 21, 2] = 0.125  # exactly 0.5
    rp.state[6, 22, 2] = 0.126
    rp.state[6, 23, 4] = 0.6  # tilt
    invalid = ~obj.task.valid_imagination_start(
        rp.rank[tau % 32, env], rp.frame[tau % 32, env], 28
    )
    order = torch.argsort(invalid.byte(), stable=True)

    obj.config.mbrl.replay_risk_share = 0.125

    def pick():
        return obj._risk_starts(order, tau, env, invalid, 16)

    assert pick().tolist() == [*range(14), 22, 23]
    rp.state[..., 2:6] = 0
    assert pick().tolist() == list(range(16))
    rp.state[..., 2] = 0.2
    assert pick().tolist() == list(range(16))
    rp.frame.fill_(120)
    obj._device_starts(16, 28, None)
    assert obj._device_counts[DEVICE_COUNTS.index("imagine/invalid_starts")] == 16


def test_matched_draws():
    obj = _make_sampler(128, 128, 96)
    rp = obj.replay
    rp.state[:, :3, 2] = 0.15
    count = [0, 0]
    for _ in range(32):
        rng = torch.get_rng_state()
        obj.config.mbrl.replay_risk_share = 0.0
        uniform = obj._device_starts(2048, 28, None)
        after = torch.get_rng_state()
        torch.set_rng_state(rng)
        obj.config.mbrl.replay_risk_share = 0.0625
        risk = obj._device_starts(2048, 28, None)
        assert torch.equal(after, torch.get_rng_state())
        assert torch.equal(uniform[0][:1920], risk[0][:1920])
        assert torch.equal(uniform[1][:1920], risk[1][:1920])
        for mode, (rows, cols) in enumerate((uniform, risk)):
            assert rows.min() >= obj.task.history - 1 and rows.max() < 96
            count[mode] += int(((cols < 3) & (rows + 8 < 96)).sum())

    def counter(name):
        return obj._device_counts[DEVICE_COUNTS.index("imagine/" + name)]

    assert counter("invalid_starts") == 0
    assert counter("risk_draws") == 65536
    assert counter("risk_inserts") == count[1] - count[0]
    assert counter("risk_hits") >= counter("risk_inserts") > 0
    print("Observed flags per 65536 draws, uniform and risk", count)
    assert count[0] < count[1] <= count[0] + 32 * 128
