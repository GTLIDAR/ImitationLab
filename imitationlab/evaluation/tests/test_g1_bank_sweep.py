from types import SimpleNamespace

from imitationlab.evaluation.g1_bank_sweep import (
    first_episodes,
    recovery_trials,
    summarize,
    sweep,
    tracking_risk,
)
import numpy as np
import pytest
import torch


class Bank:
    num_envs = 2
    device = "cpu"
    max_episode_length = 10
    reference = SimpleNamespace(length=torch.tensor([3, 5, 4, 7]))

    def __init__(self, fault=None):
        self.batches = []
        self.fault = fault

    def set_pinned_selection(self, ranks, start):
        assert start == 0
        self.batches.append(ranks)
        self.rank = torch.tensor(ranks)

    def reset(self):
        self.step_count = 0
        return {"state": {"rank": self.rank}}, {}

    def g1_cursor(self):
        return self.rank, torch.zeros_like(self.rank)

    def step(self, action):
        assert torch.equal(action, self.rank)
        self.step_count += 1
        t = self.step_count
        end = self.reference.length[self.rank] - 1 == t
        # Rank 2 fails exactly on its last frame. Rank 1 fails on frame 1.
        lost = ((self.rank == 2) & end) | ((self.rank == 1) & (t == 1))
        if self.fault == "unfinished":
            end.zero_()
        if self.fault == "early":
            end.fill_(True)
        timeout = torch.full_like(end, self.fault == "timeout")
        self.terms = dict(
            tracking_failed=lost, reference_finished=end, time_out=timeout
        )
        self.metrics = SimpleNamespace(
            metrics=torch.stack((self.rank.float(), self.rank + t), dim=1)
        )
        reward = self.rank.float()
        if self.fault == "nonfinite":
            reward[end] = torch.nan
        if self.fault == "padding":
            reward[1] = torch.nan
        return {"state": {"rank": self.rank}}, reward, lost, end | timeout, {}

    def last_termination_terms(self):
        return self.terms


POLICY = SimpleNamespace(in_keys=[("state", "rank")], module=lambda rank: rank)


def test_training_screen_leaves_replay_buffers_mutable():
    class ReusableBank(Bank):
        def step(self, action):
            if not hasattr(self, "action"):
                self.action = torch.empty_like(action)
            self.action.copy_(action)
            return super().step(action)

    bank = ReusableBank()
    bank.set_pinned_selection([0, 1], 0)
    first_episodes(bank, POLICY, bank.reset()[0], 2, 4)
    bank.reset()
    with torch.no_grad():
        bank.step(bank.rank)


def test_padding_sort_first_episode_and_failure_priority():
    bank = Bank()
    result = sweep(bank, POLICY, [0, 2, 1])
    assert bank.batches == [[1, 2], [0, 0]]
    assert result["steps"].tolist() == [2, 3, 1]
    assert result["failed"].tolist() == [False, True, True]
    assert result["finished"].tolist() == [True, False, False]
    assert result["valid_counts"].tolist() == [1, 2, 0]
    assert np.isnan(result["mpjpe_l_mm"][2])
    report = summarize(result)
    assert report["success"] == 1 / 3
    assert report["unfinished"] == 0
    assert report["mpjpe_l_mm"] == pytest.approx(4 / 3)
    assert report["mpjpe_g_mm"] == pytest.approx(8 / 3)


def test_capped_board_counts_only_real_terminations():
    bank = Bank()
    result = sweep(bank, POLICY, [0, 3], sort=False, cap=2)
    assert bank.batches == [[0, 3]]
    assert result["valid_counts"].tolist() == [1, 2]
    assert result["unfinished"].tolist() == [False, True]
    assert summarize(result)["success"] == 1
    assert summarize(result)["finished"] == 1


class RiskBank(Bank):
    def reset(self):
        obs, info = super().reset()
        obs["state"]["reference_cursor"] = torch.stack(self.g1_cursor(), dim=1)
        self.g1_library = self
        return obs, info

    def ref_state(self, rank, frame):
        ref = torch.zeros(len(rank), 71)
        ref[:, 2] = frame / 10
        ref[:, 3] = 1
        return ref

    def step(self, action):
        obs, reward, lost, end, info = super().step(action)
        frame = torch.full_like(self.rank, self.step_count)
        root = torch.zeros(len(self.rank), 26)
        root[:, -11] = self.step_count / 10 + self.rank / 2
        root[:, -9] = self.step_count / 10
        root[:, -10] = (1 - root[:, -9].square()).sqrt()
        info["final_obs"] = dict(
            state=dict(
                reference_cursor=torch.stack((self.rank, frame), dim=1),
                root_state=root,
            )
        )
        return obs, reward, lost, end, info


def test_record_pre_action_risk_preserves_results(monkeypatch):
    bank = RiskBank()
    monkeypatch.setattr(
        "imitationlab.evaluation.g1_bank_sweep.tracking_risk",
        lambda library, state: torch.full((bank.num_envs,), bank.step_count / 10),
    )
    baseline = sweep(Bank(), POLICY, [2, 1, 3])
    result = sweep(bank, POLICY, [2, 1, 3], record_risk=True)
    for key in baseline:
        np.testing.assert_array_equal(baseline[key], result[key])
    assert result["peak_step"].tolist() == [2, 0, 5]
    np.testing.assert_allclose(result["peak_risk"], [0.2, 0, 0.5])
    np.testing.assert_allclose(result["terminal_height_error_m"], [1, 0.5, 1.5])
    np.testing.assert_allclose(
        result["terminal_tilt_error"], [-0.18, -0.02, -0.72], atol=1e-7
    )
    capped = sweep(bank, POLICY, [2, 1, 3], cap=2, record_risk=True)
    np.testing.assert_allclose(capped["terminal_height_error_m"], [np.nan, 0.5, np.nan])


def test_training_screen_counts_whole_replicas_and_keeps_last_frame_losses(monkeypatch):
    bank = RiskBank()
    bank.num_envs = 5
    monkeypatch.setattr(
        "imitationlab.evaluation.g1_bank_sweep.tracking_risk",
        lambda library, state: torch.full((bank.num_envs,), bank.step_count / 10),
    )
    result = recovery_trials(bank, POLICY, [1, 2], record_risk=True)
    assert bank.batches == [[1, 2, 1, 2, 1]]
    assert result["rank"].tolist() == [1, 2, 1, 2]
    assert result["steps"].tolist() == [1, 3, 1, 3]
    assert result["failed"].tolist() == [True] * 4
    assert result["peak_step"].tolist() == [0, 2, 0, 2]
    np.testing.assert_allclose(result["terminal_height_error_m"], [0.5, 1] * 2)
    np.testing.assert_allclose(
        result["terminal_tilt_error"], [-0.02, -0.18] * 2, atol=1e-7
    )


@pytest.mark.parametrize("pool", [[], [-1], [4], [1, 1], [1.5], [0, 1, 2]])
def test_training_screen_rejects_invalid_pools(pool):
    with pytest.raises(ValueError):
        recovery_trials(Bank(), POLICY, pool)


def test_training_screen_rejects_short_episodes():
    with pytest.raises(RuntimeError):
        recovery_trials(Bank("early"), POLICY, [0, 2])


def test_tracking_risk_uses_current_pose_and_reference():
    root = torch.zeros(3, 26)
    root[0, -11] = 0.125
    root[:, -10] = 1
    root[1, -10:-8] = torch.tensor([0.8, 0.6])
    ref = torch.zeros(3, 71)
    ref[:, 3] = 1
    ref[2, 2] = 0.25
    state = dict(root_state=root, reference_cursor=torch.zeros(3, 3))
    library = SimpleNamespace(ref_state=lambda rank, frame: ref)
    torch.testing.assert_close(
        tracking_risk(library, state), torch.tensor([0.5, 0.9, 1.0])
    )


@pytest.mark.parametrize("fault", ["timeout", "unfinished", "early"])
def test_reject_incomplete_episodes(fault):
    with pytest.raises(RuntimeError):
        sweep(Bank(fault), POLICY, [3])


def test_reject_nonfinite_last_reward_but_ignore_padding():
    with pytest.raises(RuntimeError, match="Non-finite"):
        sweep(Bank("nonfinite"), POLICY, [3])
    assert sweep(Bank("padding"), POLICY, [3])["finished"].all()


@pytest.mark.parametrize("ranks", [[], [-1], [4], [1, 1], [1.5]])
def test_reject_invalid_board(ranks):
    with pytest.raises(ValueError):
        sweep(Bank(), POLICY, ranks)


def test_risk_normalizes_both_reference_and_live_rotations():
    root = torch.zeros(2, 13)
    ref = torch.zeros(2, 71)
    root[0, 3:7] = ref[1, 3:7] = torch.tensor([1.6, 1.2, 0.0, 0.0])
    ref[0, 3] = root[1, 3] = 1
    state = dict(root_state=root, reference_cursor=torch.zeros(2, 3))
    library = SimpleNamespace(ref_state=lambda rank, frame: ref)
    torch.testing.assert_close(tracking_risk(library, state), torch.full((2,), 0.9))


@pytest.mark.parametrize("component", [3, 6])
def test_nonfinite_quaternion_is_visible_to_the_sweep(component):
    root = torch.zeros(2, 13)
    ref = torch.zeros(2, 71)
    root[:, 3] = ref[:, 3] = 1
    root[0, component] = ref[1, component] = torch.inf
    state = dict(root_state=root, reference_cursor=torch.zeros(2, 3))
    library = SimpleNamespace(ref_state=lambda rank, frame: ref)
    assert torch.isnan(tracking_risk(library, state)).all()
