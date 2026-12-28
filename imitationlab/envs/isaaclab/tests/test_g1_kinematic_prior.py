"""The reference-only reset prior on synthetic jumps, turns and quiet clips."""

import math

import pytest
import torch

from imitationlab.envs.isaaclab.motion.adaptive import AdaptiveResetSampler
from imitationlab.envs.isaaclab.tasks.locomotion import kinematic_prior
from imitationlab.envs.isaaclab.tasks.locomotion.kinematic_prior import (
    dynamic_prior,
    install_kinematic_prior,
)

DT = 0.02
STAND = 0.78


def _clip(frames: int, seed: int = 0) -> torch.Tensor:
    """An upright, nearly still reference with a slight joint and height motion."""
    noise = torch.Generator().manual_seed(seed)
    x = torch.zeros(frames, 71)
    x[:, 2] = STAND + 0.01 * torch.sin(torch.arange(frames) * 0.1)
    x[:, 3] = 1.0
    x[:, 13:42] = 0.05 * torch.randn(frames, 29, generator=noise)
    return x


def _launch(x: torch.Tensor, at: int, speed: float, gravity: float) -> torch.Tensor:
    """Leave the ground at frame ``at`` and decelerate at ``gravity`` until landing."""
    flight = torch.arange(int(2 * speed / gravity / DT) + 1) * DT
    rows = slice(at, at + len(flight))
    x[rows, 2] = STAND + speed * flight - 0.5 * gravity * flight.square()
    x[rows, 9] = speed - gravity * flight
    return x


def _jump(frames: int = 300, at: int = 170) -> torch.Tensor:
    return _launch(_clip(frames, 1), at, speed=2.0, gravity=9.81)


def _spin(frames: int = 300, at: int = 170, rate: float = 7.0) -> torch.Tensor:
    x = _clip(frames, 2)
    x[at : at + 40, 12] = rate
    x[at : at + 40, 7] = 2.0
    return x


def _bank(*clips: torch.Tensor) -> tuple[AdaptiveResetSampler, torch.Tensor]:
    lengths = torch.tensor([len(clip) for clip in clips])
    sampler = AdaptiveResetSampler(lengths, num_envs=4, uniform_bins=True)
    return sampler, torch.cat(clips)


def _clip_mass(sampler: AdaptiveResetSampler, q: torch.Tensor) -> torch.Tensor:
    return torch.zeros(len(sampler.lengths)).index_add_(0, sampler.bin_rank, q)


def _assert_distribution(q: torch.Tensor) -> None:
    assert torch.isfinite(q).all()
    assert (q >= 0).all()
    assert q.sum().item() == pytest.approx(1.0, abs=1e-5)


def test_jump_and_spin_share_the_mass_and_quiet_clips_get_none():
    sampler, states = _bank(_clip(300), _jump(), _clip(120, 3), _spin())
    q, ok = dynamic_prior(sampler, states)
    assert ok
    _assert_distribution(q)
    torch.testing.assert_close(
        _clip_mass(sampler, q), torch.tensor([0.0, 0.5, 0.0, 0.5])
    )


@pytest.mark.parametrize("event", [_jump, _spin])
def test_one_kind_alone_takes_all_the_mass_ahead_of_its_onset(event):
    sampler, states = _bank(event(), _clip(300))
    q, ok = dynamic_prior(sampler, states)
    assert ok
    _assert_distribution(q)
    # The onset at frame 170 lies in bin 3; a reset 55 frames ahead lies in bin 2.
    assert q[2] > q[3] > 0
    assert q[4:].sum() == 0


def test_an_event_in_the_first_second_keeps_the_mass_in_its_clip():
    sampler, states = _bank(_clip(100), _jump(at=5))
    q, ok = dynamic_prior(sampler, states)
    assert ok
    torch.testing.assert_close(q, torch.eye(len(q))[2])


def test_the_next_clip_does_not_trigger_the_previous_one():
    sampler, states = _bank(_clip(110), _jump(at=0), _clip(110), _spin(at=0))
    q, ok = dynamic_prior(sampler, states)
    assert ok
    mass = _clip_mass(sampler, q)
    assert mass[0] == 0 and mass[2] == 0


def _stand_up() -> torch.Tensor:
    # The same upward speed as a jump, lost far more slowly than in free flight.
    return _launch(_clip(300), 170, speed=1.5, gravity=3.0)


def _sway() -> torch.Tensor:
    x = _clip(300)
    x[:, 12] = 7.0 * torch.sin(torch.arange(300) * DT * 2 * math.pi * 2)
    return x


def _floor_roll() -> torch.Tensor:
    x = _spin()
    x[:, 2] = 0.3
    return x


@pytest.mark.parametrize("quiet", [_clip, _stand_up, _sway, _floor_roll])
def test_no_event_falls_back_to_zero_weight(quiet):
    clip = quiet(300) if quiet is _clip else quiet()
    sampler, states = _bank(clip, _clip(28, 4))
    q, ok = dynamic_prior(sampler, states)
    assert not ok
    assert q.shape == sampler.bin_G.shape
    assert not q.any()


def test_install_mixes_the_dynamic_share_into_a_bounded_focus():
    sampler, states = _bank(_clip(300), _jump(), _spin())
    install_kinematic_prior(sampler, states)
    _assert_distribution(sampler.focus_q)
    assert 0.025 < sampler.focus_share.item() <= 0.26
    mass = _clip_mass(sampler, sampler.focus_q)
    assert mass[1] > mass[0] and mass[2] > mass[0]
    probs = sampler.sampling_probabilities()
    _assert_distribution(probs)
    assert (probs > 0).all()


def test_install_without_events_leaves_the_other_priors_unchanged(monkeypatch):
    clips = (_clip(300), _clip(200, 5))
    sampler, states = _bank(*clips)
    install_kinematic_prior(sampler, states)
    _assert_distribution(sampler.focus_q)

    reference, _ = _bank(*clips)
    monkeypatch.setattr(
        kinematic_prior,
        "dynamic_prior",
        lambda sampler, states: (torch.zeros_like(sampler.bin_G), False),
    )
    install_kinematic_prior(reference, states)
    assert torch.equal(sampler.focus_q, reference.focus_q)
    assert torch.equal(sampler.focus_share, reference.focus_share)


def test_install_adds_exactly_the_dynamic_share(monkeypatch):
    clips = (_clip(300), _jump(), _spin())
    sampler, states = _bank(*clips)
    install_kinematic_prior(sampler, states)
    q, _ = dynamic_prior(sampler, states)

    reference, _ = _bank(*clips)
    monkeypatch.setattr(
        kinematic_prior,
        "dynamic_prior",
        lambda sampler, states: (torch.zeros_like(sampler.bin_G), False),
    )
    install_kinematic_prior(reference, states)
    share = sampler.focus_share - reference.focus_share
    assert share.item() == pytest.approx(0.025, abs=1e-6)
    torch.testing.assert_close(
        sampler.focus_q * sampler.focus_share,
        reference.focus_q * reference.focus_share + 0.025 * q,
    )


def test_install_refuses_a_second_focus_and_a_flat_bank():
    sampler, states = _bank(_clip(300), _jump())
    install_kinematic_prior(sampler, states)
    with pytest.raises(ValueError, match="another focus"):
        install_kinematic_prior(sampler, states)

    flat, states = _bank(_clip(300))
    states[:, 2] = STAND
    with pytest.raises(ValueError, match="vertical range"):
        install_kinematic_prior(flat, states)
