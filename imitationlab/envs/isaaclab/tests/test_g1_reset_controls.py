"""Opt-in G1 reset distributions, on CPU."""

import pytest
import torch

from imitationlab.envs.isaaclab.motion.adaptive import AdaptiveResetSampler


def test_uniform_base_ignores_returns_keeps_failure_and_focus():
    sampler = AdaptiveResetSampler(
        torch.tensor([100, 40, 40]), num_envs=4, uniform_bins=True, fail_share=0.25
    )
    sampler.exclude(torch.tensor([1]))
    sampler.bin_G[0] = 20
    sampler.bin_fail[1] = 1
    sampler.enable_focus()
    sampler.set_focus(torch.tensor([0.0, 0.0, 0.0, 1.0]), 0.5)
    before = sampler.bin_w_avg.clone()
    expected = torch.tensor([0.25, 0.125, 0.0, 0.625])
    torch.testing.assert_close(sampler.sampling_probabilities(), expected)
    _, _, bins = sampler.sample_masked(
        torch.tensor([0.0, 0.25, 0.375, 0.9]), torch.zeros(4), torch.tensor(True)
    )
    assert bins.tolist() == [0, 1, 3, 3]
    assert 2 not in sampler.sample(64)[2]
    assert torch.equal(before, sampler.bin_w_avg)


@pytest.fixture
def config():
    pytest.importorskip("isaaclab_experimental.mdp2")
    from imitationlab.envs.isaaclab.tasks.locomotion.config.g1.g1_env_cfg import (
        ImitationG1EnvCfg,
    )

    cfg = ImitationG1EnvCfg()
    cfg.data.reference_arrays_dir = "synthetic"
    return cfg


@pytest.mark.parametrize(
    "overrides",
    [
        dict(pinned_reset=True, reset_uniform_bins=True),
        dict(start_gap=-0.01),
        dict(start_gap=float("nan")),
        dict(start_gap=0.2),
    ],
)
def test_invalid_controls(config, overrides):
    for key, value in overrides.items():
        setattr(config, key, value)
    with pytest.raises(ValueError, match="start_gap|reset_uniform"):
        config.resolve()
