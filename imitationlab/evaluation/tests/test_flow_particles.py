"""Monte Carlo state and spread summaries for G1 flow checkpoint comparisons."""

import torch

from imitationlab.evaluation.world_model.particles import dispersion, mean_state


def test_particle_error_is_measured_about_the_mean_and_quaternion_sign_is_irrelevant():
    states = torch.zeros(1, 2, 71)
    states[0, :, 3] = torch.tensor([-1.0, 1.0])
    states[0, :, 0] = torch.tensor([1.0, 3.0])
    truth = states[:, 0].clone()
    mean = mean_state(states)
    assert mean[0, 3].abs() == 1 and mean[0, 0] == 2
    summary = dispersion(states, mean, truth)
    # Unbiased variance of [1, 3] is two; the mean is one metre from truth.
    torch.testing.assert_close(summary[0, :2], torch.tensor([2.0, 1.0]))
    torch.testing.assert_close(summary[0, 2], torch.tensor(2 / 3))
