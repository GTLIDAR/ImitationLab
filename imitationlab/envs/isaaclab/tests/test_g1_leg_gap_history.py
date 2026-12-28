"""Verify that a G1 reset correction reaches the solver and all history slots."""

import pytest
import torch

pytest.importorskip("isaaclab_experimental.mdp2")
wp = pytest.importorskip("warp")

from imitationlab.envs.isaaclab.envs.graph_step import counter_rng  # noqa: E402
from imitationlab.envs.isaaclab.tasks.locomotion.mdp.history import (  # noqa: E402
    STREAM_RESET_PROPRIO,
    commit_separated_legs,
)


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
)
@pytest.mark.parametrize("noisy", [False, True])
def test_commit_separated_legs(device, noisy):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("No CUDA device")

    n = 4
    seed = 173
    moved = torch.tensor([True, False, False, True], device=device)
    # The masked reset has already advanced the episode counter.
    episode = torch.tensor([0, 8, 3, 13], dtype=torch.int32, device=device)
    counter = episode + 1
    ids = (torch.arange(29, dtype=torch.int32, device=device) * 7 + 2) % 31
    default = torch.linspace(-0.3, 0.3, 29, device=device)
    widths = torch.linspace(0.01, 0.1, 99, device=device)
    context = torch.linspace(-0.01, 0.01, n * 30, device=device).view(n, 30)
    q = torch.full((n, 31), -5.0, device=device)
    target = torch.full_like(q, -7.0)
    states = torch.linspace(-1, 1, n * 710, device=device).view(n, 10, 71)
    proprio = torch.linspace(-1, 1, n * 990, device=device).view(n, 10, 99)
    # Only the first position slice contains the separator output. Other
    # state fields, including joint velocities, must remain bitwise intact.
    corrected = states[:, 0, 13:42].clone()
    expected_states = states.clone()
    expected_states[moved, :, 13:42] = corrected[moved, None]
    expected_q, expected_target = q.clone(), target.clone()
    rows = moved.nonzero().flatten()
    expected_q[rows[:, None], ids] = corrected[moved]
    expected_target[rows[:, None], ids] = corrected[moved]
    obs = corrected - default - context[:, 1:]
    if noisy:
        draw = counter_rng.uniform(
            seed,
            STREAM_RESET_PROPRIO,
            torch.arange(n, device=device),
            episode,
            width=29,
        )
        obs += (2 * draw - 1) * widths[:29]
    expected_proprio = proprio.clone()
    expected_proprio[moved, :, :29] = obs[moved, None]

    wp.launch(
        commit_separated_legs,
        dim=n,
        device=device,
        inputs=[
            wp.from_torch(moved),
            wp.from_torch(ids),
            wp.from_torch(default),
            wp.from_torch(widths),
            noisy,
            wp.uint64(seed),
            wp.from_torch(counter),
            wp.from_torch(context),
            wp.from_torch(q),
            wp.from_torch(target),
            wp.from_torch(states),
            wp.from_torch(proprio),
        ],
    )
    assert torch.equal(counter, episode + 1)
    assert torch.equal(q, expected_q)
    assert torch.equal(target, expected_target)
    assert torch.equal(states, expected_states)
    assert torch.equal(proprio[~moved], expected_proprio[~moved])
    assert torch.equal(proprio[:, :, 29:], expected_proprio[:, :, 29:])
    torch.testing.assert_close(proprio, expected_proprio, atol=2e-7, rtol=0)
