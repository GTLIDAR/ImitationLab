"""Exercise sparse G1 separation on a strided history view in a CUDA graph."""

import pytest
import torch


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("owner", ["torch", "warp"])
def test_leg_separation_graph_replay(owner):
    wp = pytest.importorskip("warp")
    from imitationlab.envs.isaaclab.task_model.g1_leg_gap import G1LegSeparator
    from imitationlab.envs.isaaclab.task_model.g1_leg_gap_cuda import prepare_separator

    n = 8193
    limits = torch.ones(29, device="cuda")
    sep = G1LegSeparator(-limits, limits)
    apply = prepare_separator(sep)
    # Mix already-clear poses with progressively crossed legs. Repeat the
    # same inputs across blocks to test the full mask without an active cap.
    poses = torch.zeros(10, 29, device="cuda")
    roll = torch.arange(10, device="cuda") * 0.025
    poses[:, sep.leg_idx[1]] = -roll
    poses[:, sep.leg_idx[7]] = roll
    poses[:, -1] = 0.3
    corrected, needs_move = sep.separate(poses)
    assert needs_move.any() and not needs_move.all()

    idx = (torch.arange(n, device="cuda") + 7) % len(poses)
    original = torch.full((n, 2, 84), -3.0, device="cuda")
    original[:, 0, 13:42] = poses[idx]
    states = original.clone()
    q = states[:, 0, 13:42]
    mask = torch.zeros(n, dtype=torch.bool, device="cuda")
    start = torch.zeros(n, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        apply(q, mask, start)
        if owner == "torch":
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                moved = apply(q, mask, start)
            replay = graph.replay
        else:
            warp_stream = wp.stream_from_torch(stream)
            with (
                wp.ScopedStream(warp_stream),
                wp.ScopedCapture(stream=warp_stream) as capture,
            ):
                moved = apply(q, mask, start)

            def replay():
                wp.capture_launch(capture.graph, stream=warp_stream)

        for case in ("sparse", "all", "none"):
            states.copy_(original)
            mask.fill_(case == "all")
            start.zero_()
            if case == "sparse":
                mask[0] = mask[-1] = True
                start[0] = 1.0
            replay()
            expected = mask & (start == 0) & needs_move[idx]
            assert torch.equal(moved, expected)
            assert torch.equal(states[~expected], original[~expected])
            torch.testing.assert_close(
                q[expected], corrected[idx[expected]], atol=2e-5, rtol=0
            )
            changed = torch.zeros_like(states, dtype=torch.bool)
            changed[:, 0, 13:42][:, sep.leg_idx] = expected[:, None]
            assert torch.equal(states[~changed], original[~changed])
