"""The fused G1 sole features are used only for first-order CUDA learning."""

import pytest
import torch

from imitationlab.algorithms.tests.mbrl_harness import make_agent


def test_fusion_requires_sole_features():
    with pytest.raises(ValueError, match="dynamics_fused_feet"):
        make_agent(dynamics_fused_feet=True)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_fused_sole_features_and_vjp(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    agent = make_agent(
        device=torch.device("cuda", torch.cuda.current_device())
        if device == "cuda"
        else device,
        dynamics_drive_error=True,
        dynamics_foot_support=True,
        dynamics_fused_feet=True,
    )
    task = agent.task
    assert (task._fused_feet is not None) == (device == "cuda")
    state = task.library.states[:16].clone()
    state[:, 2] = torch.linspace(0.71, 0.87, len(state), device=device)
    state[:, 13:] += torch.linspace(-0.15, 0.15, 58, device=device)
    x = state.reshape(2, 8, -1).transpose(0, 1).requires_grad_()
    action = torch.zeros(8, 2, 29, device=device)
    ctx = torch.zeros(8, 2, 33, device=device)
    y = task.dynamics_input(x, action, ctx)
    assert y.shape == (8, 2, 182)
    w = torch.randn_like(y)
    grad = torch.autograd.grad(y, x, w)[0]
    assert torch.isfinite(grad).all() and grad[..., 13:25].abs().max() > 0
    task.bind_drive_error(foot_support=True)
    assert task._fused_feet is None
    ref = task.dynamics_input(x, action, ctx)
    g = torch.autograd.grad(ref, x, w)[0]
    torch.testing.assert_close(y, ref, atol=5e-5, rtol=2e-5)
    assert (g - grad).norm() < 5e-5 * g.norm()


def test_fused_feet_operator_bounds(monkeypatch):
    pytest.importorskip("warp")
    from imitationlab.envs.isaaclab.task_model import g1_feet_cuda as feet

    def unexpected_launch(*args, **kwargs):
        pytest.fail("Malformed or empty inputs reached Warp")

    monkeypatch.setattr(feet, "_launch", unexpected_launch)
    x = torch.zeros(2, 71)
    sole = torch.zeros(4, 3)
    y = torch.zeros(2, 20)
    dy = torch.ones_like(y)
    for state, points in (
        (sole, x),
        (x.T, sole),
        (x[:, :-1], sole),
        (x.double(), sole),
        (x, sole.T),
        (x, sole[:-1]),
        (x, sole.double()),
        (x, sole.clone().requires_grad_()),
    ):
        with pytest.raises(ValueError, match="Expected state"):
            feet._forward(state, points)
        with pytest.raises(ValueError, match="Expected state"):
            feet._vjp(state, points, y, dy)
    for bad in (y.T, y[:, :19], y[:1], y.double()):
        for output, cotangent in ((bad, dy), (y, bad), (bad, bad)):
            with pytest.raises(ValueError, match="cotangent"):
                feet._vjp(x, sole, output, cotangent)

    empty = x[:0].requires_grad_()
    out = feet._forward(empty, sole)
    assert out.shape == (0, 20)
    assert torch.autograd.grad(out.sum(), empty)[0].shape == empty.shape


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("owner", ["torch", "warp"])
def test_fused_feet_graph_replay(owner):
    wp = pytest.importorskip("warp")
    device = torch.device("cuda", torch.cuda.current_device())
    task = make_agent(
        device=device,
        dynamics_drive_error=True,
        dynamics_foot_support=True,
        dynamics_fused_feet=True,
    ).task
    sole = task._sole
    fused = task._fused_feet
    task.bind_drive_error(foot_support=True)  # Native reference.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # Preserve a padded row stride for both input and cotangent.
        x = torch.zeros(37, 74, device=device)[:, :71]
        x[:, 3] = 1
        x[:, 2] = torch.linspace(0.71, 0.87, len(x), device=device)
        x[:, 7] = 0.2
        x.requires_grad_()
        dy = torch.ones(len(x), 23, device=device)[:, :20]

        def evaluate():
            y = fused(x, sole)
            return y, torch.autograd.grad(y, x, dy)[0]

        evaluate()
        if owner == "torch":
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                y, grad = evaluate()
            replay = graph.replay
        else:
            warp_stream = wp.stream_from_torch(stream)
            with (
                wp.ScopedStream(warp_stream),
                wp.ScopedCapture(
                    stream=warp_stream, force_module_load=False
                ) as capture,
            ):
                y, grad = evaluate()

            def replay():
                wp.capture_launch(capture.graph, stream=warp_stream)

        for angle, scale in ((0.07, 1.0), (-0.12, -0.5)):
            with torch.no_grad():
                x[:, 13] = angle
                dy.fill_(scale)
            replay()
            ref = task._foot_support(x, sole)
            expected = torch.autograd.grad(ref, x, dy)[0]
            torch.testing.assert_close(y, ref, atol=5e-5, rtol=2e-5)
            assert (grad - expected).norm() < 5e-5 * expected.norm()
