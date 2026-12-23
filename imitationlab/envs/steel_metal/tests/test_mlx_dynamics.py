"""The MLX dynamics math and update against their PyTorch originals."""

import copy

import numpy as np
import pytest
import torch
from torch import nn

mx = pytest.importorskip("mlx.core")

from imitationlab.algorithms.common.model_based.mlx import dynamics as mlx_dynamics  # noqa: E402
from imitationlab.algorithms.common.model_based.muon import MuonAdam  # noqa: E402
from imitationlab.algorithms.common.model_based.networks import DynamicsModel  # noqa: E402
from imitationlab.algorithms.common.model_based.replay import rollout_mask  # noqa: E402
from imitationlab.envs.isaaclab.task_model import g1_math  # noqa: E402
from imitationlab.envs.isaaclab.task_model.g1_task import INCREMENT_FLOOR  # noqa: E402
from imitationlab.envs.isaaclab.task_model.mlx import G1DynamicsMath  # noqa: E402

WEIGHT = g1_math.drift_weight(4)


def _states(*shape, seed):
    g = torch.Generator().manual_seed(seed)
    state = torch.randn(*shape, 71, generator=g) * 0.5
    state[..., 2] += 0.8
    state[..., 3:7] = nn.functional.normalize(
        torch.randn(*shape, 4, generator=g), dim=-1
    )
    return state


def _window(batch, k, seed=0):
    g = torch.Generator().manual_seed(seed)
    state = _states(batch, 1, seed=seed).expand(batch, k + 1, 71).clone()
    for j in range(1, k + 1):  # small steps, as one control period apart
        state[:, j] = g1_math.integrate(
            state[:, j - 1], torch.randn(batch, 70, generator=g) * 0.02
        )
    valid = torch.rand(batch, k, generator=g) > 0.1
    return {
        "state": state,
        "next_state": state[:, 1:].clone(),
        "action": torch.randn(batch, k + 1, 29, generator=g),
        "context": torch.cat(
            (torch.ones(batch, 1), torch.randn(batch, 32, generator=g) * 0.01), -1
        )[:, None].expand(batch, k + 1, 33),
        "valid": valid,
    }


def _mlx_batch(win, k):
    return {
        "state": mx.array(win["state"].numpy()),
        "next_state": mx.array(win["next_state"].numpy()),
        "action": mx.array(win["action"][:, :k].numpy()),
        "context": mx.array(win["context"][:, 0].numpy()),
        "valid": mx.array(win["valid"].float().numpy()),
    }


@pytest.mark.parametrize("kind", ["muon", "adam"])
def test_update_matches_the_pytorch_dynamics_step(kind):
    torch.manual_seed(0)
    task, k, batch, mirror_rows, lr = G1DynamicsMath(), 4, 96, 48, 4e-4
    model = DynamicsModel(task.input_dim, 70, [64, 64, 64], structured=True)
    with torch.no_grad():  # a zero last layer would hide the hidden layers' gradients
        model.net[-1].weight.normal_(std=0.05)
    decay = 0.5
    state = mlx_dynamics.init_state(model.state_dict(), use_muon=kind == "muon")
    update = mlx_dynamics.make_update(
        task,
        window=k,
        mirror_rows=mirror_rows,
        adam_decay=decay,
        muon_group={"weight_decay": decay},
    )
    optim = (
        MuonAdam(model, [model.net], lr=lr, betas=(0.9, 0.999), weight_decay=decay)
        if kind == "muon"
        else torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay)
    )
    mirror, floor = g1_math.G1Mirror("cpu"), torch.tensor(INCREMENT_FLOOR)
    for step in range(3):
        win = _window(batch, k, seed=step)
        # ModelBasedLearner._fit_dynamics, mbrl.dynamics_structured, one batch.
        valid = win["valid"][:, 0]
        s0, s1 = win["state"][:, 0][valid], win["next_state"][:, 0][valid]
        a0, c0 = win["action"][:, 0][valid], win["context"][:, 0][valid]
        model.in_norm.update(
            torch.cat(
                (g1_math.invariant_features(s0), a0, g1_math.normalize_context(c0)), -1
            )
        )
        model.out_norm.update(g1_math.structured_targets(s0, s1, WEIGHT))
        model.inc_norm.update(g1_math.increment(s0, s1))
        scale = torch.maximum(model.inc_norm.std(), floor)
        mirrored = dict(win)
        for key, transform in (
            ("state", "state"),
            ("next_state", "state"),
            ("action", "joints"),
            ("context", "context"),
        ):
            x = win[key]
            mirrored[key] = torch.cat(
                (getattr(mirror, transform)(x[:mirror_rows]), x[mirror_rows:])
            )
        current, context, errors = (
            mirrored["state"][:, 0],
            mirrored["context"][:, 0],
            [],
        )
        for j in range(k):
            features = torch.cat(
                (
                    g1_math.invariant_features(current),
                    mirrored["action"][:, j],
                    g1_math.normalize_context(context),
                ),
                -1,
            )
            current = g1_math.structured_integrate(current, model(features), WEIGHT)
            errors.append(g1_math.state_error(current, mirrored["next_state"][:, j]))
        mask = rollout_mask(win, k)
        per = (torch.stack(errors, 1) / scale).square().mean(-1)
        loss = (per * mask).sum() / mask[:, 0].sum().clamp_min(1.0)
        optim.zero_grad()
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(model.net.parameters(), 1.0)
        optim.step()

        state, metrics = update(state, _mlx_batch(win, k), mx.array(lr))
        mx.eval(state, metrics)
        np.testing.assert_allclose(
            float(metrics["dynamics/loss"]), float(loss.detach()), rtol=2e-4
        )
        np.testing.assert_allclose(
            float(metrics["dynamics/grad_norm"]), float(grad_norm), rtol=2e-3
        )
    ours = mlx_dynamics.to_state_dict(state)
    muon = set(state["muon"])
    assert muon == ({"net.3.weight", "net.6.weight"} if kind == "muon" else set())
    for name, value in model.state_dict().items():
        if name.endswith("frozen"):
            continue
        theirs = value.double().numpy()
        if "norm" in name:
            np.testing.assert_allclose(
                ours[name], theirs, rtol=1e-4, atol=1e-6, err_msg=name
            )
            continue
        # Adam's first steps are +-lr whatever the gradient's size, so an entry
        # whose gradient is rounding noise may step the other way, and
        # torch.optim.Muon orthogonalizes in bfloat16. Every entry stays within
        # the three steps taken; nearly all agree closely.
        difference = np.abs(ours[name] - theirs)
        assert difference.max() <= 3 * lr * (0.2 * 8 if name in muon else 1) * 1.01, (
            name
        )
        assert (difference < 5e-5).mean() > (0.5 if name in muon else 0.97), name


def test_nonfinite_gradient_leaves_the_model_unchanged():
    task = G1DynamicsMath()
    model = DynamicsModel(task.input_dim, 70, [32, 32, 32], structured=True)
    state = mlx_dynamics.init_state(model.state_dict())
    update = mlx_dynamics.make_update(
        task,
        window=2,
        mirror_rows=0,
        compiled=False,
        adam_decay=0.2,
        muon_group={"weight_decay": 0.2},
    )
    batch = _mlx_batch(_window(8, 2), 2)
    state, _ = update(state, batch, mx.array(1e-3))
    batch["next_state"] = batch["next_state"] * float("nan")
    new, metrics = update(state, batch, mx.array(1e-3))
    assert not np.isfinite(float(metrics["dynamics/grad_norm"]))
    for group in ("params", "muon", "adam_m", "adam_v", "adam_t"):
        for name, value in state[group].items():
            np.testing.assert_array_equal(np.array(new[group][name]), np.array(value))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
@pytest.mark.parametrize("kind", ["muon", "adam"])
def test_hybrid_model_trains_the_pytorch_module_in_place_and_resumes(kind):
    torch.manual_seed(0)
    task, k = G1DynamicsMath(), 3
    model = DynamicsModel(task.input_dim, 70, [32, 32, 32], structured=True)
    with torch.no_grad():
        model.net[-1].weight.normal_(std=0.05)
    for layer in (model.in_norm, model.out_norm, model.inc_norm):
        layer.count = layer.count.long()  # as the learner stores it on MPS
    model = model.to("mps")
    before = {name: value.clone() for name, value in model.state_dict().items()}
    options = {"window": k, "mirror_rows": 8}
    optimizer = (
        MuonAdam(model, [model.net], lr=4e-4, betas=(0.9, 0.999))
        if kind == "muon"
        else torch.optim.AdamW(model.parameters(), lr=4e-4)
    )
    hybrid = mlx_dynamics.HybridDynamicsModel(
        model, task, optimizer=optimizer, **options
    )
    win = {name: value.to("mps") for name, value in _window(32, k).items()}
    first = hybrid.step_many([win])
    assert torch.isfinite(first["dynamics/loss"]) and first["dynamics/grad_norm"] > 0
    ours = mlx_dynamics.to_state_dict(hybrid.state)
    for name, value in model.state_dict().items():
        if name.endswith("frozen"):
            continue
        np.testing.assert_allclose(value.cpu().double().numpy(), ours[name], rtol=1e-6)
        assert not torch.equal(value, before[name]), name
    assert int(model.out_norm.count) == int(win["valid"][:, 0].sum())
    # A model rebuilt from the module and the saved moments continues identically.
    hybrid.export_optimizer()
    resumed = mlx_dynamics.HybridDynamicsModel(
        model, task, optimizer=optimizer, **options
    )
    stacked = {
        key: torch.stack([v, v]) for key, v in hybrid._window_tensors(win).items()
    }
    batched = hybrid.step_many(stacked)
    separate = [resumed.step_many([win]), resumed.step_many([win])]
    for key, values in batched.items():
        torch.testing.assert_close(
            values, torch.cat([m[key] for m in separate]), rtol=0, atol=0
        )


def test_exact_counts_and_freeze_across_compiled_updates():
    task, k = G1DynamicsMath(), 2
    model = DynamicsModel(task.input_dim, 70, [16, 16, 16], structured=True)
    start = 2**24 + 1
    for norm in (model.in_norm, model.inc_norm, model.out_norm):
        norm.count.fill_(start)
        norm.count = norm.count.long()
    model.to("mps")
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4)
    hybrid = mlx_dynamics.HybridDynamicsModel(
        model,
        task,
        optimizer=optimizer,
        window=k,
        mirror_rows=0,
        norm_freeze_samples=start + 3,
    )
    win = {name: value.to("mps") for name, value in _window(4, k).items()}
    win["valid"].zero_()
    hybrid.step_many([win])
    assert model.out_norm.count.item() == start and not model.out_norm.frozen.item()
    win["valid"][:2] = True
    hybrid.step_many([win, win, win])
    for name in ("out_norm", "in_norm", "inc_norm"):
        norm = getattr(model, name)
        assert norm.count.dtype == torch.int64 and norm.count.item() == start + 4
        assert norm.frozen.item()
        saved = model.state_dict()[f"{name}.count"]
        assert saved.device.type == "cpu" and saved.dtype == torch.float64
        assert saved.item() == start + 4


def test_collection_norm_ownership_and_terminal_mask():
    task, k = G1DynamicsMath(), 3
    model = DynamicsModel(task.input_dim, 70, [16, 16, 16], structured=True)
    for norm in (model.in_norm, model.inc_norm, model.out_norm):
        norm.count = norm.count.long()
    model.to("mps")
    hybrid = mlx_dynamics.HybridDynamicsModel(
        model,
        task,
        optimizer=torch.optim.AdamW(model.parameters()),
        norm_from_collection=True,
        window=k,
        mirror_rows=2,
    )
    win = {name: value.to("mps") for name, value in _window(4, k).items()}
    win["valid"].fill_(True)
    win["ended"] = torch.eye(4, k, device="mps", dtype=torch.float32).bool()
    mask = rollout_mask(win, k)
    for j in (1, 2):
        for norm in (model.in_norm, model.inc_norm):
            norm.count.fill_(2**24 + j)
            norm.mean.fill_(0.01 * j)
        metrics = hybrid.step_many([win, win])
        for name in ("in_norm", "inc_norm"):
            assert getattr(model, name).count.item() == 2**24 + j
            assert int(hybrid.state["norms"][name]["count"]) == 2**24 + j
            assert float(hybrid.state["norms"][name]["mean"][0]) == pytest.approx(
                0.01 * j
            )
        assert model.out_norm.count.item() == 8 * j
        torch.testing.assert_close(
            metrics["dynamics/terminal_frac"],
            ((mask * win["ended"]).sum() / mask.sum()).expand(2),
        )
        torch.testing.assert_close(
            metrics["dynamics/valid_window_frac"], mask[:, -1].mean().expand(2)
        )


@pytest.mark.parametrize("kind", ["adam", "muon"])
def test_native_optimizer_roundtrip_with_unequal_steps_and_decay(kind):
    task = G1DynamicsMath()
    model = DynamicsModel(task.input_dim, 70, [16, 16, 16], structured=True)
    for norm in (model.in_norm, model.inc_norm, model.out_norm):
        norm.count = norm.count.long()
    model.to("mps")

    def optimizer():
        return (
            MuonAdam(model, [model.net], lr=0.002, weight_decay=0.04)
            if kind == "muon"
            else torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.04)
        )

    native = optimizer()
    for p in model.parameters():
        p.grad = torch.full_like(p, 0.02)
    native.step()
    adam = native.adam if kind == "muon" else native
    for index, entry in enumerate(adam.state.values()):
        entry["step"].fill_(index + 3)
    hybrid = mlx_dynamics.HybridDynamicsModel(
        model, task, optimizer=native, window=2, mirror_rows=0
    )
    before = {p: t["step"].item() for p, t in adam.state.items()}
    win = {k: v.to("mps") for k, v in _window(4, 2).items()}
    hybrid.step_many([win, win])
    hybrid.export_optimizer()
    for p, entry in adam.state.items():
        assert entry["step"].item() == before[p] + 2
    resumed = optimizer()
    for p in model.parameters():
        p.grad = torch.full_like(p, 0.01)
    initial = {p: p.detach().clone() for p in model.parameters()}
    # Both optimizer states now take the same native step.
    resumed.load_state_dict(copy.deepcopy(native.state_dict()))
    native.step()
    expected = [p.detach().clone() for p in model.parameters()]
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(initial[p])
    resumed.step()
    for p, oracle in zip(model.parameters(), expected, strict=True):
        torch.testing.assert_close(p, oracle, rtol=0, atol=0)


def test_batch_handoff_fences_and_evaluates_once(monkeypatch):
    from unittest.mock import Mock

    task = G1DynamicsMath()
    model = DynamicsModel(task.input_dim, 70, [16, 16, 16], structured=True)
    for norm in (model.in_norm, model.inc_norm, model.out_norm):
        norm.count = norm.count.long()
    model.to("mps")
    win = {k: v.to("mps") for k, v in _window(4, 2).items()}
    hybrid = mlx_dynamics.HybridDynamicsModel(
        model,
        task,
        optimizer=torch.optim.AdamW(model.parameters()),
        window=2,
        mirror_rows=0,
    )
    sync, evaluate = Mock(wraps=torch.mps.synchronize), Mock(wraps=mx.eval)
    monkeypatch.setattr(torch.mps, "synchronize", sync)
    monkeypatch.setattr(mx, "eval", evaluate)
    batch = {k: torch.stack([v] * 3) for k, v in hybrid._window_tensors(win).items()}
    bridge = Mock(wraps=mx.from_dlpack)
    monkeypatch.setattr(mx, "from_dlpack", bridge)
    metrics = hybrid.step_many(batch)
    assert bridge.call_count == len(batch)
    sync.assert_called_once_with()
    evaluate.assert_called_once()
    assert all(v.shape == (3,) and v.device.type == "mps" for v in metrics.values())


def test_bf16_eight_step_fit_and_forward():
    import statistics
    import time

    torch.manual_seed(42)
    task = G1DynamicsMath()
    model = DynamicsModel(task.input_dim, 70, [64] * 3, structured=True)
    with torch.no_grad():
        model.net[-1].weight.normal_(std=0.002)
    initial = mlx_dynamics.init_state(model.state_dict())
    x = torch.randn(32, task.input_dim)

    # Explicit CUDA-autocast boundaries; works on the local CPU oracle.
    def oracle(x):
        z = model.in_norm(x)
        for layer in model.net:
            if isinstance(layer, nn.Linear):
                z = nn.functional.linear(
                    z.bfloat16(), layer.weight.bfloat16(), layer.bias.bfloat16()
                ).float()
            else:
                z = layer(z)
        return z * model.out_norm.std() + model.out_norm.mean

    def predict(x):
        return mlx_dynamics.forward(initial["params"], initial["norms"], x, bf16=True)

    expected = oracle(x)
    np.testing.assert_allclose(
        np.array(predict(mx.array(x.numpy()))),
        expected.detach().numpy(),
        atol=3e-4,
        rtol=0.015,
    )
    win = _window(32, 8)
    batch = _mlx_batch(win, 8)
    s = win["state"][:, 0]
    ms = mx.array(s.numpy())
    for j in range(8):
        a, c = win["action"][:, j], win["context"][:, 0]
        inp = torch.cat(
            (g1_math.invariant_features(s), a, g1_math.normalize_context(c)), dim=-1
        )
        s = g1_math.structured_integrate(s, oracle(inp), WEIGHT)
        ms = task.structured_integrate(
            ms,
            predict(task.dynamics_input(ms, batch["action"][:, j], batch["context"])),
        )
    np.testing.assert_allclose(np.array(ms), s.detach().numpy(), atol=2e-3, rtol=0.015)

    for bf16 in (False, True):
        state = initial
        step = mlx_dynamics.make_update(task, window=8, mirror_rows=16, bf16=bf16)
        times = []
        for _ in range(4):
            start = time.perf_counter()
            state, metrics = step(state, batch, mx.array(0.0004))
            mx.eval(state, metrics)
            times.append(time.perf_counter() - start)
        assert (
            np.isfinite(float(metrics["dynamics/grad_norm"]))
            and float(metrics["dynamics/grad_norm"]) > 0
        )
        assert all(int(n) == 4 for n in state["adam_t"].values())
        assert all(
            v.dtype == mx.float32
            for k in ("params", "adam_m", "adam_v", "muon")
            for v in state[k].values()
        )
        assert not mx.array_equal(
            state["params"]["net.0.weight"], initial["params"]["net.0.weight"]
        ).item()
        print(f"compiled W8 bf16={bf16}: {statistics.median(times[1:]) * 1000:.2f} ms")
