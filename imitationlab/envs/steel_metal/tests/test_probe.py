"""First-failure focus, deterministic resets and continuation of a Steel sweep."""

import os

import pytest
import torch

from imitationlab.algorithms.common.model_based.config import ModelBasedConfig
from imitationlab.envs.isaaclab.task_model.g1_math import G1ReferenceLibrary
from imitationlab.envs.steel_metal.g1 import SteelG1Env


pytestmark = pytest.mark.skipif(
    not os.getenv("STEEL_METAL_LIB") or not torch.backends.mps.is_available(),
    reason="requires local SteelC and Metal",
)


@pytest.fixture
def env():
    rows = torch.zeros(203, 36)
    rows[:, 0] = torch.arange(len(rows)) / 100
    rows[:, 2:4] = 1
    library = G1ReferenceLibrary.from_qpos(rows, [203], device="mps")
    env = SteelG1Env(library, 2, training=True, seed=42, contact_refresh_substeps=4)
    try:
        yield env
    finally:
        env.close()


def options(cap=0, **kw):
    return ModelBasedConfig(
        eprobe_share=0.25,
        eprobe_start=2,
        eprobe_every=2,
        eprobe_tile=50,
        eprobe_win=0,
        eprobe_lead_min=1,
        eprobe_lead_max=1,
        eprobe_max_worlds=cap,
        **{"eprobe_async": 0, "eprobe_graph": False, **kw},
    )


def test_probe_rejects_unsupported_modes(env):
    for kw in ({"eprobe_async": 1}, {"eprobe_graph": True}):
        with pytest.raises(ValueError, match="eprobe_async=0"):
            env.make_eval_probe(options(**kw), None)
    env.g1_skill = object()
    with pytest.raises(ValueError, match="explicit"):
        env.make_eval_probe(options(), None)


@pytest.mark.parametrize("cap", [0, 2])
def test_sweep_attribution_and_resume(env, cap, monkeypatch):
    class Policy(torch.nn.Module):
        in_keys = [("state", "reference_cursor")]

        def module(self, cursor):
            action = cursor.new_zeros(len(cursor), 29)
            action[0] = torch.nan
            return action

    def build(*_):
        torch.rand(2)  # actor construction normally draws CPU weights
        return Policy()

    from imitationlab.envs.steel_metal import probe as probe_module

    monkeypatch.setattr(probe_module, "deployed_policy", build)
    cpu_rng, gpu_rng = torch.get_rng_state(), torch.mps.get_rng_state()
    probe = env.make_eval_probe(options(cap), None)
    try:
        assert probe.num_worlds == (cap or 5)
        starts = []

        def step(pe, action):
            # World 0 fails on its action. Others terminate on the first transition.
            # Tiles at multiples of 50 start on the previous bin's last frame.
            assert pe.g1_library is env.g1_library and pe.contact_refresh_substeps == 4
            assert not pe.training and not pe.randomize_context
            starts.append(pe.frame.clone())
            ref = pe.g1_library.ref_state(pe.rank, pe.frame)
            torch.testing.assert_close(pe.states[:, -1, 0], ref[:, 0])
            assert action.isfinite().all()
            pe.frame += 1
            return pe.observation(), None, pe.ids != 0, pe.ids < 0, {}

        monkeypatch.setattr(SteelG1Env, "step", step)
        probe.tick(1, lambda: pytest.fail("off-cadence payload"))

        def payload():
            return {"policy_state_dict": {}}

        probe.tick(2, payload)
        assert len(starts) == 1
        torch.testing.assert_close(starts[0], (probe.tiles - 1).clamp_min(0))
        assert starts[0].max() > 0
        sampler = env.g1_reset_sampler
        bins = sampler.bin_ids(probe.ranks, starts[0])
        counts = torch.bincount(bins.cpu(), minlength=sampler.num_bins).float()
        if cap:
            counts = (counts > 0).float() * (1 - probe.focus.decay)
        torch.testing.assert_close(probe.focus.counts.cpu(), counts)
        torch.testing.assert_close(sampler.focus_q.cpu(), counts / counts.sum())
        assert sampler.focus_share.item() == 0.25
        metrics = probe.log_metrics()
        assert metrics["eprobe/failures"] == probe.num_worlds
        assert metrics["eprobe/pass_rate"] == 0 and metrics["eprobe/steps"] == 1
        assert torch.equal(cpu_rng, torch.get_rng_state())
        assert torch.equal(gpu_rng, torch.mps.get_rng_state())

        snapshot = probe.state_dict()
        probe.tick(4, payload)
        expected = probe.state_dict()
        if cap:
            assert not torch.isin(starts[0], starts[1]).any()
        probe.load_state_dict(snapshot)
        assert probe.log_metrics() == metrics
        torch.testing.assert_close(probe.focus.counts.cpu(), counts)
        assert torch.equal(probe.generator.get_state(), snapshot["probe_lead_rng"])
        probe.tick(4, payload)
        torch.testing.assert_close(starts[1], starts[2])
        actual = probe.state_dict()
        for key in ("eprobe_fail", "eprobe_focus", "probe_lead_rng"):
            assert torch.equal(actual[key], expected[key])
        assert probe.log_metrics()["eprobe/sweeps"] == 2
    finally:
        probe.close()


def test_retired_worlds_cannot_charge_a_later_failure(env, monkeypatch):
    from types import SimpleNamespace

    probe = env.make_eval_probe(options(), None)
    try:
        from imitationlab.envs.steel_metal import probe as probe_module

        policy = SimpleNamespace(
            in_keys=[("state", "reference_cursor")],
            module=lambda cursor: cursor.new_ones(len(cursor), 29),
            load_state_dict=lambda _: None,
        )
        monkeypatch.setattr(probe_module, "deployed_policy", lambda *_: policy)
        step_idx = 0

        def step(pe, action):
            nonlocal step_idx
            step_idx += 1
            pe.frame += 1
            if step_idx == 4:
                # The last tile reached clip end on step 3.
                assert not action[-1].any()
                assert action[1:-1].all() and not action[0].any()
            term = (pe.ids == 0) | (step_idx >= 4)
            return pe.observation(), None, term, torch.zeros_like(term), {}

        monkeypatch.setattr(SteelG1Env, "step", step)
        probe.tick(2, lambda: {"policy_state_dict": {}})
        assert step_idx == 4 and probe.log_metrics()["eprobe/failures"] == 4
        assert probe.log_metrics()["eprobe/pass_rate"] == pytest.approx(0.2)
    finally:
        probe.close()


def test_transient_solver_lifetime(env, monkeypatch):
    import weakref
    from types import SimpleNamespace

    from imitationlab.envs.steel_metal import probe as probe_module

    solvers = []
    closed = []
    original_close = SteelG1Env.close

    def create(*args, **kwargs):
        torch.rand(1)
        pe = SteelG1Env(*args, **kwargs)
        solvers.append(weakref.ref(pe.physics.sim))
        return pe

    def close(pe):
        closed.append(pe is not env)
        original_close(pe)

    def build(*args):
        torch.rand(1)
        if len(solvers) == 2:
            raise ValueError("bad policy")
        return SimpleNamespace(
            env=args[0],
            in_keys=[("state", "reference_cursor")],
            module=lambda cursor: cursor.new_full((len(cursor), 29), torch.nan),
        )

    monkeypatch.setattr(probe_module, "SteelG1Env", create)
    monkeypatch.setattr(SteelG1Env, "close", close)
    monkeypatch.setattr(probe_module, "deployed_policy", build)
    probe = env.make_eval_probe(options(cap=2), None)
    probe.tick(1, dict)
    assert not solvers
    rng = torch.get_rng_state()
    probe.tick(2, dict)
    assert closed == [True] and solvers[0]() is None
    with pytest.raises(ValueError, match="bad policy"):
        probe.tick(4, dict)
    assert closed == [True, True] and solvers[1]() is None
    assert torch.equal(rng, torch.get_rng_state())
    probe.close()
    probe.close()
