"""G1 reset distributions from a repeated raw-start screen."""

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from imitationlab.data_tools.reference_arrays.schema import SIDECAR_NAME
from imitationlab.envs.isaaclab.motion.adaptive import AdaptiveResetSampler
from imitationlab.envs.isaaclab.tasks.locomotion.mdp.commands.reset_focus import (
    install_reset_focus,
)


@pytest.fixture
def screen(tmp_path):
    manifest = b"test bank"
    (tmp_path / SIDECAR_NAME).write_bytes(manifest)
    bank = SimpleNamespace(source_path=tmp_path, persist_id="test")
    path = tmp_path / "screen.npz"
    sampler = AdaptiveResetSampler(
        torch.tensor([125, 125]), num_envs=4, uniform_bins=True, fail_share=0.25
    )

    def write(*, start="previous", **overrides):
        fields = dict(
            bank="test",
            manifest=hashlib.sha256(manifest).hexdigest(),
            checkpoint="a" * 64,
            start_gap=0.0,
            rank=[0, 1, 0, 1],
            steps=[101, 1, 124, 100],
            failed=[True, True, False, True],
        )
        np.savez(path, **(fields | overrides))
        install_reset_focus(sampler, bank, path, 0.5, start=start)

    return sampler, write


def test_frequency_weighted_previous_bins_survive_restore(screen):
    sampler, write = screen
    assert sampler.focus_q is None
    state = sampler.state_dict()
    state["bin_fail"][1] = 1
    write()
    sampler.load_state_dict(state)
    # Step 101 lands in bin two. Steps 1 and 100 both target the second clip's first bin.
    prior = torch.tensor([0, 1, 0, 2, 0, 0]) / 3
    torch.testing.assert_close(sampler.focus_q, prior)
    base = torch.full((6,), 0.75 / 6)
    base[0] += 0.25
    torch.testing.assert_close(sampler.sampling_probabilities(), (base + prior) / 2)
    _, _, bins = sampler.sample_masked(
        torch.tensor([0.0, 0.2, 0.6, 0.99]), torch.zeros(4), torch.tensor(True)
    )
    assert bins.tolist() == [0, 1, 3, 5]


def test_first_bin_preserves_failure_frequencies_and_online_counts(screen):
    sampler, write = screen
    state = sampler.state_dict()
    state["bin_fail"][1] = 1
    write(start="first")
    sampler.load_state_dict(state)
    prior = torch.tensor([1, 0, 0, 2, 0, 0]) / 3
    torch.testing.assert_close(sampler.focus_q, prior)
    assert sampler.bin_fail[1] == 1
    # Every bin keeps its ordinary share, including bins with no votes.
    assert (sampler.sampling_probabilities() > 0).all()


def test_excluded_clip_contributes_no_votes(screen):
    sampler, write = screen
    sampler.exclude(torch.tensor([1]))
    write()
    assert sampler.focus_q.tolist() == [0, 1, 0, 0, 0, 0]
    with pytest.raises(ValueError, match="eligible"):
        write(failed=[False, True, False, True])


@pytest.mark.parametrize(
    "invalid",
    [
        dict(bank="other"),
        dict(start_gap=0.01),
        dict(start_gap=[0.0]),
        dict(checkpoint="wrong"),
        dict(bank=["test"]),
        dict(manifest="stale"),
        dict(rank=[-1, 1, 0, 1]),
        dict(rank=[0, 2, 0, 1]),
        dict(rank=[0, 0, 0, 1]),
        dict(steps=[101.0, 1.0, 124.0, 100.0]),
        dict(steps=[0, 1, 124, 100]),
        dict(steps=[125, 1, 124, 100]),
        dict(failed=[1, 1, 0, 1]),
        dict(failed=[True]),
        dict(steps=[[101, 1, 124, 100]]),
    ],
)
def test_invalid_screen(screen, invalid):
    sampler, write = screen
    with pytest.raises(ValueError, match="reset_focus_file"):
        write(**invalid)
    assert sampler.focus_q is None


def test_focus_config_and_probe_ownership():
    pytest.importorskip("isaaclab_experimental.mdp2")
    from imitationlab.envs.isaaclab.tasks.locomotion.config.g1.g1_env_cfg import (
        ImitationG1EnvCfg,
    )
    from imitationlab.envs.isaaclab.tasks.locomotion.interface import G1Interface

    cfg = ImitationG1EnvCfg()
    cfg.data.reference_arrays_dir = "bank"
    cfg.reset_focus_file = "screen.npz"
    with pytest.raises(ValueError, match="reset_focus"):
        cfg.resolve()
    cfg.reset_focus_share = 0.01
    cfg.reset_focus_start = "last"
    with pytest.raises(ValueError, match="reset_focus_start"):
        cfg.resolve()
    cfg.reset_focus_start = "first"
    cfg.resolve()
    with pytest.raises(ValueError, match="eprobe_share"):
        G1Interface.make_eval_probe(SimpleNamespace(cfg=cfg, g1_skill=None), None, None)
    cfg.pinned_reset = True
    with pytest.raises(ValueError, match="reset_focus"):
        cfg.resolve()
    cfg.pinned_reset = False
    cfg.data.clips = ["reordered"]
    with pytest.raises(ValueError, match="reset_focus"):
        cfg.resolve()
