"""The environment half of the training-log contract, without a simulator.

``test_mdp2_g1.py`` checks that a running env publishes the entries it declares.
"""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import torch

from imitationlab.envs.isaaclab.contracts import (
    REQUIRED_ENV_LOG_ENTRIES,
    tracking_failed_share,
)
from imitationlab.envs.isaaclab.envs.torchrl_adapter import IsaacLabWrapper


def test_the_consumers_read_these_exact_names():
    assert set(REQUIRED_ENV_LOG_ENTRIES) == {
        "Metrics/reference/mpjpe_l_mm",
        "Metrics/reference/mpjpe_g_mm",
        "Episode_Termination/time_out",
        "Episode_Termination/reference_finished",
        "Episode_Termination/tracking_failed",
    }


def test_failure_share_counts_an_env_once_and_skips_success_terms():
    # Terms: time_out, reference_finished, anchor_pos, ee_body_pos.
    failure_terms = torch.tensor([False, False, True, True])
    dones = torch.tensor(
        [
            [True, False, False, False],  # timed out
            [False, True, False, False],  # finished the clip
            [False, False, True, True],  # two failure terms on one step
            [False, False, False, True],  # one failure term
        ]
    )
    assert tracking_failed_share(dones, failure_terms).item() == 0.5


def test_the_wrapper_forwards_the_declaration_and_live_scalars():
    wrapper = IsaacLabWrapper.__new__(IsaacLabWrapper)
    live = {"TrainHealth/x": torch.tensor(1.0)}
    base = SimpleNamespace(
        required_log_entries=REQUIRED_ENV_LOG_ENTRIES, extras={"log": live}
    )
    wrapper.__dict__["_env"] = base
    wrapper.__dict__["log_infos"] = deque(maxlen=1)
    assert wrapper.required_log_entries == REQUIRED_ENV_LOG_ENTRIES
    assert wrapper.live_log_metrics() == live
