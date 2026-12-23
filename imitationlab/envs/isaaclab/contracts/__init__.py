# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Env-free shared data contracts for the imitation tasks.

Modules here define schemas that the live simulation env and offline
dataset/evaluation tooling must agree on byte-for-byte (tracking metrics, log
entries, reset statistics). They deliberately import only torch -- no Isaac Sim,
no scene -- so contract tests run without a simulator and offline builders
share the exact code path the env uses.
"""

from .tracking_metrics import mpjpe_local_global
from .training_log import (
    REQUIRED_ENV_LOG_ENTRIES,
    TRACKING_FAILED_ENTRY,
    tracking_failed_share,
    tracking_failure_term_mask,
)

__all__ = [
    "mpjpe_local_global",
    "REQUIRED_ENV_LOG_ENTRIES",
    "TRACKING_FAILED_ENTRY",
    "tracking_failed_share",
    "tracking_failure_term_mask",
]
