"""Fixed G1 reset probabilities from repeated raw-start episodes."""

import hashlib
from pathlib import Path
import re

import numpy as np
import torch

from imitationlab.data_tools.reference_arrays.schema import SIDECAR_NAME
from imitationlab.envs.isaaclab.motion.adaptive import BIN_FRAMES, AdaptiveResetSampler

from .bank import LoadedG1Bank


def install_reset_focus(
    sampler: AdaptiveResetSampler,
    bank: LoadedG1Bank,
    path: str,
    share: float,
    *,
    start: str = "previous",
) -> None:
    """Install a raw-start screen before graph capture. Resume restores live statistics separately."""
    manifest = Path(bank.source_path) / SIDECAR_NAME
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    with np.load(Path(path).expanduser(), allow_pickle=False) as screen:
        required = {
            "bank",
            "manifest",
            "rank",
            "steps",
            "failed",
            "start_gap",
            "checkpoint",
        }
        if missing := required.difference(screen.files):
            raise ValueError(f"reset_focus_file missing {sorted(missing)}.")
        gap = screen["start_gap"]
        if gap.ndim or gap.item() != 0.0:
            raise ValueError("reset_focus_file requires a raw-start training screen.")
        checkpoint = screen["checkpoint"]
        if checkpoint.ndim or not re.fullmatch(r"[a-f0-9]{64}", str(checkpoint.item())):
            raise ValueError("reset_focus_file requires a checkpoint SHA256.")
        for key, expected in (("bank", bank.persist_id), ("manifest", digest)):
            value = screen[key]
            if value.ndim or not expected or value.item() != expected:
                raise ValueError(
                    f"reset_focus_file {key} differs from the packed bank."
                )
        rank, steps, failed = screen["rank"], screen["steps"], screen["failed"]

    if (
        rank.ndim != 1
        or steps.shape != rank.shape
        or failed.shape != rank.shape
        or rank.dtype.kind not in "iu"
        or steps.dtype.kind not in "iu"
        or failed.dtype != np.bool_
    ):
        raise ValueError(
            "reset_focus_file needs equal-length integer rank and steps vectors and boolean failed."
        )
    lengths = sampler.lengths.cpu().numpy()
    if np.any(rank >= len(lengths)) or np.any(rank < 0):
        raise ValueError("reset_focus_file rank outside the bank.")
    if np.any(steps < 1) or np.any(steps >= lengths[rank]):
        raise ValueError("reset_focus_file steps outside the clip transitions.")
    _, counts = np.unique(rank, return_counts=True)
    if not counts.size or counts.min() != counts.max():
        raise ValueError("reset_focus_file needs equal trials per screened rank.")

    # A reference reset near a fall can erase the preceding tracking error.
    # Start in the first bin to let it develop along the natural approach.
    bins = sampler.bin_offsets.cpu().numpy()[rank[failed]]
    if start == "previous":
        # Step t ends on the transition from frame t-1.
        bins += ((steps[failed].astype(np.int64) - 1) // BIN_FRAMES - 1).clip(min=0)
    elif start != "first":
        raise ValueError("Expected a first or previous bin for reset focus.")
    votes = torch.bincount(torch.from_numpy(bins), minlength=sampler.num_bins)
    if sampler.bin_keep is not None:
        votes.masked_fill_(~sampler.bin_keep.cpu(), 0)
    if not votes.any():
        raise ValueError("reset_focus_file has no failures on eligible clips.")
    sampler.enable_focus()
    sampler.set_focus((votes / votes.sum()).to(sampler.device), share)
