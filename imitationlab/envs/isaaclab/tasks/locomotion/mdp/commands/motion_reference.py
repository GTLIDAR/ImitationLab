"""Motion bank, episode cursor and sampled or prescribed starts."""

import torch

from imitationlab.envs.isaaclab.motion import episode_frame
from imitationlab.envs.isaaclab.motion.sampling import sample_adaptive_starts

from ..kinematics import make_reference
from .bank import load_g1_reference_library, resolve_excluded_ranks

#: Above this many bank rows the reference bodies are computed by forward
#: kinematics instead of being held in a 252-float-per-row device table.
MAX_BODY_TABLE_ROWS = 50_000


def load_bank(cfg, n, device):
    data = cfg.data
    arrays = data.reference_arrays_dir
    if arrays is None and data.manifest is None:
        raise ValueError(
            "Set env.data.manifest or env.data.reference_arrays_dir to the "
            "reference clips."
        )
    mapped = cfg.library_host_mapped
    if cfg.motion_storage == "windowed" and torch.device(device).type == "cpu":
        mapped = False
    return load_g1_reference_library(
        manifest=None if arrays is not None else data.manifest,
        reference_arrays_dir=arrays,
        clips=data.clips,
        takes=data.takes,
        persist_id=data.persist_id if arrays is not None else None,
        device=device,
        num_envs=n,
        library_host_mapped=mapped,
        library_env_window=cfg.library_env_window,
        library_managed=cfg.library_managed,
        library_host_shared=cfg.library_host_shared,
        library_shared_file=cfg.library_shared_file or "",
    )


class G1Reference:
    """Frame is derived from episode length. Only reset and explicit edits change starts."""

    window = None

    def table_indices(self, rank):
        return rank if self.window is None else self.window_rank

    def __init__(self, bank, cfg, n, device, *, seed):
        self.device = device
        self.motion_names = tuple(bank.motion_names)

        def zeros(*shape, dtype=torch.float32):
            return torch.zeros(shape, device=device, dtype=dtype)

        self.seed = seed
        self.pinned_rank = zeros(n)
        self.pinned_start = zeros(n)
        self.reset_counter = zeros(n, dtype=torch.int32)
        self.env_index = torch.arange(n, device=device)
        self.length = bank.library.length.to(device=device, dtype=torch.long)

        self.window = getattr(bank.library, "env_window", None)
        if self.window is not None:
            self.window_rank = self.env_index.float()
        large = (
            self.window is not None
            or bank.library.host_mapped
            or bank.library.managed
            or bank.library.num_rows > MAX_BODY_TABLE_ROWS
        )
        self.table = make_reference(
            bank.library, body_table=not large, window=self.window
        )

        self.explicit = None
        self.pinned = bool(cfg.pinned_reset)
        self.write_pinned(cfg.pinned_ranks, cfg.pinned_start_frame)

    def make_sampler(self, cfg):
        sampler = cfg.sampler(
            self.length,
            num_envs=len(self.env_index),
            discount=cfg.reset_discount,
            fail_share=cfg.reset_fail_share,
            fail_decay=cfg.reset_fail_decay,
            fail_early_share=cfg.reset_fail_early_share,
            fail_at_bin_exit=cfg.reset_fail_at_bin_exit,
            uniform_bins=cfg.reset_uniform_bins,
            distributed=cfg.distributed_reference_sampling,
        )
        excluded = resolve_excluded_ranks(
            self.motion_names, cfg.reset_exclude_names_file or ""
        )
        if excluded:
            sampler.exclude(torch.tensor(excluded, device=self.device))
        return sampler

    def frame(self, length, rank, start):
        """The native counter has already advanced at evaluation and is zero on reset."""
        last = self.length[rank.long()] - 1
        frame = episode_frame(start.int(), length, last)
        if self.window is not None:
            self.window.advance(rank, frame)
        return frame.float()

    def write_pinned(self, ranks, start_frame):
        clips = int(self.length.numel())
        if int(start_frame) < 0:
            raise ValueError("pinned_start_frame must not be negative.")
        if ranks is None:
            chosen = self.env_index % clips
        else:
            values = torch.as_tensor(list(ranks), device=self.device, dtype=torch.long)
            if values.numel() == 0 or bool(((values < 0) | (values >= clips)).any()):
                raise ValueError(f"Pinned ranks must lie in [0, {clips}).")
            chosen = values[self.env_index % values.numel()]
        self.pinned_rank.copy_(chosen)
        self.pinned_start.copy_(
            torch.clamp(self.length[chosen] - 1, max=int(start_frame))
        )

    def draw_starts(self, mask, sampler):
        """Ranks, start frames and return bins of the episodes starting now."""

        if self.explicit is not None:
            ranks, frames = self.explicit
        elif self.pinned:
            ranks = self.pinned_rank.long()
            frames = self.pinned_start.long()
        else:
            return sample_adaptive_starts(
                sampler, mask, self.seed, self.env_index, self.reset_counter
            )
        return ranks, frames, sampler.bin_ids(ranks, frames)


def publish_reference(mask, rank, start, command):
    command[:, 0].copy_(torch.where(mask, rank, command[:, 0]))
    command[:, 1].copy_(torch.where(mask, start, command[:, 1]))


def frame(reference, length, cache):
    return cache["reference"].frame(length, reference[:, 0], reference[:, 1])
