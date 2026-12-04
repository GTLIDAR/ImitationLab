"""Execution sizes and training recipes for local Apple silicon."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MacProfile:
    num_envs: int
    reset_fail_share: float
    contact_refresh_substeps: int
    wm: dict[str, Any]


MAC_PROFILES = {
    "small": MacProfile(
        128,
        0.3,
        2,
        dict(
            wm_batch_size=256,
            imagine_batch=256,
            horizon=16,
            wm_hidden=[512] * 3,
            actor_hidden=[256, 256, 128],
            critic_hidden=[256, 128],
            wm_window=4,
            wm_batches_per_iter=3,
            critic_epochs=1,
            env_steps_per_iter=2.0,
            bf16=False,
            compile=False,
            overlap_env_step=False,
        ),
    ),
    "m6-24gb": MacProfile(
        1024,
        0.4,
        2,
        dict(
            wm_batch_size=512,
            imagine_batch=768,
            horizon=20,
            critic_epochs=5,
            wm_batches_per_iter=4,
            env_steps_per_iter=1.5,
            compile=True,
            overlap_env_step=True,
            bf16=True,
            actor_residual=True,
            fit_terminal_transitions=True,
            wm_window=8,
            log_interval_iters=50,
            wm_lr=0.0008,
            lr_cosine_iters=2400,
            lr_final_ratio=0.2,
            wm_hidden=[768] * 3,
            actor_hidden=[768, 512, 256],
            critic_hidden=[256, 128],
            actor_lr_mult=3.0,
            actor_lr_decay_return=0.75,
            actor_lr_decay_by=500,
            actor_lr_decay_len=250,
            actor_ema=0.99,
        ),
    ),
}


def detect_mac_memory_gib() -> float:
    import psutil

    return psutil.virtual_memory().total / 2**30


def resolve_mac_profile(hardware: str, device: str) -> str:
    if hardware == "auto":
        return (
            "m6-24gb" if device == "mps" and detect_mac_memory_gib() >= 20 else "small"
        )
    if hardware != "off" and hardware not in MAC_PROFILES:
        raise ValueError(f"Unknown Mac hardware profile {hardware!r}")
    return hardware
