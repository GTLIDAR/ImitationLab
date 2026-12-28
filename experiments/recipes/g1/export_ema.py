"""Select a saved G1 shadow EMA for inference without changing the training checkpoint."""

import argparse
from pathlib import Path

import torch

from imitationlab.algorithms.common.model_based.learner import (
    LIGHT_CHECKPOINT_KEYS,
    average_state_dict,
)


def select(payload, rate):
    weights = average_state_dict(payload, str(rate))
    updates = payload["extra_policy_updates"][str(rate)]
    if updates < 1 or not 0 < rate < 1:
        raise ValueError("Expected a trained EMA")
    light = {key: payload[key] for key in LIGHT_CHECKPOINT_KEYS}
    if "imitationlab" in payload:
        light["imitationlab"] = payload["imitationlab"]
    light.update(
        policy_state_dict=weights,
        actor_ema_updates=updates,
        dynamics_config=dict(
            payload["dynamics_config"], actor_ema=rate, actor_ema_extra=[]
        ),
    )
    return light


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint", type=Path, help="Trusted local training checkpoint"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--ema", type=float, default=0.992)
    args = parser.parse_args()
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    policy = select(payload, args.ema)
    with args.output.open("xb") as stream:
        torch.save(policy, stream)


if __name__ == "__main__":
    main()
