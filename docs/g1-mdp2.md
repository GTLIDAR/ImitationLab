# The G1 tracking environment on Isaac Lab MDP2

`imitation-g1-v1` runs on the experimental MDP2 step of Isaac Lab 3.1. Its
rewards, terminations, resets and observations are Warp kernels, and the
control step replays as a CUDA graph. It replaces the manager-based
environment of earlier releases. [Training and evaluation](training.md)
describes the commands, which do not change.

## Data

Give the environment one of two inputs.

- `env.data.manifest`: a clip manifest of NPZ files.
- `env.data.reference_arrays_dir`: a prebuilt (packed) reference bank.

Both can hold many clips. Zarr caches (`env.data.cache_dir`), persisted
replays (`env.data.persist_dir`) and custom trajectory selectors are not
supported as sources. Motion files are external.

## Task

One action holds 29 joint targets relative to the default pose. The control
step is 20 ms with four Newton/MJWarp physics substeps.

| Interface | Command width | `policy` features | `critic` features |
| --- | --- | --- | --- |
| `explicit` | 730 | 1720 | 914 |
| `fsq`, `spectral` | set by the frozen encoder | 990 + command | 184 + command |

The policy features are ten samples of 99 proprioceptive values followed by
the command. Model-based learners read the `state` observation group.

Episodes end on `time_out`, `reference_finished` or `tracking_failed`. The
first two are truncations. `extras["final_obs"]` holds the observations after
the step and before the reset; read it only for rows that ended.

Reset starts come from a sampler that weights clips and frames by return.
Each world draws one friction coefficient and one torso center-of-mass offset
at startup (`env.randomize_context`), with reset noise (`env.reset_noise`)
and observation noise (`env.observation_noise`). The environment applies no
external pushes.

## Step modes

`env.step_mode=graph` (the default) captures the step as CUDA graphs.
`masked` and `eager` run the same kernels without capture and draw the same
random numbers. A frozen command encoder runs in Torch, so it disables
capture.

## Use from Python

Run this from the repository root on a CUDA machine.

```bash
export IMITATIONLAB_G1_MANIFEST=/path/to/manifest.json
pixi run --locked -e isaaclab python - <<'PY'
import os

import gymnasium as gym
import torch

import imitationlab.envs.isaaclab.tasks  # registers imitation-g1-v1
from imitationlab.envs.isaaclab.tasks.locomotion.config.g1.g1_env_cfg import ImitationG1EnvCfg
from imitationlab.runners.launch_compat import launch_task

cfg = ImitationG1EnvCfg()
cfg.data.manifest = os.environ["IMITATIONLAB_G1_MANIFEST"]
cfg.scene.num_envs = 4
with launch_task(cfg, {"headless": True}):
    env = gym.make("imitation-g1-v1", cfg=cfg).unwrapped
    try:
        obs, _ = env.reset()
        for _ in range(6):
            action = torch.zeros(env.num_envs, 29, device=env.device)
            obs, reward, terminated, truncated, info = env.step(action)
        print(obs["policy"]["features"].shape)
    finally:
        env.close()
PY
```

The simulator reuses its buffers. Clone the observations you keep across
steps.

## Pretraining

`imitationlab pretrain` reads the same manifest or packed bank directly and
does not start a simulator.

## Limits of this release

- The command interface declares the reference only. The latent and chunked
  actor-command settings are removed.
- The reference-selection settings (`schedule`, `start_mode` and the related
  fields) do not change where the environment starts.
- The environment does not publish expert samples or planner observations to
  learners that sample from a live environment.

## Tests

```bash
pixi run --locked -e isaaclab python -m pytest -q imitationlab/envs/isaaclab/tests/test_mdp2_g1.py
```
