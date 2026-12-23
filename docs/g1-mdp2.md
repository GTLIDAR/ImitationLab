# G1 tracking with Isaac Lab MDP2

This opt-in path runs one G1 reference with the native Isaac Lab 3.1
`MDP2RLEnv` step. It uses the explicit command representation and nominal
physics. The registered `imitation-g1-v1` task and training commands still
use their existing implementation.

Install the [Isaac Lab environment](setup.md) and supply a single-clip
LAFAN1 manifest. Its `dataset.trajectories.lafan1_csv` list must contain
one entry pointing to a 50 Hz NPZ relative to the manifest. Use Isaac Lab's
G1 joint order, pelvis at body index zero and WXYZ quaternions. The optional
`frame_range` is one-based and inclusive. Motion files are external.

Run this example from the repository root on a CUDA machine.

```bash
export IMITATIONLAB_G1_MANIFEST=/path/to/manifest.json
pixi run --locked -e isaaclab python - <<'PY'
import os
import torch
from imitationlab.envs.isaaclab.envs.mdp2 import TrackingEnv
from imitationlab.envs.isaaclab.tasks.mdp2.g1 import build_cfg

cfg = build_cfg(os.environ["IMITATIONLAB_G1_MANIFEST"], 4, capture=True)
env = TrackingEnv(cfg)
try:
    obs, _ = env.reset()
    for _ in range(6):
        action = torch.zeros(env.action_space.shape, device=env.device)
        obs, reward, terminated, truncated, info = env.step(action)
        print(obs["policy"]["features"].shape, env.num_graphs)
finally:
    env.close()
PY
```

Each action has 29 joint targets relative to the default pose. The policy
receives ten 99-value proprioceptive samples followed by a 730-value motion
goal. The critic receives 184 state and context values followed by that
same goal. Access both through the group's `features` key.

After an action, the reward and the final observation refer to the same
new frame. A finished row returns its next episode's initial observation.
Read `info["final_obs"]` only for `terminated | truncated`. A failure wins
when failure and timeout coincide. Clone tensors you want to keep before
the next step, since the simulator reuses their storage. Use the default
CUDA stream. Set `capture=False` for eager execution.

The current builder always starts at the first selected frame. It does
not implement adaptive starts, observation noise, learned commands or
training resumption. To check a partial reset and the policy layout,
use a clip with at least six frames and run the following command with
the same manifest.

```bash
pixi run --locked -e isaaclab python -m pytest -q imitationlab/envs/isaaclab/tests/test_mdp2_g1.py
```
