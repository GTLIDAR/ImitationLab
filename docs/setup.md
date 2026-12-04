# Setup

This guide installs ImitationLab and checks that it runs. It is for anyone
running the code for the first time, on a workstation or a cluster node. The
[official SuperMimic runner](#official-supermimic) is optional and has its own
environment.

Run all commands from the repository root. Pixi installs ImitationLab in
editable mode and installs Isaac Lab from a pinned Git revision. The
`imitationlab` command provides the data, pretrain, train, evaluate, and
export workflows.

## Isaac Lab requirements

| Requirement | Details |
| --- | --- |
| Operating system | Linux x86-64. The Isaac Lab environment targets glibc 2.35 or newer |
| GPU | Training requires an NVIDIA GPU and a driver compatible with the CUDA 13.0 PyTorch build |
| Pixi | [Pixi](https://pixi.sh/latest/installation/) 0.83 or newer |
| Disk | Several tens of gigabytes for the simulation stack and package cache |

## Environments

Install the Pixi environment for your platform and workflow.

| Environment | Install | Used for |
| --- | --- | --- |
| `isaaclab` | `pixi install --locked -e isaaclab` | Simulation: motion conversion, pretraining, training, evaluation |
| `steel-metal` | `pixi install --locked -e steel-metal` | Apple silicon G1 simulation, SuperMimic, DiffSR and SVG training and evaluation |
| default | `pixi install --locked` | CPU tests and data-bank validation |
| `static` | `pixi install --locked -e static` | Lint and compile checks |

## Steel Metal on Apple silicon

Install Pixi and the Xcode 16 or newer command line tools on macOS 14 or newer.
Steel v0.3.0 introduced the separate Apple silicon solver. Pixi pins the Python
bindings and the build task compiles the same Swift revision. The build selects
Metal Shading Language 3.1, passes the G1 drive velocity limits to the MJCF
importer, and reads MuJoCo's `maxhullvert` mesh attribute. The G1 loader caps
each collision hull at 64 vertices. [Upstream release](https://github.com/skild-ai/steel/releases/tag/v0.3.0)

```bash
pixi install --locked -e steel-metal
pixi run --locked -e steel-metal build-steel
pixi run --locked -e steel-metal test-metal
```

For the preconverted 50 Hz reference, sign in to Hugging Face with read access
to the [GeorgiaTech G1 LAFAN1 dataset](https://huggingface.co/datasets/GeorgiaTech/g1_lafan1_50hz).
The packer verifies the named joints, 40 trajectories and 441,080 transitions.

```bash
pixi run -e steel-metal hf auth login
pixi run -e steel-metal hf download GeorgiaTech/g1_lafan1_50hz --repo-type dataset \
  --revision 8e95d557dbf6720fa49eb45a8726e53515f72d61 \
  --include 'npz/g1/*' --include 'manifests/*' --local-dir data/lafan1
BANK=data/reference_arrays/lafan1@d972c37c41da
pixi run -e steel-metal imitationlab data pack data/lafan1/manifests/g1_lafan1_manifest.json \
  --output-dir "$BANK" --persist-id lafan1@d972c37c41da --anchor-body pelvis \
  --expected-motions 40 --expected-transitions 441080 --verify-load --verify-samples 40 \
  --body-names pelvis left_hip_roll_link left_knee_link left_ankle_roll_link \
    right_hip_roll_link right_knee_link right_ankle_roll_link torso_link \
    left_shoulder_roll_link left_elbow_link left_wrist_yaw_link \
    right_shoulder_roll_link right_elbow_link right_wrist_yaw_link
```

You can also train on the public 30 Hz G1 retargeting without an account. The
backend resamples those CSVs at load time. The resulting poses have their own
data hash. Use the same source for training and evaluation when comparing runs.

```bash
pixi run -e steel-metal hf download lvhaidong/LAFAN1_Retargeting_Dataset --repo-type dataset \
  --revision ce1572906efe6157840e8474d5a0d7aa87481e74 --include 'g1/*.csv' --local-dir data/lafan1/raw
BANK=data/lafan1/raw/g1
```

Set `BANK` to your chosen reference directory. Train from scratch, then score
every clip from frame zero for up to 500 control steps.

Steel refreshes contacts every two physics substeps by default. Set
`--contact-refresh-substeps` to 1–4 for training or evaluation. Larger
intervals reuse contacts and can change tracking. The clean context uses unit
friction and zero motor offsets. With `--randomize-context`, each world draws
an effective ground-contact friction in [0.3, 1.2] at startup and each episode
draws motor offsets in [−0.01, 0.01] radians. Torso COM offsets stay zero.

```bash
pixi run -e steel-metal imitationlab train --backend steel-metal --data "$BANK" \
  --output outputs/steel-g1 --num-envs 1024 --wm-batch-size 512 --imagine-batch 768 \
  --horizon 20 --seed 42 --critic-epochs 5 --wm-batches-per-iter 4 \
  --env-steps-per-iter 1.5 --contact-refresh-substeps 2 --compile --overlap-env-step \
  --frames 20000000 --max-train-seconds 600 --checkpoint-seconds 60 120 300 600 \
  env.reset_fail_share=0.4 wm.bf16=true wm.actor_residual=true \
  wm.fit_terminal_transitions=true wm.wm_window=8 wm.log_interval_iters=50 \
  wm.wm_lr=0.0008 wm.lr_cosine_iters=2400 wm.lr_final_ratio=0.2 \
  'wm.wm_hidden=[768,768,768]' 'wm.actor_hidden=[768,512,256]' \
  'wm.critic_hidden=[256,128]' wm.actor_lr_mult=3.0 wm.actor_lr_decay_return=0.75 \
  wm.actor_lr_decay_by=500 wm.actor_lr_decay_len=250 wm.actor_ema=0.99
pixi run -e steel-metal imitationlab evaluate --checkpoint outputs/steel-g1 \
  --data "$BANK" --num-envs 40 --steps 500 --output outputs/steel-g1/evaluation.json
```

For transfer learning, download the released explicit policy and pass
`--init-from` to the same trainer. This restores the actor, world model, and
critic from a full checkpoint and starts a fresh optimizer and training clock.
A policy-only milestone restores the actor and gives the new dynamics model
64 training iterations before the first actor update. The checkpoint records
the source SHA-256 and its prior training time. Use `--checkpoint` to resume a
Mac run with its existing optimizer state and cumulative training clock.

```bash
pixi run -e steel-metal hf download GeorgiaTech/ImitationLab-G1 \
  --revision 0b4b3351f342bf3e8c5c616720c29b39fadbbab2 \
  --include 'supermimic-explicit/final/*' --local-dir outputs/steel-pretrained
pixi run -e steel-metal imitationlab train --backend steel-metal --data "$BANK" \
  --init-from outputs/steel-pretrained/supermimic-explicit/final/model.pt \
  --output outputs/steel-adapted --seed 42 --num-envs 128 --batch-size 256 \
  --horizon 16 --max-train-seconds 180 --checkpoint-seconds 15 45 90 180
```

The solver drives the floating-base Unitree MJCF at 200 Hz with a 50 Hz control
rate. The Mac recipe uses the task's clean physics context (unit friction,
nominal torso COM, zero calibration offsets), randomized training starts and
noisy training observations. Evaluation uses clean observations and records
both survival and pose error. Packed banks supply measured reference body
positions. CSV inputs use URDF forward kinematics for that metric. The
default learner device is `mps`. Passing `--device cpu` moves the learner and
task tensors to the CPU while physics continues on Metal.

Two options shorten an iteration and are off by default. `--compile` turns
the rollout steps and the functions around them into fused Metal kernels;
the first iterations wait about ten seconds for the compiler. `--overlap-env-step`
runs each update while the solver computes a physics step: the world-model
update beside one step, the actor and critic update beside the next. An update
then samples the replay without the outcome of the step it runs beside.
Together they took the 1,024-environment recipe from 0.39 to 0.19 seconds per
iteration.

Fresh MPS runs use fused Adam and MLX for compatible structured MLP dynamics and
explicit pathwise actor-critic updates. With both MLX backends, imagination reads
the updated dynamics directly. Collection receives the live policy and its
exponential moving average each iteration. Full checkpoints contain native
PyTorch model and optimizer states. Select the backends independently with
`--world-model-backend` and `--actor-critic-backend` (`torch` or `mlx`).
`--batch-size` sets both training batch sizes. Use `--wm-batch-size` and
`--imagine-batch` to set them independently. Dotlist overrides take precedence.
Use `wm.bf16=true` for bfloat16 linear layers. DiffSR, SVG and latent policies
use the PyTorch actor-critic. `--compile` also compiles the training environment's
fixed-shape post-step reward, termination and proprioception.

`--mapped-references DIRECTORY` keeps the reference rows and the goal and body
tables in files under that directory, and the GPU reads the files in place.
Packed qpos stays on the host. Both training and evaluation derive missing rows
in bounded chunks and validate the checksums of cached shards before use.

On macOS the public launcher selects Steel Metal. Use `--policy diffsr` or
`--policy svg` to select another learner. SVG uses recorded windows and
requires `--no-overlap-env-step`. For latent commands, pass `--interface fsq`
or `--interface spectral` with `--encoder PATH`. Export bundles include the
frozen encoder. Recipe fields accept typed overrides such as
`wm.horizon=12`, `agent.wm.critic_epochs=2` and `env.randomize_context=true`.

See the [Apple M6 G1 measurements](benchmarks/steel-metal-g1.md) for the
training times, initialization and per-checkpoint tracking results.

## Isaac Lab

Install the simulation environment:

```bash
pixi install --locked -e isaaclab
```

The repository distributes no motion data, so the smoke test needs a packed
reference bank. Prepare one from the public LAFAN1 retargeting with the
[motion data guide](../data/README.md), then pass its directory as `BANK`:

```bash
BANK=data/reference_arrays/<persist-id> pixi run -e isaaclab smoke-g1
```

The smoke test runs one PPO iteration on that bank and writes a checkpoint
under `outputs/smoke-g1`. It stops with a one-line message when `BANK` is not
set. The first simulation launch may fetch Isaac Sim ground-plane assets and
compile Warp kernels.

**License.** Isaac Sim requires accepting the
[NVIDIA Omniverse License Agreement](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html).
The `smoke-g1`, `test-isaaclab`, `benchmark` and `tune` commands set
`OMNI_KIT_ACCEPT_EULA=YES` for their simulator processes, so running them
accepts it. Other commands that start Isaac Sim, such as motion conversion,
ask in a terminal; set `OMNI_KIT_ACCEPT_EULA=YES` to run them unattended.

## Check the machine

Inspect the local machine before training. `BANK` is a packed reference bank
from the [motion data guide](../data/README.md).

```bash
pixi run -e isaaclab imitationlab hardware --data "$BANK"
```

Fresh runs use automatic hardware sizing by default; see
[hardware selection](hardware.md) for manual settings and optional
calibration.

## Run the tests

| Command | Covers |
| --- | --- |
| `pixi run --locked test-default` | Learner, data-tool, task-math, runner, and evaluation suites (CPU) |
| `pixi run --locked -e steel-metal test-default` | The same CPU suites on Apple silicon |
| `pixi run --locked -e steel-metal test-metal` | G1 physics, reference inputs, kinematics and gradients on the Mac |
| `pixi run --locked -e isaaclab test-isaaclab` | G1 environment suite (GPU) |
| `pixi run --locked -e static ci-static` | Lint and compile checks |

## Official SuperMimic

This section is optional. The repository vendors the official SuperMimic
baseline under `third_party/supermimic`. It runs on mjlab rather than Isaac
Lab; its task IDs, data format, and checkpoints belong to the mjlab baseline.

The official runner uses Python 3.13 and HybridRobotics' mjlab fork.

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/),
   then prepare the external simulator beside the vendored SuperMimic
   package. The sibling checkout is ignored by Git.

   ```bash
   git clone https://github.com/HybridRobotics/mjlab_research.git third_party/mjlab_research
   git -C third_party/mjlab_research checkout --detach dd51a9fcc98791a2f0b018b3c7f71a3eefd5ecdd
   (cd third_party/supermimic && uv sync --locked)
   ```

2. Provide a local motion file in mjlab's tracking format. To convert one
   50 Hz G1 clip produced by `imitationlab data prepare`
   ([motion data](../data/README.md)), run this from the repository root
   after installing the default Pixi environment. Replace the input path
   with your clip; `--start` and `--stop` optionally select a frame range:

   ```bash
   pixi run python scripts/data/convert_mjlab_motion.py \
     data/lafan1/npz/g1/<clip>.npz outputs/motion-mjlab.npz
   ```

3. Run the official generalized-coordinate task from an output directory so
   the runner's relative `logs/` path stays under `outputs/`:

   ```bash
   mkdir -p outputs/official-supermimic
   (
     cd outputs/official-supermimic
     runner=../../third_party/supermimic
     "$runner/.venv/bin/python" "$runner/src/supermimic/scripts/train.py" \
       SuperMimic-GenCoord-G1 --motion-file ../motion-mjlab.npz \
       --runner.run-name g1-baseline
   )
   ```

The official runner also exposes `SuperMimic-MaxCoord-G1` and accepts a W&B
motion artifact. See the
[upstream README](../third_party/supermimic/README.md).

## Next steps

- [Motion data](../data/README.md): download or convert LAFAN1 and BONES-SEED
  and pack a reference bank.
- [Training and evaluation](training.md): pretrain an encoder, train a
  tracker, and evaluate it.
- [Hardware selection](hardware.md): how execution sizes are chosen for your
  GPU.
