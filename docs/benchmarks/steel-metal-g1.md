# G1 tracking on Apple M6

The local Apple M6 reached the release criterion of at least 90% tracking
success and at most 40 mm local mean per-joint position error (MPJPE-L) both
from random initialization in **five minutes** (**37/40 clips, 27.5 mm**,
reaching **38/40 clips, 23.4 mm** in ten minutes with compiled MLX world-model
and actor-critic updates) and after 45.7 seconds of fine-tuning the released
BONES-SEED policy (38/40 clips, 21.8 mm).

![Apple M6 Steel Metal + MLX learning curves compared with RTX 4080, H100, and H200](steel-metal-g1/learning-curves.svg)

![3D STL rollout rendering of the 10-minute Apple M6 policy tracking LAFAN1 motions](steel-metal-g1/g1-m6-rollout.png)

## Fine-tuning on LAFAN1

| Mac training seconds | Environment frames | Successful clips | MPJPE-L (mm) |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 31/40 | 22.3 |
| 15.1 | 13,056 | 32/40 | 21.3 |
| 45.7 | 23,296 | 38/40 | 21.8 |
| 90.9 | 38,144 | 36/40 | 24.8 |
| 180.5 | 69,120 | 36/40 | 23.5 |

The starting actor, critic and world model had already received 1,800.4
training seconds on one H200 on BONES-SEED. The Mac used 128 environments, batch
size 256 and an imagination horizon of 16. The later two checkpoints also met
the release criterion. A second evaluation of the 45.7-second checkpoint
also scored 38/40, with 22.0 mm MPJPE-L. Both evaluations failed on
`fallAndGetUp1_subject5` and `fight1_subject2`.
The checkpoint SHA-256 is
`b9fe7949bf2549bbcf36ef81f3d155a840a96204b43da7d56951c9dfee7669ac`.
[Released weights](https://huggingface.co/GeorgiaTech/ImitationLab-G1/tree/0b4b3351f342bf3e8c5c616720c29b39fadbbab2/supermimic-explicit/final)

## Training from random initialization

Select this M6 recipe with `imitationlab train --backend steel-metal --hardware m6-24gb`.
The public launcher also selects it with `--hardware auto` on MPS machines with
at least 20 GiB of host RAM.

The release benchmark used one RTX 4080 with 4,096 training environments. On
the M6, running the full MLX world-model + MLX actor-critic hotpath (`bf16`,
custom Metal forward/VJP kinematics, fused `mx.fast.layer_norm`, 1,024 worlds,
1.5 physics steps/iter, `--contact-refresh-substeps 2`, `--compile
--overlap-env-step`, `[768, 768, 768]` WM with `W=8` and `512 × 4` batches,
`[768, 512, 256]` residual actor with `imagine_batch=768` and `H=20`,
`[256, 128]` critic with 5 epochs, `wm_lr=8e-4`, `actor_lr_mult=3` decaying
over iterations `500–750`, `lr_cosine_iters=2400`, `lr_final_ratio=0.2`,
`actor_ema=0.99`, `fit_terminal_transitions=true`, and
`env.reset_fail_share=0.4`) cleared the release threshold in **five minutes**
and reached **38/40 (95.0%) at 23.4 mm MPJPE-L** in ten minutes:

| Training time | RTX 4080 | M6 (MLX WM + AC, `B_im=768`, `H=20`) | M6 (earlier 1-step MLX WM, `H=8`) |
| ---: | ---: | ---: | ---: |
| 1 min | 0/40 · 146.7 mm | 0/40 · **86.1 mm** | 0/40 · 109.5 mm |
| 2 min | 6/40 · 104.6 mm | **33/40 · 42.2 mm** | 0/40 · 111.0 mm |
| 5 min | 40/40 · 18.0 mm | **37/40 · 27.5 mm** | 33/40 · 50.0 mm |
| 10 min | 40/40 · 14.3 mm | **38/40 · 23.4 mm** | 36/40 · 35.4 mm |

The M6 `B_im=768` run collected 1,515,520 frames by 300.1 seconds and
2,973,696 frames in 1,894 optimizer iterations by 600.4 seconds (about 0.317 s
per iteration, `k8_root = 5.3 mm`, `k8_joint = 0.66 deg`). Evaluated at the
default two-substep contact cadence (`--contact-refresh-substeps 2`), the
ten-minute checkpoint tracked 38/40 clips (95.0%) at 23.40 mm mean MPJPE-L
(18.54 mm median, 11.85 mm minimum), failing only on `fallAndGetUp1_subject1`
(404/500) and `fightAndSports1_subject1` (398/500); its checkpoint SHA-256 is
`c625a11690484b494fe23135814cf494ecbf2aea6873cd77cbc42379faed0a8b` (5-minute
checkpoint: `8e366dd9df09c1432cfdb7991f412077d5232d44021c4c300884ceeb80d1d38e`;
2-minute checkpoint: `cb28d0044c97c32a679827af78fcb18e2153e676b26b2841f156e8cb797f495d`).

### Zero-shot CPU MuJoCo sim2sim transfer

Evaluated zero-shot in CPU MuJoCo 3.3.0 (`implicitfast`, `pyramidal` cone,
5 ms substeps × 4 = 50 Hz, exact `MIMIC_ACTUATORS` PD drives, same 40-clip
deterministic frame-0 protocol), the 10-minute Steel Metal + MLX checkpoint
transfers with a **+0.64 mm** mean local pose error gap:

| Simulator | Successful clips | MPJPE-L mean | MPJPE-L median | MPJPE-L min |
| --- | ---: | ---: | ---: | ---: |
| Steel Metal (training sim) | 38/40 (95.0%) | 23.40 mm | 18.54 mm | 11.85 mm |
| CPU MuJoCo 3.3.0 (zero-shot) | **36/40 (90.0%)** | **24.04 mm** | **19.37 mm** | **12.83 mm** |

All 8/8 LAFAN1 dance clips pass (`500/500`, `15.17–23.30 mm` MPJPE-L). Only
`fallAndGetUp1_subject1` (`395/500`), `fightAndSports1_subject1` (`325/500`),
and two near-completions (`fallAndGetUp1_subject4` at `492/500`,
`fallAndGetUp1_subject5` at `489/500`) terminated early.

The earlier 1-step MLX world-model-only run (`[256, 256, 128]` actor,
`[512, 512, 512]` WM, `H=8`, `critic_epochs=1`, `--contact-refresh-substeps 4`)
collected 2,103,296 frames by 300.1 seconds and 4,021,248 frames in 3,864
optimizer iterations by 600.3 seconds (about 0.155 seconds per iteration) and
tracked 36/40 clips (90.0%) at 35.4 mm MPJPE-L (SHA-256
`b2d42bd704670d3e8de2c5d2002268b59b14d0e7a2b9b924f4871f578c4e7242`).

With two physics steps per iteration on the earlier PyTorch world-model loop,
the Mac collected 3,270,656 frames by 300.1 seconds and 6,496,256 frames in
3,141 iterations by 600.2 seconds (about 0.19 seconds per iteration), tracking
33/40 clips (53.2 mm) at five minutes and 37/40 clips (41.3 mm) at ten minutes
(SHA-256 `14dbfb01eefc5914d45d9a2330dc7c5403ac9599bb5fc54a22bf64496bfb8f6a`).
The RTX 4080 run averaged about 39,900 frames per second over 30 minutes.
[RTX 4080 release measurements](g1-release-check/summary.json)

Without `--compile --overlap-env-step` the two-step recipe ran 1,264 iterations and
2,652,160 frames in 600.5 seconds, about 0.47 seconds per iteration, and
tracked 0/40 (145.4 mm), 0/40 (81.4 mm), 2/40 (85.2 mm) and 32/40 clips
(58.2 mm) at the four times. With batch size 2,048 it tracked 36/40 clips
at 48.1 mm after ten minutes.

These rows use collision hulls capped at 64 vertices per mesh and capsule
shoulder colliders. With the full hulls (400 to 3,000 vertices each) the same
recipe collected 501,760 frames in 214 iterations over 601.1 seconds and
tracked 0/40 clips at every checkpoint, because one 1,024-world control step
took about 1.0 second instead of 0.025. On the default two-substep contact
cadence and capsule colliders, the released BONES-SEED policy tracks 38/40
clips at 21.5 mm MPJPE-L without adaptation (34/40 at 22.4 mm at four
substeps). The fine-tuning table above and the 256-environment table below were
measured with full hulls.

### 4,096 training environments

| Batch size | Training time | Environment frames | Successful clips | MPJPE-L (mm) |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 1 min | 1,089,536 | 0/40 | 114.9 |
| 2,048 | 2 min | 1,990,656 | 0/40 | 89.6 |
| 2,048 | 5 min | 4,685,824 | 16/40 | 74.4 |
| 2,048 | 10 min | 9,428,992 | 36/40 | 43.8 |
| 512 | 1 min | 1,359,872 | 0/40 | 143.8 |
| 512 | 2 min | 2,654,208 | 0/40 | 112.3 |
| 512 | 5 min | 6,438,912 | 6/40 | 80.0 |
| 512 | 10 min | 13,369,344 | 34/40 | 52.2 |

Both M6 runs used the RTX 4080's 4,096 environments with the recipe above
and `--mapped-references`. The first also used its batch size of 2,048, with
`--world-model-backend mlx`. It completed 1,120 iterations at about 0.51
seconds each, about 15,700 frames per second. The batch-512 run completed
1,601 at about 0.34 seconds, about 22,300 frames per second. Neither passed
the 1,024-environment run and its 3,141 iterations: on this GPU more
environments buy frames at the cost of updates. Peak memory was 19.7 and
19.9 GiB of 24. The ten-minute checkpoints' SHA-256 are
`4da747f0b43c417954c8850eb1e152ad395a9d753416e45077d50847bd3dccfd` and
`da854d76cb31ca37da14a52e90b01543d26c8a57014f6f020ab7988607e122d5`. A
ten-minute run at this size needs `--frames` above its default of 10,000,000.

Timed one part at a time, a batch-2,048 iteration takes about 0.60 seconds
of GPU work: 0.21 for the two solver steps, 0.17 for the actor and critic,
0.11 for the world model, 0.07 for resets, rewards and observations, and
0.03 for policy inference. The parts share one GPU, so running the updates
beside the solver recovers 0.09 of it. The solver alone advances about
42,000 worlds per second from 2,048 worlds up, and its constraint
iterations are about an eighth of that time. One physics step per iteration
instead of two shortens the iteration to 0.43 seconds.

### 256 training environments

| GPU | Training seconds | Environment frames | Successful clips | MPJPE-L (mm) |
| --- | ---: | ---: | ---: | ---: |
| M6 | 61.1 | 44,032 | 0/40 | 91.9 |
| M6 | 300.4 | 149,504 | 0/40 | 99.4 |
| H100 | 300.2 | 10,027,008 | 12/40 | 83.2 |
| M6 | 601.2 | 281,600 | 14/40 | 80.4 |
| H100 | 600.6 | 44,040,192 | 40/40 | 15.3 |

The M6 used 256 environments, batch size 512 and horizon 16. The archived
H100 run used 16,384 environments and batch size 8,192. At ten minutes the
M6 had completed 519 actor updates. Its checkpoint was below the release
criterion on both success and local error.

## Torch and MLX world-model updates

Four local runs used the explicit SuperMimic recipe and packed LAFAN1 bank described below,
with seed 42, no encoder, 1,024 environments, horizon 8, two environment steps, three
world-model batches and one critic epoch per iteration. Contact refresh was two substeps.
All four used `--compile --overlap-env-step --fused-adam --profile-iterations`. Each
ran to 147,456 frames (41 iterations). Times are means over iterations 11–40, after
replay fill and initial compilation. Phase profiling synchronizes the device.

| Batch | WM backend | WM update (ms) | Whole iteration (ms) |
|---:|---|---:|---:|
| 512 | torch | 89.7 | 239.0 |
| 512 | mlx | 73.0 | 226.7 |
| 2,048 | torch | 203.7 | 461.3 |
| 2,048 | mlx | 128.3 | 378.3 |

## Protocol

The task was `imitation-g1-v1` with explicit reference commands, native
SuperMimic, no encoder and seed 42. Steel Metal simulated the robot on a
12-core Apple M6 GPU with 24 GB unified memory and macOS 27.2.1.
PyTorch 2.12.0 ran the policy and world model on MPS. Physics used four
5 ms substeps per action. Training used the clean physics context with
randomized starts and noisy observations. Training seconds use the native
learner clock, which starts after the initial replay fill. Frame counts include
that fill.

Training and evaluation used all 40 motions and 441,080 rows of the
GeorgiaTech 50 Hz G1 LAFAN1 release, packed as `lafan1@d972c37c41da`.
The packed pose array SHA-256 is
`da152c9213db0cd7e73092faa01355629f360619516d7833a875a95633b04e43`.
Each evaluation started every clip at frame zero, used deterministic actions
and the task's early termination rule, and ran for up to 500 control steps
(10 s). MPJPE-L compares Steel link positions with the packed reference body
positions, relative to their respective roots, over valid transitions. This
measures tracking on training motions. The H100 release used the same clip
population and protocol with a different bank manifest (`lafan1@3d3066c39f5b`)
and the Isaac Lab Newton/MJWarp backend.
[Data revision](https://huggingface.co/datasets/GeorgiaTech/g1_lafan1_50hz/tree/8e95d557dbf6720fa49eb45a8726e53515f72d61) ·
[Reproduction commands](../setup.md#steel-metal-on-apple-silicon) ·
[H100 reference results](g1-release-check/h100-summary.json)
