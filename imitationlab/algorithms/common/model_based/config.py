# ``validate_eprobe`` is adapted from NDM Gym (https://github.com/Frank-ZY-Dou/ndm-gym @ 05ea9f3: ``check_eprobe_args`` in
# ndm_gym/algos/eprobe.py), which ports it from BlinkMimic (https://github.com/fuyichen0725/blinkmimic @ d264658),
# under the MIT License:
#
# Copyright (c) 2026 NDM Gym Contributors
# Copyright (c) 2026 ETH Zurich, Chong Zhang
# Copyright (c) 2026 Fuyi Chen
# Copyright (c) 2026 Huy-Quang-Dao (InstantTrack, from which this software is derived)
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Configuration of the model-based BPTT agent (``MBRL``)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch

from imitationlab.algorithms.common.config import AlgorithmConfig


@dataclass
class ModelBasedConfig:
    """SuperMimic-style model-based actor-critic (arXiv 2610.28480, Table A.5).

    Each iteration collects a few vectorized simulator steps with the
    deterministic actor plus Gaussian action noise, fits the dynamics model on
    k-step autoregressive replay windows, then improves the actor by
    backpropagating an H-step imagined return through the frozen model, with a
    critic bootstrapping past H.
    """

    # -- task model -------------------------------------------------------
    task_model: str = "imitationlab.envs.isaaclab.task_model.g1_task:G1TrackingTask"
    """``module:Class`` of the task model (state, features, reward, termination)."""
    task_kwargs: dict[str, Any] = field(default_factory=dict)
    """Extra keyword arguments for the task model constructor."""
    goal: str = "explicit"
    """Policy goal input, the task model's ``goal_mode`` (G1: "explicit"
    reference frames or "z", a frozen skill encoder's command). Passed only
    when not "explicit"; a plain field because Hydra cannot override entries
    of ``task_kwargs``."""
    goal_encoder: str = ""
    """Frozen skill-encoder checkpoint for ``goal="z"`` (task kwarg
    ``skill_encoder``)."""
    skill_bf16: bool = False
    """With a latent goal: the frozen skill encoder's matmuls under bf16 autocast
    wherever the task computes z (collection, imagination, critic inputs); its
    LayerNorms stay fp32. The actor's own ``bf16`` autocast already rounds z to
    bf16 at its first matmul, so the policy input changes at that scale; the env's
    deployed encoder stays fp32. Passed to the task as ``skill_bf16`` only when
    on; needs a task that takes it (the G1 latent task). Recorded in the task's
    description, not its goal binding: the policy is evaluated and deployed with
    the fp32 encoder."""
    sensor_noise: bool = True
    """Add the task's sensor noise to policy features (collection, imagination
    and the deployed policy alike)."""
    contact_reward: float = 0.0
    """Weight of a foot-contact term in the dynamics model's reward only (NDM Gym's
    ``--contact_reward``, from InstantTrack): imagined and recorded-window
    objectives and critic targets see it; the env's reward, the training return
    and evaluation do not. Recorded terminal transitions keep their measured
    environment reward because their stored next state is a reset row. Passed to
    the task model as its ``contact_reward`` keyword only when positive: a plain
    field, because Hydra cannot override entries of ``task_kwargs``. Needs a task
    that takes it (the G1 task). 0 is off."""
    ref_contact_fix: bool = False
    """With ``contact_reward``: the reference's foot contact from each clip's own
    floor instead of a fixed height (NDM Gym's ``--ref_contact_fix``, from
    BlinkMimic). Passed to the task with ``contact_reward``."""
    leg_clearance_weight: float = field(default=0.0, kw_only=True)
    """Actor-only G1 clearance penalty on imagined states in maximum step rewards."""
    leg_clearance_margin: float = field(default=0.05, kw_only=True)
    """Start penalizing predicted left-right leg gaps below this many metres."""
    goal_table: bool = False
    """Compute the policy goal of every reference frame once and read its row, in
    the env and the model alike. Outside compiled code, the numbers of the
    computation it replaces, up to that computation's own rounding across batch
    shapes. 2.9 kB per frame: 1.2 GiB for LAFAN1."""
    reference_body_table: bool = False
    """The same for the reference body poses and twists, which FK would compute
    at every read. 1 kB per frame: 0.41 GiB for LAFAN1."""

    # -- data collection ----------------------------------------------------
    env_steps_per_iter: float = 2.5
    """Vectorized env steps per iteration; the fraction carries over."""
    action_noise_std: float = 0.1
    """Std of the Gaussian noise added to collected actions (model-fit only)."""
    action_clip: float = 10.0
    """Clamp on executed actions."""
    replay_steps: int = 1000
    """Ring length per env."""
    replay_host_mapped: bool = field(default=False, kw_only=True)
    """Keep context, previous and policy actions in mapped host memory on CUDA."""

    # -- dynamics model -----------------------------------------------------
    dynamics_hidden: list[int] = field(default_factory=lambda: [2048, 2048, 2048])
    dynamics_window: int = 8
    dynamics_batches_per_iter: int = 10
    dynamics_batch_size: int = 2048
    dynamics_lr: float = 2.0e-4
    dynamics_opt: str = "adam"
    """``adam``: AdamW on every parameter. ``muon``: Muon on the hidden weight
    matrices of the MLP (``dynamics_model=mlp``), Adam with betas (0.9, 0.999)
    on the rest, both at ``dynamics_lr``."""
    dynamics_weight_decay: float = 0.0
    dynamics_grad_clip_norm: float = 1.0
    dynamics_warmup_iters: int = 500
    """Dynamics-model-only iterations before the first policy update."""
    dynamics_huber_delta: float = field(default=0.0, kw_only=True)
    """Positive delta fits normalized rollout errors with twice the Huber loss.
    Zero keeps squared error."""
    dynamics_model: str = "mlp"
    """``mlp``: SuperMimic's ``DynamicsModel``. ``diffsr``: ``DiffSRDynamics``
    with its mean read-out W phi + b as f, phi trained by the denoising loss on
    every window transition plus the k-step loss on the read-out."""
    diffsr_feature_dim: int = 128
    diffsr_embed_dim: int = 512
    diffsr_num_noises: int = 16
    diffsr_denoise_coeff: float = 1.0
    """Weight of the denoising loss beside the k-step read-out loss."""
    min_replay_steps: int = 40
    """Steps per env in the replay before the first dynamics-model update."""
    norm_freeze_samples: float = 2.0e8
    """Stop updating the input/increment normalizers after this many samples."""
    fit_terminal_transitions: bool = False
    """Fit each episode's last transition too, into the true state the step reached,
    as NDM Gym does. The next replay row cannot hold that state, because the env has
    reset, so the agent reads it from the env's batched ``final_obs`` into one more
    ring (284 B per env row: 1.16 GB at 1000 rows and 4096 envs). Windows stop after
    it. A non-finite or pushed final state is not fit (``dynamics/terminal_nonfinite``
    counts the first kind per step with an ended episode), and real windows
    (``actor_source``, ``critic_source``) keep their own episode masks."""
    dynamics_fused_feet: bool = field(default=False, kw_only=True)
    """Fuse G1 sole kinematics and their first-order VJP on CUDA during training."""
    dynamics_foot_support: bool = field(default=False, kw_only=True)
    """Append G1 sole approach and slip features to the drive-error dynamics model."""
    dynamics_drive_error: bool = field(default=False, kw_only=True)
    """Append the per-joint target minus measured position to G1 model inputs."""
    dynamics_structured: bool = False
    """Semi-implicit dynamics model (NDM Gym's ``--wm_structured``, from BlinkMimic): the
    network outputs the velocity increments and, for the positions, corrections on top
    of the drift dt ((1 - c) v + c v') that the old and new velocities imply, with
    c = (n + 1) / (2 n) for the env's n physics substeps per control step (0.625 on
    imitation-g1-v1). The output normalizer fits these targets; a third normalizer fits the plain
    increments, whose scale divides the state error in the fit and in ``dynamics_eval``. The
    increment layout and the state error are unchanged. Needs a task with
    ``structured_targets`` (the G1 task) and the MLP model. Real-window actors infer
    their fixed model residuals in these same semi-implicit coordinates."""
    dynamics_mirror: float = 0.0
    """Share of every dynamics-model batch replaced by its left-right mirror image (NDM
    Gym's ``--wm_mirror``, from BlinkMimic): the first int(``dynamics_batch_size`` x share)
    windows, no random draw, on every physical key (``task.mirror_window``), after the
    normalizers' update, which never sees mirrored data. Only the dynamics-model fit uses
    it. Needs a task with ``mirror_window`` (the G1 task), whose binding refuses an asset
    without a symmetric default pose and action scale. 0 is off."""
    norm_from_collection: bool = False
    """Fit the input and increment normalizers on every collected transition of
    every env, as NDM Gym does, not on the first transitions of the sampled windows.
    An episode's last transition counts, from the true state in ``final_obs``, with
    or without ``fit_terminal_transitions``. Pushed and non-finite rows do not count.
    ``norm_freeze_samples`` then counts collected transitions for these norms.
    The MLX structured output normalizer fits sampled replay transitions."""

    # -- imagination / actor --------------------------------------------------
    horizon: int = 32
    short_horizon_iters: int = field(default=0, kw_only=True)
    """Use 16 imagined steps for both actor and critic for the first N training
    iterations, then 32. Zero keeps the configured horizon throughout."""
    imagine_batch: int = 4096
    gamma: float = 0.99
    gae_lambda: float = 0.95
    imagine_termination: bool = True
    """Cut the imagined return (and the critic's TD targets) with the task's
    soft tracking termination. False keeps only the clip end: an ablation of
    the differentiable terminal cost; the env's real terminations still shape
    the replay the way they do for PPO."""
    termination_gradient: bool = True
    """Let the soft termination carry gradient to the actor. False detaches
    it: the imagined return is still cut at a failure, but the actor learns
    nothing from the threshold itself (ablation)."""
    critic_bootstrap: bool = True
    """Add gamma^H * alive_H * V(s_H) to the imagined return. False trains the
    actor on the H-step return alone (ablation; the critic is still fit)."""
    critic_fit: bool = True
    """Fit the critic each policy iteration. False skips the fit and, with
    ``critic_bootstrap=False``, every critic forward: no value function at all,
    so the iteration time carries no critic cost (ablation)."""
    actor_horizon: int = 0
    """Steps of the imagined rollout the actor's objective (and so its BPTT
    gradient) covers, bootstrapped with V at that step; 0 means ``horizon``.
    The rollout still runs ``horizon`` steps for the critic's TD(lambda)
    targets, so a smaller value shortens only the actor's gradient path
    (ablation: ``horizon`` alone shortens both)."""
    actor_drift_weight: float = field(default=0.0, kw_only=True)
    """Maximum deduction from the G1 imagined actor return for root displacement
    error, averaged over the actor horizon with an 8 cm width."""
    actor_drift_mode: str = field(default="exp", kw_only=True)
    """Displacement penalty shape for ``actor_drift_weight``: ``exp`` (bounded
    Gaussian), ``huber`` (nonsaturating pseudo-Huber), or ``huber_regime``
    (pseudo-Huber plus low-hold XY and inversion-tilt weighting)."""
    actor_local_aux_weight: float = field(default=0.0, kw_only=True)
    """Weight on the auxiliary log-scaled 14-body root-relative position loss
    added to G1 imagined actor returns (0 disables it)."""
    tracking_batch_steps: int = field(default=1, kw_only=True)
    """Score this many consecutive G1 pathwise steps together. One keeps
    tracking and termination inside the recurrent step."""
    critic_local_aux: bool = field(default=False, kw_only=True)
    """Include ``actor_local_aux_weight * local_aux`` in the imagined rewards
    used to fit the critic's TD(lambda) targets so V(s_H) aligns with the actor."""
    actor_estimator: str = "pathwise"
    """``pathwise``: the actor's gradient flows through the model's Jacobians
    (SuperMimic, SVG). ``score_function``: the same imagined rollouts run on
    sampled actions ``a_t = mu(o_t) + sigma eps_t`` (``sf_action_std``) and the
    actor is updated by the likelihood-ratio estimator
    ``sum_t gamma^t c_t A_t grad log N(a_t; mu(o_t), sigma^2)`` with per-step
    advantages ``A_t = TD(lambda) target - V(s_t)`` from the same critic
    (REINFORCE with a GAE baseline, one gradient step per rollout, no
    clipping); the model is stepped without gradient. Ablation: same model,
    critic, data, horizon and compute, estimator only."""
    rebar_weight: float = 1.0
    """``actor_estimator=rebar``: scale of the score-function correction added to
    the mean-path SVG(H) gradient (``imitationlab.algorithms/svg/rebar.py``). Needs
    ``actor_source=real``."""
    rebar_ema_rate: float = 0.05
    """Rate of the correction's running mean, about 2 / rate iterations."""
    rebar_norm_cap: float = 0.5
    """The applied correction never exceeds this multiple of the SVG gradient."""
    rebar_clip_eps: float = 0.2
    """PPO ratio clip on the score term."""
    rebar_shuffle: bool = False
    """Control: permute the residuals across rows, which keeps the correction's
    size and noise and removes its signal."""
    sf_action_std: float = 0.1
    """Sampling std of the score-function actor (the collection noise)."""
    sf_normalize_advantage: bool = True
    """Standardize the per-step advantages over the batch (PPO's practice)."""
    actor_source: str = "imagined"
    """``imagined``: the actor's H-step objective runs on the model's own
    rollout from a replay state (SuperMimic). ``real``: it runs along an
    H-step replay window re-simulated with the recorded noise held fixed
    (SVG noise inference): ``a_t = pi(o_t) + eta_t`` with the collector's
    action noise ``eta_t = a_t - mu_old(o_t)``, ``o_t`` carrying the
    collector's own sensor noise (keyed to the replay row), and
    ``x_{t+1} = integrate(x_t, f(x_t, a_t) + xi_t)`` with the model residual
    ``xi_t = target(s_t, s_{t+1}) - f(s_t, a_t)`` in the plain-increment or
    semi-implicit model's output coordinates. At the collecting policy
    the forward pass is the recording; the gradient flows through the model's
    Jacobians. Episode ends are the env's: a termination cuts the return (with
    the env's reward for the last transition), a timeout bootstraps V at the
    last state."""
    critic_source: str = "imagined"
    """``imagined``: TD(lambda) targets on the imagined rollout. ``real``:
    targets on recorded replay windows (the behaviour policy's returns, with
    the env's episode ends as for ``actor_source=real``)."""
    real_window_recent_steps: int = 50
    """Real windows start within the newest N rows per env, so the recorded
    actions come from recent policies (50 rows = 20 iterations at 2.5 env
    steps per iteration)."""
    actor_arch: str = "flat"
    """``flat``: one MLP over the whole policy observation. ``enc_dec``: NDM Gym's
    ``TrackingPolicy``: the goal (the task's last ``policy_goal_dim`` observation
    columns) passes an encoder MLP to a tanh latent of ``actor_latent_dim``, and a
    decoder MLP maps the latent and the proprio history to the action. Both MLPs
    have the ``actor_hidden`` widths (NDM Gym: [2048, 1024, 512, 256], 9.1M
    parameters on imitation-g1-v1), and Muon takes each MLP's own hidden matrices.
    ``policy_meta`` records the shape, so an inference load builds it."""
    actor_latent_dim: int = 32
    """``actor_arch=enc_dec``: width of the goal's latent (NDM Gym: 32)."""
    actor_hidden: list[int] = field(default_factory=lambda: [1024, 1024, 512, 256])
    actor_activation: str = "elu"
    """MLP activation by name (elu, silu, relu, gelu, tanh)."""
    actor_lr: float = 2.0e-4
    actor_opt: str = "adam"
    """``adam``: Adam on every parameter. ``muon``: Muon on the actor's hidden
    weight matrices, Adam with ``actor_betas`` on the rest, both at ``actor_lr``."""
    actor_betas: list[float] = field(default_factory=lambda: [0.9, 0.95])
    actor_lr_mult: float = 1.0
    """The actor's learning rate is ``actor_lr`` times the schedule times this,
    on Muon and Adam groups alike. The critic and dynamics model do not get it."""
    actor_lr_decay_return: float | None = None
    """Once the training return reaches this at a log row, ``actor_lr_mult``
    ramps linearly to 1 over ``actor_lr_decay_len`` iterations. The return is
    an ended episode's mean step reward over the task's ``max_step_reward``,
    averaged per step, then over the steps that ended an episode."""
    actor_lr_decay_len: int = 0
    """Length of that ramp in iterations."""
    actor_lr_decay_by: int | None = None
    """The ramp starts at the first log row at or after this iteration, at the
    latest. Without ``actor_lr_decay_return`` it is the only trigger, which NDM
    Gym's ``PolicyLR`` permits (its train_muscles uses it)."""
    actor_grad_clip_norm: float = 1.0
    actor_grad_clip_value: float = 0.1
    actor_output_scale: float = 0.01
    """Gain on the actor's last-layer initialization."""
    actor_mirror_symmetry: bool = field(default=False, kw_only=True)
    """Project the flat explicit G1 actor weights, gradients and input statistics
    onto exact left-right reflection equivariance."""
    actor_parity: bool = field(default=False, kw_only=True)
    """Use even/odd blocks of a paired flat actor for imagined BPTT only.
    Raw split-gradient diagnostics precede projection and change coordinates."""
    actor_residual: bool = False
    """The actor outputs an offset about the reference pose of frame f + 1 (NDM
    Gym's ``--sm_residual``): the action is ``actor(obs) + task.reference_setpoint(obs)``,
    with the reference read from the raw policy observation's goal. That sum is the
    action everywhere: the simulator, the replay, the dynamics model, the last-action
    observation and the action-rate term; collection adds its noise and the clamp
    after it. It applies in collection, imagination, the deployed policy and
    ``predict``, and ``policy_meta`` records it, so an inference load acts as the run
    did. Needs a task with ``reference_setpoint`` (the G1 task, explicit goal); refused
    with latent goals, ``actor_source=real`` and ``rebar``."""
    imag_start_perturb: float = 0.0
    """Std (m/s) of Gaussian kicks on the root's horizontal linear velocity at the
    start states of the actor update's imagined rollouts (NDM Gym's
    ``--imag_start_perturb``), so the actor also learns to recover from a push. The
    start's observation history stays the recorded one, as in NDM Gym, and the
    critic fits the kicked rollouts, which are the actor's. Other rollouts (probes,
    the critic of ``actor_source=real``) are not kicked. Needs a task with
    ``perturb_start`` (the G1 task); refused with ``actor_source=real``, whose actor runs
    on recorded windows. 0 is off and draws no random number."""
    reference_window: bool = False
    """Gather the reference rows of each imagined rollout once, at its start: the
    rows from the start frame through ``horizon`` steps plus the goal look-ahead, in
    one gather, which every read of the rollout (goals, rewards, terminations, the
    critic's inputs) then uses in place of a gather from the bank per step and per
    goal frame (``task.library.open_window``). The values read are the same; on a
    host-mapped bank (``env.library_host_mapped``) the per-step reads crossed
    PCIe. Needs a task whose library has ``open_window`` (G1TrackingTask); refused
    with ``actor_source=real`` and ``rebar``, whose rollouts read the bank by rank."""
    actor_ema: float = 0.0
    """Decay of an exponential moving average of the actor, one step per actor
    update; 0 is off. Collection and imagination use the live actor. The
    checkpoint's ``policy_state_dict`` holds the average, which is what
    evaluators score; ``policy_live_state_dict`` holds the live actor."""
    actor_ema_extra: list[float] = field(default_factory=list, kw_only=True)
    """Decays of further averages of the same live actor, which nothing in training
    reads. A checkpoint holds each under ``extra_policy_state_dicts``, keyed by
    ``str(decay)``; ``deployed_policy(..., ema_key="0.999")`` builds one, so decays
    compare within one run."""
    replay_risk_share: float = field(default=0.0, kw_only=True)
    """Fraction of imagination starts reserved for replay rows with observed
    termination risk above 0.5 eight steps later. Unused slots stay uniform."""

    # -- critic -----------------------------------------------------------------
    critic_hidden: list[int] = field(default_factory=lambda: [512, 256])
    critic_activation: str = "elu"
    critic_lr: float = 2.0e-4
    critic_epochs: int = 5
    critic_minibatches: int = 4
    critic_update_every: int = 1
    """Fit the critic every N policy iterations (on that iteration's imagined
    rollout). With ``critic_epochs`` / ``critic_minibatches`` this sets the
    critic's gradient steps per env frame; 10 / 3 / 1 reproduces PPO
    combo50b's 3 full-batch steps per 24-step rollout (ablation)."""
    critic_grad_clip_norm: float = 1.0
    critic_hl_gauss: bool = field(default=False, kw_only=True)
    """Fit scalar TD targets with HL-Gauss (64 bins over [-4, 4], sigma 0.75 bins).
    Bootstraps and policy gradients use the expected value."""

    ac_update_backend: str = "torch"
    """Compiled MLX pathwise updates on explicit imagined trajectories on MPS."""
    dynamics_update_backend: str = "torch"
    """MLX on MPS fits a structured MLP with Muon/Adam or AdamW. It publishes the
    model after all replay batches and saves moments in the native optimizer format.
    Requires task.mlx_dynamics_math; mbrl.no_sync uses the Torch backend."""

    # -- schedule ---------------------------------------------------------------
    fused_adam: bool = False
    """Fused Adam kernels for every optimizer: one launch per step. Changes
    rounding, so a resumed run must match its checkpoint."""
    lr_cosine_start_iter: int = field(default=0, kw_only=True)
    """Hold the base learning rate until this update before cosine decay."""
    lr_cosine_iters: int = 250_000
    lr_final_ratio: float = 0.03
    actor_lr_final_ratio: float | None = field(default=None, kw_only=True)
    """Optional actor-only cosine floor relative to actor_lr. Defaults to lr_final_ratio."""
    bf16: bool = True
    """bf16 autocast for the MLP matmuls (integration, FK, reward stay fp32)."""
    compile: bool = False
    """``torch.compile`` the imagined control step (actor, model, reward)."""
    elementwise_3x3: bool = False
    """Float32 batched matrix products with every dimension at most 3 become
    fused elementwise products inside compiled functions, instead of a cuBLAS
    call each. Patches inductor for the whole process, before the first compile:
    any other agent in the process gets it too. Changes rounding."""
    compile_eager: bool = False
    """Also compile what runs eagerly around the compiled steps: the critic's
    input, dynamics-model normalization features and collection features, each with ``dynamic=False``. Changes rounding."""
    combo_kernels: bool = False
    """Inductor launches independent kernels of a compiled graph together.
    Process-wide. On an RTX A4500 at the default sizes one measurement had it
    slower (693 against 668 ms per iteration) and a later one, with no other GPU
    client, faster (560 against 570), so measure it on the target GPU."""
    no_sync: bool = False
    """No host read in the update loop. The normalizers freeze on the device, and
    a window's valid rows are masked rather than indexed. A non-finite dynamics-model
    or actor step is skipped on the device and counted (``dynamics/nonfinite``,
    ``actor/nonfinite``). Imagination starts are the first valid ones of 2B uniform
    candidates; a log row raises if an invalid one survived, which needs fewer
    than half of the replay's rows valid. Real-window pathwise actors use device
    sampling bounds too; recorded critics and score correction still select a
    variable number of rows and are refused. Needs ``fused_adam``. Log rows still
    read the device."""
    overlap_env_step: bool = False
    """Run each update while the env computes a step, on an env that steps in two
    halves (``step_async`` and ``step_wait``; Steel Metal). An iteration's last
    steps carry one update each: the dynamics model's, then the actor and critic's.
    An update therefore samples the replay without the outcome of the step it
    runs beside, and the dynamics model no longer sees its iteration's steps. The
    initial replay fill is unchanged. Needs imagined actor and critic rollouts."""
    update_graphs: bool = False
    """Capture the dynamics-model update (every batch, from sampling to the optimizer
    step) and the actor-critic update (imagination, actor step, policy average,
    critic targets and every critic step) as one CUDA graph each, and replay them:
    two graph launches per iteration instead of thousands of kernel launches. Each
    update runs eagerly until it is ready (the replay ring full and the policy
    average started), then eagerly three more times on a side stream, then it is
    captured. The replay's write head lives
    on the device, and the optimizers are the capturable fused kernels with one
    device learning rate each, written in place every iteration, so the schedule and
    ``actor_lr_mult`` reach the graphs. The arithmetic is the ``no_sync`` loop's,
    except that a device learning rate is float32 where the plain fused kernel reads
    a float64, and Muon's step is the capturable form of ``MuonAdam``. The two graphs
    share one memory pool. A checkpoint load recaptures them. Needs ``no_sync``,
    ``fused_adam`` and a CUDA device; refused with ``critic_update_every`` > 1 (a host
    branch), the score-function estimator and the DiffSR model (not tested)."""
    graph_early: bool = False
    """With ``update_graphs``: the graphs do not wait for a full ring, so they warm up
    and capture at the first updates (NDM Gym's ``--graph_early``). The replay's fill
    level then lives on the device too, and sampling scales uniform floats by it
    (``rand * n``): the same distribution as ``torch.randint``, another random stream,
    so a run is not bit for bit the one without it."""
    log_interval_iters: int = 50
    log_split_gradients: bool = field(default=False, kw_only=True)
    """Log separate pathwise gradient norms for the immediate return and bootstrap."""
    ckpt_light: bool = False
    """Periodic checkpoints (``save_interval``) hold only the deployed policy and
    the counters, as ``policy_step_<frames>.pt``, written by a background
    thread. They score but cannot resume. The run's end still writes the full
    ``model_step_<frames>.pt``."""
    last_every_min: float = 0.0
    """With ``ckpt_light``: also write the full checkpoint, on the same thread,
    at the next periodic checkpoint once this many training minutes have passed
    since the last one, so a stopped run can resume. 0: only at the run's end."""
    eval_window: int = 32
    """Open-loop window used for the logged k-step prediction error."""
    eval_batch: int = 1024

    # -- evaluation-guided resets (NDM Gym's ``--eprobe_*``, from BlinkMimic) ---------
    eprobe_share: float = 0.0
    """Share of the env's training resets drawn from the bins before the places where
    the deployed policy (the average of ``actor_ema``, deterministic, the residual of
    ``actor_residual``) fails in a sweep of every clip under evaluation conditions; 0
    is off. The env runs the sweeps in a worker process (``make_eval_probe``; the G1 env):
    from iteration ``eprobe_start``, every ``eprobe_every`` iterations, one world per
    ``eprobe_tile`` frames of each clip starts a random lead of ``eprobe_lead_min`` to
    ``eprobe_lead_max`` frames earlier and runs to its tile's end. First failures add
    to per-bin counts that decay by ``eprobe_decay`` per sweep; each bin weighs its own
    count and the next ``eprobe_win`` bins of its clip. Needs ``actor_ema``. Training
    and evaluation share the clips, so evaluation outcomes on them feed the resets."""
    eprobe_tile: int = 300
    eprobe_max_worlds: int = 0
    """0 preserves the full sweep. Positive caps the worker's worlds and rotates
    shuffled training tiles without replacement. Only observed bins update their
    failure-rate EMA; unobserved bins retain their statistics. No evaluation-board
    membership enters the sampling. Geometry and RNG state survive full checkpoints.
    Sampled mode requires eprobe_async=0 until overlapping execution is qualified."""
    eprobe_lead_min: int = 200
    eprobe_lead_max: int = 450
    eprobe_every: int = 250
    eprobe_start: int = 1250
    eprobe_win: int = 10
    eprobe_decay: float = 0.5
    eprobe_graph: bool = False
    """The worker replays its env step as CUDA graphs (``env.step_mode=graph``)
    and runs all lead + tile steps of a sweep; without it, the eager step of
    ``imitation-g1-v1`` until every probe is done."""
    eprobe_async: int = 0
    """A sweep's failures apply ``ceil(steps / eprobe_async)`` iterations after it
    starts (steps = lead + tile; the first sweep three fewer, BlinkMimic's warm-up),
    before that iteration's collection, waiting for the worker if needed; 0 applies
    them at the start iteration. Needs ``eprobe_graph``."""


#: ``mbrl.eprobe_*`` fields that only ``eprobe_share`` > 0 reads.
EPROBE_FIELDS = (
    "eprobe_tile",
    "eprobe_max_worlds",
    "eprobe_lead_min",
    "eprobe_lead_max",
    "eprobe_every",
    "eprobe_start",
    "eprobe_win",
    "eprobe_decay",
    "eprobe_graph",
    "eprobe_async",
)


def validate_eprobe(mbrl: ModelBasedConfig, task: Any) -> None:
    """``mbrl.eprobe_*``: NDM Gym's ``check_eprobe_args``, plus what this port needs.

    Off, every other ``eprobe_*`` field must keep its default (a setting nothing
    reads); NDM Gym refuses only ``--eprobe_graph`` and ``--eprobe_async`` there.
    On, the task's env must offer ``make_eval_probe`` and the goal be explicit,
    because the worker builds the explicit-goal policy.
    """
    if not 0.0 <= mbrl.eprobe_share < 1.0:
        msg = f"mbrl.eprobe_share must be in [0, 1), got {mbrl.eprobe_share}."
        raise ValueError(msg)
    if mbrl.eprobe_share == 0:
        default = ModelBasedConfig()
        changed = [
            name
            for name in EPROBE_FIELDS
            if getattr(mbrl, name) != getattr(default, name)
        ]
        if changed:
            msg = f"mbrl.{changed[0]} sets the evaluation-guided resets; set mbrl.eprobe_share."
            raise ValueError(msg)
        return
    if mbrl.actor_ema <= 0:
        msg = "mbrl.eprobe_share sweeps the policy average: set mbrl.actor_ema."
        raise ValueError(msg)
    if (
        not isinstance(mbrl.eprobe_max_worlds, int)
        or isinstance(mbrl.eprobe_max_worlds, bool)
        or mbrl.eprobe_max_worlds < 0
    ):
        msg = "mbrl.eprobe_max_worlds must be an integer at least 0."
        raise ValueError(msg)
    if mbrl.eprobe_max_worlds and mbrl.eprobe_async:
        msg = "sampled probes require mbrl.eprobe_async=0; overlapping execution is not qualified."
        raise ValueError(msg)
    if (
        mbrl.eprobe_tile < 1
        or mbrl.eprobe_every < 1
        or mbrl.eprobe_win < 0
        or not 0 <= mbrl.eprobe_lead_min <= mbrl.eprobe_lead_max
    ):
        msg = "mbrl.eprobe_tile >= 1, mbrl.eprobe_every >= 1, mbrl.eprobe_win >= 0, 0 <= mbrl.eprobe_lead_min <= mbrl.eprobe_lead_max."
        raise ValueError(msg)
    if mbrl.eprobe_start < 0:
        msg = f"mbrl.eprobe_start is an iteration, at least 0; got {mbrl.eprobe_start}."
        raise ValueError(msg)
    if not 0.0 <= mbrl.eprobe_decay <= 1.0:
        msg = f"mbrl.eprobe_decay must be in [0, 1], got {mbrl.eprobe_decay}."
        raise ValueError(msg)
    if mbrl.eprobe_async < 0 or (mbrl.eprobe_async and not mbrl.eprobe_graph):
        msg = "mbrl.eprobe_async needs mbrl.eprobe_graph."
        raise ValueError(msg)
    if (
        mbrl.eprobe_async
        and math.ceil((mbrl.eprobe_lead_max + mbrl.eprobe_tile) / mbrl.eprobe_async)
        >= mbrl.eprobe_every
    ):
        msg = "mbrl.eprobe_async too small: a sweep would not apply before the next one starts."
        raise ValueError(msg)
    if str(mbrl.goal) != "explicit" or str(mbrl.goal_encoder):
        msg = "mbrl.eprobe_share: the probe worker builds the explicit-goal policy; a latent goal has none."
        raise ValueError(msg)
    env = getattr(task, "isaac_env", None)
    if getattr(env, "make_eval_probe", None) is None:
        msg = "mbrl.eprobe_share needs an env with an evaluation probe (make_eval_probe; the G1 env)."
        raise ValueError(msg)


@dataclass
class ModelBasedTrainerConfig(AlgorithmConfig):
    """Trainer configuration; the agent's hyperparameters live under ``mbrl``."""

    mbrl: ModelBasedConfig = field(default_factory=ModelBasedConfig)

    def __post_init__(self) -> None:
        # The agent builds its own actor, critic and dynamics model from
        # ``mbrl``; the generic value-function slot stays empty.
        self.value_function = None


def validate_residual(
    task: Any, *, goal: str = "explicit", goal_encoder: str = ""
) -> None:
    """``mbrl.actor_residual``, or an inference load of a residual checkpoint: the task
    must read the reference pose from an explicit goal."""
    if goal != "explicit" or goal_encoder:
        msg = "mbrl.actor_residual reads the reference pose from the explicit goal; a latent goal does not hold it."
        raise ValueError(msg)
    for name in ("reference_setpoint", "bind_reference_setpoint"):
        if getattr(task, name, None) is None:
            msg = f"mbrl.actor_residual needs the task's {name} (G1TrackingTask)."
            raise ValueError(msg)


def supports_mlx_ac(mbrl, device):
    return (
        str(device).split(":")[0] == "mps"
        and mbrl.goal == "explicit"
        and mbrl.actor_estimator == "pathwise"
        and mbrl.actor_source == mbrl.critic_source == "imagined"
        and mbrl.actor_arch == "flat"
        and mbrl.dynamics_structured
        and mbrl.dynamics_model == "mlp"
        and not mbrl.no_sync
        and not mbrl.update_graphs
    )


def validate_options(config: ModelBasedTrainerConfig, task: Any) -> None:
    """Refuse option values and combinations ``MBRL`` cannot honour.

    The one place for option dependencies: a combination that would do
    nothing, or do something else than it says, fails here at construction.
    The default config passes. Env-side pairs belong in ``ImitationG1EnvCfg``.
    """
    mbrl = config.mbrl
    if not math.isfinite(mbrl.dynamics_huber_delta) or mbrl.dynamics_huber_delta < 0:
        raise ValueError("mbrl.dynamics_huber_delta must be finite and >= 0.")
    if mbrl.dynamics_huber_delta and mbrl.dynamics_update_backend != "torch":
        raise ValueError("mbrl.dynamics_huber_delta requires the Torch rollout loss.")
    if mbrl.critic_hl_gauss and mbrl.ac_update_backend != "torch":
        raise ValueError("mbrl.critic_hl_gauss requires a Torch critic.")
    extra = list(mbrl.actor_ema_extra)
    if not all(0.0 < decay < 1.0 for decay in extra) or len(set(extra)) != len(extra):
        msg = f"mbrl.actor_ema_extra must hold distinct decays in (0, 1), got {extra}."
        raise ValueError(msg)
    if extra and mbrl.ac_update_backend != "torch":
        msg = "mbrl.actor_ema_extra needs mbrl.ac_update_backend=torch."
        raise ValueError(msg)
    if (
        mbrl.actor_lr_final_ratio is not None
        and not 0 <= mbrl.actor_lr_final_ratio <= 1
    ):
        raise ValueError("mbrl.actor_lr_final_ratio must be in [0, 1].")
    if (
        mbrl.lr_cosine_start_iter
        and not 0 < mbrl.lr_cosine_start_iter < mbrl.lr_cosine_iters
    ):
        raise ValueError(
            "mbrl.lr_cosine_start_iter must be zero or precede lr_cosine_iters."
        )
    if mbrl.dynamics_fused_feet and (
        not mbrl.dynamics_foot_support
        or not callable(getattr(task, "bind_fused_feet", None))
        or mbrl.ac_update_backend != "torch"
    ):
        raise ValueError(
            "mbrl.dynamics_fused_feet requires G1 sole features and first-order Torch updates."
        )
    if mbrl.dynamics_foot_support and not mbrl.dynamics_drive_error:
        raise ValueError(
            "mbrl.dynamics_foot_support requires mbrl.dynamics_drive_error."
        )
    if mbrl.dynamics_drive_error and (
        not callable(getattr(task, "bind_drive_error", None))
        or mbrl.dynamics_update_backend != "torch"
        or mbrl.ac_update_backend != "torch"
        or mbrl.dynamics_model != "mlp"
    ):
        raise ValueError("mbrl.dynamics_drive_error requires G1 and Torch MLP updates.")
    if not 0.0 < mbrl.leg_clearance_margin <= 0.1:
        raise ValueError("mbrl.leg_clearance_margin must be in (0, 0.1] metres.")
    steps = getattr(mbrl, "tracking_batch_steps", 1)
    if type(steps) is not int or steps < 1 or mbrl.horizon % steps:
        raise ValueError(
            "mbrl.tracking_batch_steps must be a positive divisor of horizon."
        )
    short = getattr(mbrl, "short_horizon_iters", 0)
    if type(short) is not int or short < 0:
        raise ValueError("mbrl.short_horizon_iters must be a nonnegative integer.")
    if short and not (
        mbrl.horizon == 32
        and 16 % steps == 0
        and mbrl.actor_horizon == 0
        and mbrl.actor_source == mbrl.critic_source == "imagined"
        and mbrl.actor_estimator == "pathwise"
        and mbrl.ac_update_backend == "torch"
    ):
        raise ValueError(
            "mbrl.short_horizon_iters requires imagined pathwise Torch updates, "
            "horizon=32, actor_horizon=0 and tracking_batch_steps dividing 16."
        )
    if steps > 1 and (
        mbrl.actor_local_aux_weight <= 0
        or not mbrl.reference_window
        or mbrl.actor_arch != "flat"
        or 0 < mbrl.actor_horizon < mbrl.horizon
    ):
        raise ValueError(
            "mbrl.tracking_batch_steps > 1 requires full-horizon flat G1 tracking "
            "with reference_window and actor_local_aux_weight > 0."
        )
    if mbrl.critic_local_aux and mbrl.actor_local_aux_weight <= 0:
        raise ValueError(
            "mbrl.critic_local_aux requires positive mbrl.actor_local_aux_weight."
        )
    share = getattr(mbrl, "replay_risk_share", 0.0)
    if not 0 <= share <= 1:
        raise ValueError("mbrl.replay_risk_share must be in [0, 1].")
    if share and not (
        mbrl.no_sync
        and mbrl.actor_source == "imagined"
        and mbrl.actor_estimator == "pathwise"
        and mbrl.ac_update_backend == "torch"
        and callable(getattr(task, "valid_imagination_start", None))
        and callable(getattr(task, "termination_risk", None))
    ):
        raise ValueError(
            "mbrl.replay_risk_share needs no_sync imagined pathwise Torch updates, "
            "a state critic, valid_imagination_start and termination_risk."
        )
    if mbrl.actor_drift_mode not in ("exp", "huber", "huber_regime"):
        raise ValueError(
            f"mbrl.actor_drift_mode must be 'exp', 'huber' or 'huber_regime', got {mbrl.actor_drift_mode!r}."
        )
    if getattr(mbrl, "actor_parity", False) and (
        not mbrl.actor_mirror_symmetry
        or mbrl.actor_arch != "flat"
        or not mbrl.actor_hidden
        or mbrl.actor_source != "imagined"
        or mbrl.actor_estimator != "pathwise"
        or mbrl.ac_update_backend != "torch"
    ):
        raise ValueError(
            "mbrl.actor_parity needs a flat mirrored actor with hidden layers, "
            "and imagined pathwise Torch updates."
        )
    if mbrl.actor_mirror_symmetry and (
        not callable(getattr(task, "bind_mirror", None))
        or mbrl.actor_arch != "flat"
        or not mbrl.actor_hidden
        or mbrl.goal != "explicit"
        or mbrl.ac_update_backend != "torch"
    ):
        raise ValueError(
            "mbrl.actor_mirror_symmetry requires a flat explicit G1 actor with bind_mirror and Torch updates."
        )
    for option, method in (
        ("actor_drift_weight", "root_drift"),
        ("actor_local_aux_weight", "actor_tracking_aux"),
        ("leg_clearance_weight", "build_leg_clearance"),
    ):
        weight = getattr(mbrl, option)
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(f"mbrl.{option} must be finite and nonnegative.")
        if weight and (
            not callable(getattr(task, method, None))
            or mbrl.actor_source != "imagined"
            or mbrl.actor_estimator != "pathwise"
            or mbrl.ac_update_backend != "torch"
        ):
            raise ValueError(
                f"mbrl.{option} requires G1 imagined pathwise Torch updates."
            )
    if not 0.0 <= mbrl.actor_ema < 1.0:
        msg = f"mbrl.actor_ema must be in [0, 1), got {mbrl.actor_ema}."
        raise ValueError(msg)
    if mbrl.ckpt_light and int(config.save_interval) <= 0:
        msg = "mbrl.ckpt_light changes the periodic checkpoints; set save_interval, or there are none."
        raise ValueError(msg)
    if mbrl.last_every_min < 0:
        msg = f"mbrl.last_every_min must not be negative, got {mbrl.last_every_min}."
        raise ValueError(msg)
    if mbrl.last_every_min > 0 and not mbrl.ckpt_light:
        msg = "mbrl.last_every_min needs mbrl.ckpt_light: without it every periodic checkpoint is already full."
        raise ValueError(msg)
    if mbrl.actor_lr_mult <= 0:
        msg = f"mbrl.actor_lr_mult must be positive, got {mbrl.actor_lr_mult}."
        raise ValueError(msg)
    if mbrl.actor_lr_decay_return is None and mbrl.actor_lr_decay_by is None:
        if mbrl.actor_lr_decay_len != 0:
            msg = "mbrl.actor_lr_decay_len needs a trigger: mbrl.actor_lr_decay_return or mbrl.actor_lr_decay_by."
            raise ValueError(msg)
    else:
        if mbrl.actor_lr_mult == 1:
            msg = "mbrl.actor_lr_decay_return and mbrl.actor_lr_decay_by decay mbrl.actor_lr_mult, which is 1."
            raise ValueError(msg)
        if mbrl.actor_lr_decay_len < 1:
            msg = f"mbrl.actor_lr_decay_len must be at least 1 with a trigger, got {mbrl.actor_lr_decay_len}."
            raise ValueError(msg)
        if mbrl.actor_lr_decay_by is not None and mbrl.actor_lr_decay_by < 1:
            msg = f"mbrl.actor_lr_decay_by must be at least 1, got {mbrl.actor_lr_decay_by}."
            raise ValueError(msg)
        if mbrl.actor_lr_decay_return is not None:
            if mbrl.actor_lr_decay_return <= 0:
                msg = f"mbrl.actor_lr_decay_return must be positive, got {mbrl.actor_lr_decay_return}."
                raise ValueError(msg)
            if getattr(task, "max_step_reward", None) is None:
                msg = "mbrl.actor_lr_decay_return needs the task's max_step_reward, which scales the training return."
                raise ValueError(msg)
    for name in ("actor_opt", "dynamics_opt"):
        if getattr(mbrl, name) not in ("adam", "muon"):
            msg = f"mbrl.{name} must be 'adam' or 'muon', got {getattr(mbrl, name)!r}."
            raise ValueError(msg)
    if mbrl.dynamics_opt == "muon":
        if mbrl.dynamics_model != "mlp":
            msg = f"mbrl.dynamics_opt=muon runs on the MLP dynamics model, not dynamics_model={mbrl.dynamics_model!r}."
            raise ValueError(msg)
    if mbrl.dynamics_weight_decay < 0:
        raise ValueError("mbrl.dynamics_weight_decay must be nonnegative")
    for name in ("elementwise_3x3", "compile_eager", "combo_kernels"):
        if getattr(mbrl, name) and not mbrl.compile:
            msg = f"mbrl.{name} acts inside compiled functions; set mbrl.compile."
            raise ValueError(msg)
    if mbrl.reference_window:
        if getattr(getattr(task, "library", None), "open_window", None) is None:
            msg = "mbrl.reference_window needs a task whose library has open_window (G1TrackingTask)."
            raise ValueError(msg)
        if mbrl.actor_source == "real" or str(mbrl.actor_estimator) == "rebar":
            msg = "mbrl.reference_window serves imagined rollouts; refused with actor_source=real and rebar."
            raise ValueError(msg)
    if mbrl.goal_table and getattr(task, "goal_depends_on_state", True):
        msg = "mbrl.goal_table needs a task whose goal is a function of the reference frame alone."
        raise ValueError(msg)
    if (
        mbrl.reference_body_table
        and getattr(task, "build_reference_tables", None) is None
    ):
        msg = "mbrl.reference_body_table needs a task with a reference table (G1TrackingTask)."
        raise ValueError(msg)
    if not 0.0 <= mbrl.dynamics_mirror <= 1.0:
        msg = f"mbrl.dynamics_mirror must be in [0, 1], got {mbrl.dynamics_mirror}."
        raise ValueError(msg)
    if mbrl.dynamics_mirror > 0:
        for name in ("mirror_window", "bind_mirror"):
            if getattr(task, name, None) is None:
                msg = f"mbrl.dynamics_mirror needs the task's {name} (G1TrackingTask)."
                raise ValueError(msg)
        if int(mbrl.dynamics_batch_size * mbrl.dynamics_mirror) < 1:
            msg = f"mbrl.dynamics_mirror={mbrl.dynamics_mirror} of mbrl.dynamics_batch_size={mbrl.dynamics_batch_size} mirrors no window."
            raise ValueError(msg)
    if mbrl.dynamics_structured:
        for name in ("structured_targets", "structured_integrate", "bind_structured"):
            if getattr(task, name, None) is None:
                msg = f"mbrl.dynamics_structured needs the task's {name} (G1TrackingTask)."
                raise ValueError(msg)
        if mbrl.dynamics_model != "mlp":
            msg = f"mbrl.dynamics_structured is the MLP dynamics model's output layout, not dynamics_model={mbrl.dynamics_model!r}."
            raise ValueError(msg)
    if mbrl.actor_residual:
        validate_residual(
            task, goal=str(mbrl.goal), goal_encoder=str(mbrl.goal_encoder)
        )
        if mbrl.actor_source == "real" or mbrl.actor_estimator == "rebar":
            msg = "mbrl.actor_residual runs on imagined rollouts; real windows and rebar re-simulate the old actions without it."
            raise ValueError(msg)
    if mbrl.imag_start_perturb < 0:
        msg = f"mbrl.imag_start_perturb is a standard deviation; got {mbrl.imag_start_perturb}."
        raise ValueError(msg)
    if mbrl.imag_start_perturb > 0:
        if getattr(task, "perturb_start", None) is None:
            msg = "mbrl.imag_start_perturb needs the task's perturb_start (G1TrackingTask)."
            raise ValueError(msg)
        if mbrl.actor_source == "real":
            msg = "mbrl.imag_start_perturb kicks imagined starts; actor_source=real runs the actor on recorded windows."
            raise ValueError(msg)
    if mbrl.skill_bf16 and getattr(task, "skill_bf16", None) is not True:
        msg = "mbrl.skill_bf16 needs a latent-goal task that takes it (G1LatentTrackingTask: mbrl.goal=z)."
        raise ValueError(msg)
    if mbrl.contact_reward < 0:
        msg = f"mbrl.contact_reward is a weight, at least 0; got {mbrl.contact_reward}."
        raise ValueError(msg)
    if mbrl.ref_contact_fix and mbrl.contact_reward == 0:
        msg = "mbrl.ref_contact_fix calibrates mbrl.contact_reward's reference; set mbrl.contact_reward."
        raise ValueError(msg)
    if mbrl.contact_reward > 0:
        taken = (
            getattr(task, "contact_reward", None),
            getattr(task, "ref_contact_fix", None),
        )
        if taken != (mbrl.contact_reward, mbrl.ref_contact_fix):
            msg = f"mbrl.contact_reward needs a task that takes it (G1TrackingTask); this one holds {taken}."
            raise ValueError(msg)
    for name in ("fit_terminal_transitions", "norm_from_collection"):
        if getattr(mbrl, name) and not getattr(task, "final_obs_is_post_step", False):
            msg = f"mbrl.{name} reads the true state after a step from final_obs, which this task's env does not hold."
            raise ValueError(msg)
    if mbrl.ac_update_backend not in ("torch", "mlx"):
        raise ValueError("mbrl.ac_update_backend must be torch or mlx")
    if mbrl.ac_update_backend == "mlx" and not (
        supports_mlx_ac(mbrl, config.device)
        and callable(getattr(task, "mlx_task", None))
    ):
        raise ValueError(
            "MLX actor-critic requires MPS, explicit flat pathwise imagined rollouts, structured MLP dynamics, mlx_task and no CUDA graph/no_sync options"
        )
    if mbrl.dynamics_update_backend not in ("torch", "mlx"):
        msg = f"mbrl.dynamics_update_backend must be torch or mlx, got {mbrl.dynamics_update_backend!r}."
        raise ValueError(msg)
    if mbrl.dynamics_update_backend == "mlx":
        if not (mbrl.dynamics_structured and mbrl.dynamics_model == "mlp"):
            msg = "mbrl.dynamics_update_backend=mlx covers mbrl.dynamics_structured with mbrl.dynamics_model=mlp."
            raise ValueError(msg)
        if mbrl.no_sync:
            msg = "mbrl.dynamics_update_backend=mlx does not cover mbrl.no_sync."
            raise ValueError(msg)
        if not hasattr(task, "mlx_dynamics_math"):
            msg = "mbrl.dynamics_update_backend=mlx needs a task with mlx_dynamics_math (G1TrackingTask)."
            raise ValueError(msg)
    if mbrl.no_sync:
        if not mbrl.fused_adam:
            msg = "mbrl.no_sync skips a non-finite step with the fused Adam; set mbrl.fused_adam."
            raise ValueError(msg)
        if mbrl.critic_source == "real":
            msg = "mbrl.no_sync needs an imagined critic: the real critic selects a variable number of recorded rows."
            raise ValueError(msg)
        if mbrl.actor_estimator == "rebar":
            msg = "mbrl.no_sync does not cover rebar's variable-size score-correction diagnostics."
            raise ValueError(msg)
    if mbrl.overlap_env_step and "real" in (mbrl.actor_source, mbrl.critic_source):
        msg = "mbrl.overlap_env_step updates beside a step whose outcome is not recorded yet; recorded actor and critic windows read it."
        raise ValueError(msg)
    if mbrl.graph_early and not mbrl.update_graphs:
        msg = "mbrl.graph_early sets when mbrl.update_graphs captures; set mbrl.update_graphs."
        raise ValueError(msg)
    if mbrl.update_graphs:
        if not (mbrl.no_sync and mbrl.fused_adam):
            msg = "mbrl.update_graphs captures the no_sync loop with capturable fused optimizers; set mbrl.no_sync and mbrl.fused_adam."
            raise ValueError(msg)
        device = str(config.device)
        if not (
            device.startswith("cuda")
            or (device == "auto" and torch.cuda.is_available())
        ):
            msg = f"mbrl.update_graphs captures CUDA graphs; the device is {device!r}."
            raise ValueError(msg)
        if mbrl.critic_update_every != 1:
            msg = "mbrl.update_graphs captures the critic fit with the actor; mbrl.critic_update_every must be 1."
            raise ValueError(msg)
        if mbrl.actor_estimator != "pathwise":
            msg = f"mbrl.update_graphs is tested with the pathwise actor only, not actor_estimator={mbrl.actor_estimator!r}."
            raise ValueError(msg)
        if mbrl.dynamics_model != "mlp":
            msg = f"mbrl.update_graphs is tested with the MLP dynamics model only, not dynamics_model={mbrl.dynamics_model!r}."
            raise ValueError(msg)
    if mbrl.actor_arch not in ("flat", "enc_dec"):
        msg = f"mbrl.actor_arch must be 'flat' or 'enc_dec', got {mbrl.actor_arch!r}."
        raise ValueError(msg)
    if mbrl.actor_arch == "enc_dec":
        goal = getattr(task, "policy_goal_dim", None)
        if goal is None:
            msg = "mbrl.actor_arch=enc_dec splits off the goal by the task's policy_goal_dim (G1TrackingTask)."
            raise ValueError(msg)
        if not 0 < goal < task.policy_obs_dim:
            msg = f"mbrl.actor_arch=enc_dec: a goal of {goal} of {task.policy_obs_dim} columns leaves no other input."
            raise ValueError(msg)
        if mbrl.actor_latent_dim < 1:
            msg = f"mbrl.actor_latent_dim must be at least 1, got {mbrl.actor_latent_dim}."
            raise ValueError(msg)
    elif mbrl.actor_latent_dim != ModelBasedConfig.actor_latent_dim:
        msg = f"mbrl.actor_latent_dim={mbrl.actor_latent_dim} sets the latent of mbrl.actor_arch=enc_dec; the flat actor has none."
        raise ValueError(msg)
    validate_eprobe(mbrl, task)
    # Muon skips each MLP's first and last Linear: one hidden layer leaves it nothing.
    for name, hidden, opt in (
        ("dynamics_hidden", mbrl.dynamics_hidden, mbrl.dynamics_opt),
        ("actor_hidden", mbrl.actor_hidden, mbrl.actor_opt),
    ):
        if opt == "muon" and len(hidden) < 2:
            msg = f"Muon needs a hidden weight matrix: mbrl.{name} must have at least two layers, got {list(hidden)}."
            raise ValueError(msg)
    for name in ("actor_source", "critic_source"):
        if getattr(mbrl, name) not in ("imagined", "real"):
            msg = f"mbrl.{name} must be 'imagined' or 'real', got {getattr(mbrl, name)!r}."
            raise ValueError(msg)
    if mbrl.actor_source == "real" and 0 < mbrl.actor_horizon < mbrl.horizon:
        msg = "mbrl.actor_source=real uses the window length mbrl.horizon; leave mbrl.actor_horizon at 0."
        raise ValueError(msg)
    if mbrl.actor_estimator not in ("pathwise", "score_function", "rebar"):
        msg = f"mbrl.actor_estimator must be 'pathwise', 'score_function' or 'rebar', got {mbrl.actor_estimator!r}."
        raise ValueError(msg)
    if mbrl.actor_estimator == "rebar" and mbrl.actor_source != "real":
        msg = "mbrl.actor_estimator=rebar corrects the real-window gradient (actor_source=real)."
        raise ValueError(msg)
    if mbrl.actor_estimator == "score_function" and mbrl.actor_source == "real":
        msg = "mbrl.actor_estimator=score_function runs on imagined rollouts only (actor_source=imagined)."
        raise ValueError(msg)
