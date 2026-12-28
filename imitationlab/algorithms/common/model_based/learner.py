"""Model-based BPTT actor-critic (SuperMimic, arXiv 2610.28480).

One iteration:

1. **Collect** ``env_steps_per_iter`` vectorized simulator steps with the
   deterministic actor plus N(0, sigma^2) action noise into a per-env replay.
2. **Fit** the dynamics model on ``dynamics_batches_per_iter`` batches of k-step
   windows, rolled out autoregressively on the logged actions with gradients
   through every step; the error of each step is expressed in the true state's
   frames and divided by the increment scale.
3. **Improve the actor**: from replay states (history rebuilt as the env's
   buffer holds it), imagine H steps through the frozen model with fresh sensor
   noise and backpropagate J = sum_t gamma^t c_t r_t + gamma^H c_H V(s_H),
   c_{t+1} = c_t (1 - d_{t+1}), through the model's Jacobians (or, with
   ``actor_estimator=score_function``, estimate the same gradient by the
   likelihood ratio of sampled actions on the same rollouts, model detached).
4. **Fit the critic** to GAE(lambda) targets of the detached imagined rollout.

The task model (``task.DynamicsTask``) supplies states, features, reward and
termination; this module is task-agnostic. The simulator is stepped directly
(the Isaac env under the TorchRL wrapper); the TorchRL policy module
``collector_policy`` maps the env's observation TensorDict to the deterministic
action for evaluators.
"""

from __future__ import annotations

import dataclasses
import math
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, MutableMapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch._dynamo
from tensordict.nn import TensorDictModule
from torch import Tensor, nn
from torchrl.envs import TransformedEnv

from imitationlab.algorithms.common.model_based.config import (
    ModelBasedTrainerConfig,
    validate_options,
    validate_residual,
)
from imitationlab.algorithms.common.model_based.muon import (
    MuonAdam,
    restore_legacy_mlx_moments,
)
from imitationlab.algorithms.common.model_based.networks import (
    Critic,
    DynamicsModel,
    HistogramCritic,
    RunningNorm,
    build_actor,
)
from imitationlab.algorithms.common.model_based.replay import (
    SequenceReplay,
    rollout_mask,
)
from imitationlab.algorithms.common.model_based.speed_options import (
    ActorAverage,
    ActorLR,
    CheckpointWriter,
    GraphedUpdate,
    apply_compile_options,
    atomic_save,
    cpu_snapshot,
    device_work_submitter,
    full_checkpoint_due,
    gated_step,
    set_lr,
    update_norm_on_device,
    zero_nonfinite_grads,
)
from imitationlab.algorithms.common.model_based.task import (
    DynamicsTask,
    load_task,
)
from imitationlab.runners.algorithm_runtime import (
    AlgorithmRuntime,
    honours_train_time_budget,
)
from imitationlab.runners.metrics import TrainingMetadata
from imitationlab.algorithms.common.returns import lambda_returns
from imitationlab.algorithms.common.model_based.metrics import DEVICE_COUNTS

ARCH_TAG = "mbrl-v1"
RESUME_MATCH: dict[str, Any] = {
    "short_horizon_iters": 0,
    "actor_ema_extra": [],
    "actor_mirror_symmetry": False,
    "dynamics_drive_error": False,
    "dynamics_foot_support": False,
    "critic_hl_gauss": False,
    "actor_ema": 0.0,
    "fused_adam": False,
    "actor_opt": "adam",
    "dynamics_opt": "adam",
    "actor_residual": False,
    "dynamics_structured": False,
}
"""``mbrl`` fields a resumed run must share with its checkpoint, with the value a
checkpoint from before the field implies: they set which optimizers and which
policy entries the checkpoint holds, and what the actor's output means."""
ACTOR_SHAPE_KEYS = (
    "actor_arch",
    "actor_hidden",
    "actor_activation",
    "actor_latent_dim",
    "actor_goal_dim",
)
"""``policy_meta`` entries that set the actor's shape (``mbrl.actor_arch``)."""
LIGHT_CHECKPOINT_KEYS = (
    "policy_state_dict",
    "policy_meta",
    "dynamics_config",
    "task",
    "iteration",
    "cumulative_env_frames",
    "cumulative_train_seconds",
)


def actor_shape(meta: dict[str, Any]) -> dict[str, Any]:
    """The actor's shape in ``policy_meta``, with what a checkpoint from before an
    entry implies: a flat ELU MLP."""
    shape = {
        "actor_arch": str(meta.get("actor_arch", "flat")),
        "actor_hidden": [int(h) for h in meta.get("actor_hidden", [])],
        "actor_activation": str(meta.get("actor_activation", "elu")).lower(),
    }
    if shape["actor_arch"] != "flat":
        shape["actor_latent_dim"] = meta.get("actor_latent_dim")
        shape["actor_goal_dim"] = meta.get("actor_goal_dim")
    return shape


def _find_isaac_env(env: Any) -> Any:
    stack, seen = [env], set()
    while stack:
        cur = stack.pop()
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        if hasattr(cur, "step") and hasattr(cur, "reward_manager"):
            return cur
        for attr in ("base_env", "_env", "env", "unwrapped"):
            nxt = getattr(cur, attr, None)
            if nxt is not None:
                stack.append(nxt)
    msg = "MBRL needs an Isaac Lab manager-based env under the TorchRL wrapper."
    raise RuntimeError(msg)


def _plain(value: Any) -> Any:
    """Builtin copy of a config value (configclass wraps some strings), so a
    checkpoint loads without the config's own packages."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, str):
        return str(value)
    return value


def _read_scalars(values: dict[str, Any]) -> dict[str, float]:
    """``{name: float(value)}`` in the same order, with one host read for all
    device tensors instead of one each. A float32 value reaches float64 exactly
    either way, so the numbers are ``float``'s."""
    on_device = [
        k
        for k, v in values.items()
        if isinstance(v, Tensor) and v.device.type not in ("cpu", "mps")
    ]
    read: dict[str, float] = {}
    if on_device:
        stacked = torch.stack(
            [values[k].detach().reshape(()).double() for k in on_device]
        )
        read = dict(zip(on_device, stacked.tolist(), strict=True))
    return {k: read[k] if k in read else float(v) for k, v in values.items()}


def _rollout_loss(z: Tensor, delta: float) -> Tensor:
    """Per-transition normalized error with MSE curvature near zero."""
    if not delta:
        return z.square().mean(-1)
    return (
        nn.functional.huber_loss(
            z, torch.zeros_like(z), delta=delta, reduction="none"
        ).mean(-1)
        * 2.0
    )


def _network_to(module: nn.Module, device: torch.device | str) -> nn.Module:
    # MPS cannot transfer the float64 RunningNorm sample counter. Its integer
    # count remains exact across long runs and loads older floating counters.
    if torch.device(device).type == "mps":
        for layer in module.modules():
            if isinstance(layer, RunningNorm):
                layer.count = layer.count.long()
    return module.to(device)


def _stacked(update: Callable[[dict[str, list]], None]) -> dict[str, Tensor]:
    """``update``'s metrics, one stacked device tensor per name: the outputs a
    captured update returns (``mbrl.update_graphs``)."""
    metrics: dict[str, list] = defaultdict(list)
    update(metrics)
    return {key: torch.stack(values) for key, values in metrics.items()}


class ModelBasedPolicy(nn.Module):
    """Deployed policy: env observation tensors -> deterministic action.
    ``residual`` (``mbrl.actor_residual``) adds the task's reference setpoint."""

    def __init__(
        self, task: DynamicsTask, actor: nn.Module, bf16: bool, residual: bool = False
    ) -> None:
        super().__init__()
        self.task = task
        self.actor = actor
        self.bf16 = bf16
        self.residual = residual

    def forward(self, *tensors: Tensor) -> Tensor:
        obs = self.task.policy_obs_from_env(*tensors)
        action = self.actor(obs, bf16=self.bf16)
        if self.residual:
            action = action + self.task.reference_setpoint(obs)  # type: ignore[attr-defined]
        return action


def average_state_dict(
    data: dict[str, Any], ema_key: str | None = None
) -> dict[str, Any]:
    """The policy weights in the checkpoint payload ``data``: the deployed policy, or
    with ``ema_key`` the ``mbrl.actor_ema_extra`` average of that decay ("0.999")."""
    if ema_key is None:
        return data["policy_state_dict"]
    extra = data.get("extra_policy_state_dicts") or {}
    if ema_key not in extra:
        msg = f"the checkpoint holds no average {ema_key!r}; mbrl.actor_ema_extra saved {sorted(extra)}."
        raise KeyError(msg)
    return extra[ema_key]


def deployed_policy(
    env: Any,
    data: dict[str, Any],
    device: torch.device | str,
    *,
    ema_key: str | None = None,
) -> TensorDictModule:
    """The policy ``MBRL.load_policy`` deploys from the checkpoint payload ``data``,
    built without an agent: the task of ``policy_meta["task_model"]`` on ``env`` with
    the checkpoint's sensor noise, the checkpoint's actor shape, bf16 and residual, and
    ``policy_state_dict`` loaded strictly. The interface checks are ``load_policy``'s.
    ``ema_key`` loads an ``mbrl.actor_ema_extra`` average in its place
    (``average_state_dict``).

    ``mbrl.eprobe_share``'s worker acts with it, so a sweep runs the policy path that an
    evaluator scores (the policy average, deterministic, the residual setpoint). A
    later sweep loads new weights into it with ``load_state_dict``.
    """
    meta = data.get("policy_meta") or {}
    if meta.get("arch") != ARCH_TAG:
        msg = f"not a {ARCH_TAG} policy (arch={meta.get('arch')!r})."
        raise ValueError(msg)
    task = load_task(
        str(meta["task_model"]),
        env,
        device,
        sensor_noise=bool(meta.get("sensor_noise", True)),
    )
    expected: dict[str, Any] = {
        "in_keys": [list(k) for k in task.policy_in_keys],
        "policy_obs_dim": task.policy_obs_dim,
        "action_dim": task.action_dim,
    }
    if meta.get("goal_binding") is not None:
        expected["goal_binding"] = (
            _plain(task.goal_binding()) if hasattr(task, "goal_binding") else None
        )
    for key, value in expected.items():
        if meta.get(key) != value:
            msg = f"policy_meta[{key!r}]={meta.get(key)!r} != the task's {value!r}"
            raise ValueError(msg)
    shape = actor_shape(meta)
    actor = _network_to(
        build_actor(
            shape["actor_arch"],
            task.policy_obs_dim,
            task.action_dim,
            shape["actor_hidden"],
            1.0,
            shape["actor_activation"],
            goal_dim=shape.get("actor_goal_dim"),
            latent_dim=int(shape.get("actor_latent_dim") or 32),
            align_dims=bool(
                (data.get("dynamics_config") or {}).get("actor_mirror_symmetry", False)
            ),
        ),
        device,
    )
    residual = bool(meta.get("actor_residual", False))
    if residual:
        validate_residual(task)
        task.bind_reference_setpoint()  # type: ignore[attr-defined]
    bf16 = bool(meta.get("bf16", (data.get("dynamics_config") or {}).get("bf16", True)))
    policy = TensorDictModule(
        ModelBasedPolicy(task, actor, bf16, residual),
        in_keys=list(task.policy_in_keys),
        out_keys=["action"],
    )
    policy.load_state_dict(average_state_dict(data, ema_key), strict=True)
    policy.eval()
    return policy


class ModelBasedLearner(AlgorithmRuntime[ModelBasedTrainerConfig]):
    """Replay, dynamics fitting, and actor-critic optimization shared by model-based learners."""

    # Options start off; ``__init__`` and ``_construct_policy`` switch them on.
    actor_avg: ActorAverage | None = None
    policy_avg: TensorDictModule | None = None
    _actor_lr: ActorLR = ActorLR()
    _device_counts: Tensor | None = None
    _unpublished_ends: Tensor | None = None
    _checkpoint_writer: CheckpointWriter | None = None
    _graphs: dict[str, GraphedUpdate] | None = None
    _has_split_gradients: bool = False
    _leg_clearance: Callable[[Tensor], Tensor] | None = None
    _residual: bool = False
    _structured: bool = False
    _mirror_rows: int = 0
    _submit_device_work: Callable[[], None] = staticmethod(lambda: None)  # type: ignore[assignment]
    _eprobe: Any = None
    """``mbrl.eprobe_share``: the env's evaluation probe, from ``train`` to its end."""
    _eprobe_resume: dict[str, Any] | None = None

    def __init__(
        self,
        env: TransformedEnv,
        config: ModelBasedTrainerConfig,
        logger: Any = None,
        **kwargs: Any,
    ) -> None:
        self._num_envs = int(env.batch_size.numel()) if len(env.batch_size) else 1
        device = torch.device(config.device)
        mbrl = config.mbrl
        task_kwargs = dict(mbrl.task_kwargs)
        if mbrl.goal != "explicit" or mbrl.goal_encoder:
            task_kwargs.update(
                goal_mode=str(mbrl.goal), skill_encoder=str(mbrl.goal_encoder) or None
            )
        if (
            mbrl.contact_reward > 0
        ):  # only when on, so a task without the keyword still loads by default
            task_kwargs.update(
                contact_reward=float(mbrl.contact_reward),
                ref_contact_fix=bool(mbrl.ref_contact_fix),
            )
        if mbrl.skill_bf16:
            task_kwargs.update(skill_bf16=True)
        self.task: DynamicsTask = load_task(
            mbrl.task_model, env, device, sensor_noise=mbrl.sensor_noise, **task_kwargs
        )
        validate_options(config, self.task)
        if mbrl.leg_clearance_weight:
            cost = self.task.build_leg_clearance(  # type: ignore[attr-defined]
                mbrl.leg_clearance_weight, mbrl.leg_clearance_margin
            )
            self._leg_clearance = (
                torch.compile(cost, fullgraph=True, dynamic=False)
                if mbrl.compile
                else cost
            )
        if mbrl.goal_table or mbrl.reference_body_table:
            self.task.build_reference_tables(
                goal=mbrl.goal_table, bodies=mbrl.reference_body_table
            )  # type: ignore[attr-defined]
        self._residual = bool(mbrl.actor_residual)
        if self._residual:
            self.task.bind_reference_setpoint()  # type: ignore[attr-defined]
        if mbrl.dynamics_drive_error:
            self.task.bind_drive_error(foot_support=mbrl.dynamics_foot_support)  # type: ignore[attr-defined]
        if mbrl.dynamics_fused_feet:
            self.task.bind_fused_feet()  # type: ignore[attr-defined]
        self._structured = bool(mbrl.dynamics_structured)
        if self._structured:
            self.task.bind_structured()  # type: ignore[attr-defined]
        self._mirror_rows = int(mbrl.dynamics_batch_size * mbrl.dynamics_mirror)
        if self._mirror_rows:
            self.task.bind_mirror()  # type: ignore[attr-defined]
        self._mlx_dynamics: Any = None
        self._mlx_ac: Any = None
        self._isaac = getattr(self.task, "isaac_env", None)
        if self._isaac is None:
            self._isaac = _find_isaac_env(env)
        if mbrl.overlap_env_step and not (
            hasattr(self._isaac, "step_async") and hasattr(self._isaac, "step_wait")
        ):
            msg = "mbrl.overlap_env_step needs an env with step_async and step_wait (Steel Metal)."
            raise ValueError(msg)
        self._submit_device_work = device_work_submitter(
            self._get_device(config.device)
        )
        self._frames_processed = 0
        self._resume_frame_offset = 0
        self._iteration = 0
        self._step_acc = 0.0
        self.replay: SequenceReplay | None = None
        self._inference_loaded = False
        self._actor_lr = ActorLR(
            mbrl.actor_lr_mult,
            mbrl.actor_lr_decay_return,
            mbrl.actor_lr_decay_len,
            mbrl.actor_lr_decay_by,
        )
        self._rebar = self._build_rebar(mbrl)
        super().__init__(env=env, config=config, logger=logger, **kwargs)

    def _build_rebar(self, mbrl: Any) -> Any:
        if mbrl.actor_estimator == "rebar":
            msg = (
                "mbrl.actor_estimator='rebar' requires a learner with real-window "
                "REBAR support (SVG or MBRL)."
            )
            raise NotImplementedError(msg)
        return None

    # ------------------------------------------------------------ construction
    def _construct_policy(self) -> TensorDictModule:
        mbrl = self.config.mbrl
        t = self.task
        self.dynamics = _network_to(self._construct_dynamics(), self.device)
        # The flat entries are the baseline's metadata; ``mbrl.actor_arch=enc_dec`` adds its own.
        self._actor_meta: dict[str, Any] = {
            "actor_hidden": list(mbrl.actor_hidden),
            "actor_activation": str(mbrl.actor_activation).lower(),
        }
        if mbrl.actor_arch != "flat":
            self._actor_meta.update(
                actor_arch=str(mbrl.actor_arch),
                actor_latent_dim=int(mbrl.actor_latent_dim),
                actor_goal_dim=int(t.policy_goal_dim),
            )
        self.actor = self._build_actor(actor_shape(self._actor_meta))
        self.paired = None
        if mbrl.actor_mirror_symmetry:
            from .paired import Paired

            mirror = t.bind_mirror()  # type: ignore[attr-defined]
            self.paired = Paired(self.actor, mirror.actor_reflection())
            self.log.info("Using paired G1 actor gradients")
            if getattr(mbrl, "actor_parity", False):
                from .parity import Parity

                self._parity = Parity(
                    self.actor, self.paired, compile_pack=mbrl.compile
                )
        critic_cls = HistogramCritic if mbrl.critic_hl_gauss else Critic
        self.critic = _network_to(
            critic_cls(t.critic_obs_dim, mbrl.critic_hidden, mbrl.critic_activation),
            self.device,
        )
        self.policy_net = ModelBasedPolicy(t, self.actor, mbrl.bf16, self._residual)
        if mbrl.actor_ema > 0:
            self.actor_avg, self.policy_avg = self._build_average(mbrl.actor_ema)
        self._extra_avgs = {
            str(float(decay)): self._build_average(decay)
            for decay in mbrl.actor_ema_extra
        }
        return TensorDictModule(
            self.policy_net, in_keys=list(t.policy_in_keys), out_keys=["action"]
        )

    def _build_average(self, decay: float) -> tuple[ActorAverage, TensorDictModule]:
        """An average of the live actor, and the policy that deploys it."""
        t, mbrl = self.task, self.config.mbrl
        avg = ActorAverage(self.actor, decay)
        policy = ModelBasedPolicy(
            t,
            avg.module,
            mbrl.bf16,
            self._residual,
        )
        return avg, TensorDictModule(
            policy, in_keys=list(t.policy_in_keys), out_keys=["action"]
        )

    def _averages(self) -> list[ActorAverage]:
        """``mbrl.actor_ema``'s average, then those of ``mbrl.actor_ema_extra``."""
        primary = [] if self.actor_avg is None else [self.actor_avg]
        return primary + [avg for avg, _ in self._extra_avgs.values()]

    def _build_actor(self, shape: dict[str, Any]) -> nn.Module:
        """An actor of ``shape`` (``actor_shape``) on this task's observation and action."""
        t = self.task
        return _network_to(
            build_actor(
                shape["actor_arch"],
                t.policy_obs_dim,
                t.action_dim,
                shape["actor_hidden"],
                self.config.mbrl.actor_output_scale,
                shape["actor_activation"],
                goal_dim=shape.get("actor_goal_dim"),
                latent_dim=int(shape.get("actor_latent_dim") or 32),
                align_dims=self.config.mbrl.actor_mirror_symmetry,
            ),
            self.device,
        )

    def _construct_dynamics(self) -> nn.Module:
        mbrl, t = self.config.mbrl, self.task
        if mbrl.dynamics_model == "mlp":
            return DynamicsModel(
                t.dynamics_input_dim,
                t.increment_dim,
                mbrl.dynamics_hidden,
                structured=self._structured,
                align_dims=mbrl.dynamics_drive_error,
            )
        msg = (
            f"Unsupported mbrl.dynamics_model={mbrl.dynamics_model!r} for "
            f"{type(self).__name__}. Use DiffSR or MBRL for 'diffsr'."
        )
        raise ValueError(msg)

    def _extra_dynamics_loss(
        self,
        loss: Tensor,
        win: dict[str, Tensor],
        k: int,
        metrics: dict[str, list],
    ) -> Tensor:
        return loss

    def _dynamics_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.dynamics.parameters() if p.requires_grad]

    def _construct_feature_extractor(self) -> TensorDictModule:
        msg = "MBRL has no feature extractor."
        raise NotImplementedError(msg)

    def _construct_actor_critic(self) -> TensorDictModule:
        assert self.policy is not None
        return self.policy

    @property
    def _deploys_average(self) -> bool:
        """The average exists once the actor has updated; before that it would
        hold stale normalizers, so the live actor is the deployed one."""
        return self.actor_avg is not None and self.actor_avg.updates > 0

    @property
    def collector_policy(self) -> TensorDictModule:
        """The policy evaluators run. Collection during training uses ``actor``."""
        assert self.policy is not None
        return self.policy_avg if self._deploys_average else self.policy  # type: ignore[return-value]

    def _construct_data_buffer(self) -> None:  # type: ignore[override]
        return None  # allocated lazily in train(): evaluation never needs it

    def _construct_collector(
        self, env: TransformedEnv, policy: TensorDictModule
    ) -> None:  # type: ignore[override]
        del env, policy  # the simulator is stepped directly

    def _construct_loss_module(self) -> nn.Module:
        return nn.ModuleDict({"dynamics": self.dynamics, "critic": self.critic})

    def _configure_optimizers(self):  # type: ignore[override]
        mbrl = self.config.mbrl
        if mbrl.update_graphs:
            self._configure_capturable_optimizers()
            return
        adam_kw = {"fused": True} if mbrl.fused_adam else {}
        if mbrl.dynamics_opt == "muon":
            self.dynamics_optim = MuonAdam(
                self.dynamics,
                [self.dynamics.net],
                lr=mbrl.dynamics_lr,
                weight_decay=mbrl.dynamics_weight_decay,
                betas=(0.9, 0.999),
                **adam_kw,
            )
        else:
            self.dynamics_optim = torch.optim.AdamW(
                self._dynamics_parameters(),
                lr=mbrl.dynamics_lr,
                weight_decay=mbrl.dynamics_weight_decay,
                **adam_kw,
            )
        betas = tuple(mbrl.actor_betas)
        if mbrl.actor_opt == "muon":
            self.actor_optim = MuonAdam(
                self.actor.net,
                self.actor.muon_mlps(),
                lr=mbrl.actor_lr,
                betas=betas,
                **adam_kw,
            )
        else:
            self.actor_optim = torch.optim.Adam(
                self.actor.net.parameters(), lr=mbrl.actor_lr, betas=betas, **adam_kw
            )
        self.critic_optim = torch.optim.Adam(
            self.critic.net.parameters(), lr=mbrl.critic_lr, **adam_kw
        )
        self.lr_scheduler = None

    def _configure_capturable_optimizers(self) -> None:
        """``mbrl.update_graphs``: the same optimizers as capturable fused kernels, each
        with its own 0-dim device learning rate (one shared tensor would give every
        optimizer one rate), which ``set_lr`` fills in place for the graphs."""
        mbrl = self.config.mbrl

        def lr(value: float) -> Tensor:
            return torch.tensor(float(value), device=self.device)

        cap = {"fused": True, "capturable": True}
        if mbrl.dynamics_opt == "muon":
            self.dynamics_optim = MuonAdam(
                self.dynamics,
                [self.dynamics.net],
                lr=mbrl.dynamics_lr,
                weight_decay=mbrl.dynamics_weight_decay,
                betas=(0.9, 0.999),
                capturable=True,
            )
        else:
            self.dynamics_optim = torch.optim.AdamW(
                self._dynamics_parameters(),
                lr=lr(mbrl.dynamics_lr),
                weight_decay=mbrl.dynamics_weight_decay,
                **cap,
            )
        betas = tuple(mbrl.actor_betas)
        if mbrl.actor_opt == "muon":
            self.actor_optim = MuonAdam(
                self.actor.net,
                self.actor.muon_mlps(),
                lr=mbrl.actor_lr,
                betas=betas,
                capturable=True,
            )
        else:
            self.actor_optim = torch.optim.Adam(
                self.actor.net.parameters(), lr=lr(mbrl.actor_lr), betas=betas, **cap
            )
        self.critic_optim = torch.optim.Adam(
            self.critic.net.parameters(), lr=lr(mbrl.critic_lr), **cap
        )
        self.lr_scheduler = None

    def _conform_loaded_optimizers(self) -> None:
        """After ``load_state_dict``, which takes each group's settings from the
        checkpoint: the learning-rate form and ``capturable`` this agent's
        ``mbrl.update_graphs`` needs, so a checkpoint resumes with the option switched
        either way. A float rate left in a captured step would freeze there."""
        graphs = self.config.mbrl.update_graphs
        for opt in (self.dynamics_optim, self.actor_optim, self.critic_optim):
            parts = (opt.muon, opt.adam) if isinstance(opt, MuonAdam) else (opt,)
            for part in parts:
                adam = not isinstance(part, torch.optim.Muon)
                for group in part.param_groups:
                    value = group["lr"]
                    if graphs and not torch.is_tensor(value):
                        group["lr"] = torch.tensor(float(value), device=self.device)
                    elif not graphs and torch.is_tensor(value):
                        group["lr"] = float(value)
                    if adam and "capturable" in group:
                        group["capturable"] = graphs

    def _compile_components(self) -> None:
        self.compile_mode = None
        mbrl = self.config.mbrl
        if mbrl.compile:
            # The two compiled steps have a handful of guard variants (train vs
            # eval mode, first call); a low limit silently falls back to eager.
            torch._dynamo.config.recompile_limit = max(
                torch._dynamo.config.recompile_limit, 64
            )

    def _apply_training_compile_options(self) -> None:
        """The options that change the process or the env, at the first collection
        (``ensure_replay``), not at construction.

        An agent built only to score (``load_policy``) then changes nothing: an
        evaluator builds its env first, env setup compiles, and a late
        ``mbrl.elementwise_3x3`` would refuse the agent. The env owns the collection reward,
        so a board scores every arm with the same rounding. A training entrypoint
        applies the options before its env (``apply_compile_options``); here they
        then change nothing, or refuse a process that compiled without them.
        """
        mbrl = self.config.mbrl
        apply_compile_options(mbrl)
        if mbrl.compile and mbrl.log_split_gradients:
            # The two diagnostic backwards retain the compiled rollout graph.
            import torch._functorch.config as functorch_config

            functorch_config.donated_buffer = False

    def _progress_summary_fields(self) -> tuple[tuple[str, str], ...]:
        return (
            ("dynamics/loss", "dynamics"),
            ("actor/objective", "J"),
            ("imagine/alive_H", "alive"),
        )

    def predict(self, obs: Tensor | np.ndarray) -> Tensor:  # type: ignore[override]
        """The deployed action for raw policy observations ``obs``."""
        x = torch.as_tensor(obs, device=self.device, dtype=torch.float32)
        actor = self.actor_avg.module if self._deploys_average else self.actor  # type: ignore[union-attr]
        with torch.no_grad():
            return self._act(actor, x, self.policy_net.bf16)

    def _act(self, actor: nn.Module, obs: Tensor, bf16: bool) -> Tensor:
        """The action of ``actor`` on raw policy observations: its output, plus the
        reference setpoint with ``mbrl.actor_residual``."""
        action = actor(obs, bf16=bf16)
        if self._residual:
            action = action + self.task.reference_setpoint(obs)  # type: ignore[attr-defined]
        return action

    def _set_residual(self, on: bool) -> None:
        """The action semantics an inference load takes from its checkpoint."""
        if on and not self._residual:
            validate_residual(self.task)
            self.task.bind_reference_setpoint()  # type: ignore[attr-defined]
        self._residual = on
        for policy in (self.policy, self.policy_avg):
            if policy is not None:
                policy.module.residual = on

    # ------------------------------------------------------------ schedule
    def _lr_factor(self, floor: float | None = None) -> float:
        mbrl = self.config.mbrl
        start = mbrl.lr_cosine_start_iter
        span = max(1, mbrl.lr_cosine_iters - start)
        p = min(1.0, max(0, self._iteration - start) / span)
        if floor is None:
            floor = mbrl.lr_final_ratio
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p))

    def _set_lrs(self) -> None:
        mbrl = self.config.mbrl
        shared = self._lr_factor()
        actor = self._lr_factor(mbrl.actor_lr_final_ratio)
        actor_lr = mbrl.actor_lr * self._actor_lr.at(self._iteration)
        set_lr(self.dynamics_optim, mbrl.dynamics_lr * shared)
        set_lr(self.actor_optim, actor_lr * actor)
        set_lr(self.critic_optim, mbrl.critic_lr * shared)

    # ------------------------------------------------------------ collection
    def _policy_features(self, rows: dict[str, Tensor]) -> Tensor:
        """The collector's policy input; its sensor noise is keyed to the
        replay row this step writes (``_real_rollout`` regenerates it)."""
        assert self.replay is not None
        step = torch.full_like(self._env_ids, self.replay.steps)
        kwargs = {}
        if getattr(self.task, "proprio_at", None) is not None:
            kwargs["episode_step"] = rows["episode_step"]
        return self.task.policy_obs(
            rows["hist_states"],
            rows["hist_actions"],
            rows["context"],
            rows["rank"],
            rows["frame"],
            noise_key=(self._noise_seed, self._env_ids, step),
            **kwargs,
        )

    def _update_norm(self, norm: RunningNorm, x: Tensor) -> None:
        if self.config.mbrl.no_sync:
            update_norm_on_device(norm, x)
        else:
            norm.update(x)

    def _collect_step(
        self, obs: dict[str, Any], stats: dict[str, list]
    ) -> dict[str, Any]:
        rows, action = self._begin_collect_step(obs)
        return self._finish_collect_step(rows, action, self._isaac.step(action), stats)

    def _collect_feat_fn(self):
        fn = getattr(self, "_compiled_collect_feat", None)
        if fn is None:
            # Only collection is world-ordered. Random replay windows must
            # continue to build features from their own rank and frame.
            factory = getattr(self.task, "collection_obs_fn", None)
            fn = factory() if factory else self.task.policy_obs_from_parts
            if self.config.mbrl.compile_eager:
                fn = torch.compile(fn, dynamic=False)
            self._compiled_collect_feat = fn
        return fn

    def _collect_act_fn(self):
        fn = getattr(self, "_compiled_collect_act", None)
        if fn is None:
            bf16 = self.config.mbrl.bf16

            def _act(feat: Tensor) -> Tensor:
                return self._act(self.actor, feat, bf16)

            fn = (
                torch.compile(_act, dynamic=False)
                if self.config.mbrl.compile_eager
                else _act
            )
            self._compiled_collect_act = fn
        return fn

    @torch.no_grad()
    def _begin_collect_step(
        self, obs: dict[str, Any]
    ) -> tuple[dict[str, Tensor], Tensor]:
        """Choose the action for ``obs`` and record the row it is taken from."""
        mbrl = self.config.mbrl
        group = obs[self.task.obs_group]
        rows = self.task.read_obs(group)
        compiled_action = False
        if (
            mbrl.actor_source != "real"
            and self._rebar is None
            and getattr(self.task, "sensor_noise", False)
            and "proprio_history" in group
            and hasattr(self.task, "policy_obs_from_parts")
        ):
            # Reuse the env's persistent noisy proprio history (same path as
            # deployed evaluation) instead of recomputing 10 frames eagerly.
            prop_hist = group["proprio_history"].reshape(
                rows["state"].shape[0], self.task.history, -1
            )
            feat = self._collect_feat_fn()(
                prop_hist, rows["state"], rows["rank"], rows["frame"]
            )
            compiled_action = True
        else:
            feat = self._policy_features(rows)
        self._update_norm(self.actor.obs_norm, feat)
        if self.paired is not None:
            self.paired.normalize()
        if compiled_action:
            mean_action = self._collect_act_fn()(feat)
        else:
            mean_action = self._act(self.actor, feat, mbrl.bf16)
        action = mean_action
        if mbrl.action_noise_std > 0:
            action = action + mbrl.action_noise_std * torch.randn_like(action)
        action = action.clamp(-mbrl.action_clip, mbrl.action_clip)
        assert self.replay is not None
        self.replay.add(
            rows["state"],
            action,
            rows["hist_actions"][:, -1],
            rows["context"],
            rows["rank"],
            rows["frame"],
            rows["episode_step"],
            rows["push"],
            policy_action=mean_action,
        )
        return rows, action

    @torch.no_grad()
    def _finish_collect_step(
        self,
        rows: dict[str, Tensor],
        action: Tensor,
        result: tuple[Any, ...],
        stats: dict[str, list],
    ) -> dict[str, Any]:
        """Record what the env returned for the newest row's step."""
        mbrl = self.config.mbrl
        assert self.replay is not None
        obs, reward, terminated, truncated, extras = result
        self.replay.set_outcome(reward.reshape(-1), terminated.reshape(-1).bool())
        done = (terminated | truncated).reshape(-1).bool()
        self._track_episodes(reward.reshape(-1), done)
        if self._unpublished_ends is not None:
            self._read_true_outcome(rows, action, obs, extras, done, stats)
        stats["env_reward"].append(reward.mean())
        log = extras.get("log") if isinstance(extras, dict) else None
        if log:
            for k, value in log.items():
                if isinstance(value, torch.Tensor):
                    value = value.float().mean()  # noqa: PLW2901
                # ``_flush`` moves a host value to the device at the log row.
                stats[k].append(
                    value
                    if mbrl.no_sync
                    else torch.as_tensor(value, device=self.device, dtype=torch.float32)
                )
        self._frames_processed += self._num_envs
        return obs

    def _read_true_outcome(
        self,
        rows: dict[str, Tensor],
        action: Tensor,
        obs: dict[str, Any],
        extras: Any,
        done: Tensor,
        stats: dict[str, list],
    ) -> None:
        """What the step really reached. Where an episode ended, the rows of ``obs``
        are already the next episode's, so the env publishes the true post-step rows
        in ``final_obs``, before the reset overwrites them.

        ``final_obs`` is either compact, ``{"_env_ids": ids, "obs": rows of ids}``,
        or full width, the observation groups of every env, of which only the rows
        of ``done`` belong to this step. The full-width form is read with masks
        and no host sync."""
        mbrl = self.config.mbrl
        final = extras.get("final_obs") if isinstance(extras, dict) else None
        ended = None
        full_width = (
            final is not None
            and "_env_ids" not in final
            and self.task.obs_group in final
        )
        if final is None:
            self._unpublished_ends += done.sum()
        elif full_width:
            ended = self.task.read_obs(final[self.task.obs_group])
            if mbrl.fit_terminal_transitions:
                finite = torch.isfinite(ended["state"]).all(-1)
                stats["dynamics/terminal_nonfinite"].append(
                    (done & ~finite).sum().float()
                )
                self.replay.set_terminal(
                    torch.arange(done.numel(), device=done.device),
                    ended["state"],
                    done & finite & ~ended["push"],
                )
        else:
            ids = final["_env_ids"].long()
            ended = self.task.read_obs(final["obs"][self.task.obs_group])
            if mbrl.fit_terminal_transitions:
                finite = torch.isfinite(ended["state"]).all(-1)
                stats["dynamics/terminal_nonfinite"].append((~finite).sum().float())
                self.replay.set_terminal(
                    ids,
                    ended["state"],
                    finite & ~ended["push"] & final.get("valid", True),
                )
        if mbrl.norm_from_collection:
            after = self.task.read_obs(obs[self.task.obs_group])
            state, push = (
                after["state"].contiguous(),
                after["push"],
            )  # one layout, for the compiled features
            if full_width:
                state = torch.where(done[:, None], ended["state"], state)
                push = torch.where(done, ended["push"], push)
            elif ended is not None:
                state = state.index_copy(0, ids, ended["state"])
                push = push.index_copy(0, ids, ended["push"])
            keep = (
                ~push
                & torch.isfinite(state).all(-1)
                & torch.isfinite(rows["state"]).all(-1)
            )
            if not full_width and final is not None and "valid" in final:
                keep[ids] &= final["valid"]
            self._update_dynamics_norms(
                (rows["state"], state, action, rows["context"]), keep
            )

    @torch.no_grad()
    def _track_episodes(self, reward: Tensor, done: Tensor) -> None:
        """Device-side sums behind ``episode/length`` and ``episode/return``."""
        self._episode_length += 1
        self._episode_return += reward
        if self._actor_lr.watches_return:
            self._track_normalized_return(done)
        ended = (self._episode_length, self._episode_return)
        self._episode_sums += torch.stack(
            (done.sum(), *(torch.where(done, x, 0.0).sum() for x in ended))
        )
        for x in ended:
            x.masked_fill_(done, 0.0)

    @torch.no_grad()
    def _track_normalized_return(self, done: Tensor) -> None:
        """Device-side sums of the return ``actor_lr_decay_return`` watches: the
        mean over this step's ended episodes of return / (length * max reward),
        and the count of steps that ended one. The mean of ratios, so
        ``episode/return`` over ``episode/length`` would not reproduce it."""
        ratio = self._episode_return / (
            self._episode_length * self.task.max_step_reward
        )
        ended = done.sum()
        step_mean = torch.where(done, ratio, 0.0).sum() / ended.clamp_min(1)
        self._return_sums += torch.stack((step_mean, (ended > 0).float()))

    # ------------------------------------------------------------ dynamics model
    def _next_state(self, state: Tensor, out: Tensor) -> Tensor:
        """The state the dynamics model's denormalized output ``out`` predicts from ``state``."""
        if self._structured:
            return self.task.structured_integrate(state, out)  # type: ignore[attr-defined]
        return self.task.integrate(state, out)

    def _error_scale(self) -> Tensor:
        """What divides the state error: the increments' std, floored."""
        norm = self.dynamics.inc_norm if self._structured else self.dynamics.out_norm
        return torch.maximum(norm.std(), self.task.increment_floor)

    def _dynamics_step(
        self, state: Tensor, action: Tensor, ctx: Tensor, target: Tensor
    ) -> tuple[Tensor, Tensor]:
        inc = self.dynamics(
            self.task.dynamics_input(state, action, ctx), bf16=self.config.mbrl.bf16
        )
        nxt = self._next_state(state, inc)
        return nxt, self.task.state_error(nxt, target)

    def _dynamics_step_fn(self):
        fn = getattr(self, "_compiled_dynamics_step", None)
        if fn is None:
            fn = (
                torch.compile(self._dynamics_step, dynamic=False)
                if self.config.mbrl.compile
                else self._dynamics_step
            )
            self._compiled_dynamics_step = fn
        return fn

    def _dynamics_rollout(
        self, win: dict[str, Tensor], k: int, *, grad: bool
    ) -> tuple[Tensor, Tensor]:
        """Open-loop rollout on logged actions; per-step errors (B, k, D) and
        the window mask (B, k) (``rollout_mask``)."""
        state = win["state"][:, 0]
        ctx = win["context"][:, 0]
        if grad:
            state = (
                state.detach().contiguous().requires_grad_(True)
            )  # one compiled variant
        errs = []
        step = self._dynamics_step_fn() if grad else self._dynamics_step
        for j in range(k):
            state, err = step(state, win["action"][:, j], ctx, win["next_state"][:, j])
            self._submit_device_work()
            errs.append(err)
            if not grad:
                state = state.detach()
        return torch.stack(errs, 1), rollout_mask(win, k)

    def _mlx_dynamics_model(self):
        """``mbrl.dynamics_update_backend=mlx``: the compiled update, built from the current model."""
        if self._mlx_dynamics is None:
            from imitationlab.algorithms.common.model_based.mlx import (  # noqa: PLC0415
                HybridDynamicsModel,
            )

            mbrl = self.config.mbrl
            self._mlx_dynamics = HybridDynamicsModel(
                self.dynamics,
                self.task.mlx_dynamics_math(),  # type: ignore[attr-defined]
                optimizer=self.dynamics_optim,
                bf16=mbrl.bf16,
                norm_from_collection=mbrl.norm_from_collection,
                window=mbrl.dynamics_window,
                mirror_rows=self._mirror_rows,
                grad_clip_norm=mbrl.dynamics_grad_clip_norm,
                norm_freeze_samples=mbrl.norm_freeze_samples,
            )
        return self._mlx_dynamics

    def _fit_dynamics(self, metrics: dict[str, list]) -> None:
        mbrl = self.config.mbrl
        k = mbrl.dynamics_window
        assert self.replay is not None
        if mbrl.dynamics_update_backend == "mlx":
            windows = self.replay.dynamics_windows(
                mbrl.dynamics_batches_per_iter, mbrl.dynamics_batch_size, k
            )
            for name, values in (
                self._mlx_dynamics_model()
                .step_many(windows, publish=mbrl.ac_update_backend != "mlx")
                .items()
            ):
                metrics[name].extend(values.unbind())
            return
        if self._mlx_dynamics is not None:
            self._mlx_dynamics.publish_to_torch()
            self._mlx_dynamics.export_optimizer()
            self._mlx_dynamics = None
        scale = self._error_scale()
        for _ in range(mbrl.dynamics_batches_per_iter):
            tau, env = self.replay.sample_starts(mbrl.dynamics_batch_size, k)
            win = self.replay.window(tau, env, k + 1)
            if not mbrl.norm_from_collection:
                self._update_dynamics_norms(
                    self._first_transition(win), win["valid"][:, 0]
                )
                scale = self._error_scale()
            if (
                self._mirror_rows
            ):  # after the normalizers, which never see mirrored data
                win = self.task.mirror_window(win, self._mirror_rows)  # type: ignore[attr-defined]
            errs, mask = self._dynamics_rollout(win, k, grad=True)
            per = _rollout_loss(errs / scale, mbrl.dynamics_huber_delta)
            loss = (per * mask).sum() / mask[:, 0].sum().clamp_min(1.0)
            loss = self._extra_dynamics_loss(loss, win, k, metrics)
            self.dynamics_optim.zero_grad(set_to_none=True)
            loss.backward()
            gn = nn.utils.clip_grad_norm_(
                self._dynamics_parameters(), mbrl.dynamics_grad_clip_norm
            )
            if mbrl.no_sync:
                self._step_if_finite(
                    self.dynamics_optim,
                    self._dynamics_parameters(),
                    gn,
                    "dynamics/nonfinite",
                )
            elif torch.isfinite(gn):
                self.dynamics_optim.step()
            metrics["dynamics/loss"].append(loss.detach())
            metrics["dynamics/grad_norm"].append(gn.detach())
            metrics["dynamics/valid_window_frac"].append(mask[:, -1].mean())
            if mbrl.fit_terminal_transitions:
                metrics["dynamics/terminal_frac"].append(
                    (mask * win["ended"][:, :k]).sum() / mask.sum().clamp_min(1.0)
                )
        norms = self._dynamics_norms()
        if mbrl.no_sync:
            full = self.dynamics.out_norm.count >= mbrl.norm_freeze_samples
            for norm in norms:
                norm.frozen.logical_or_(full)
        elif self.dynamics.out_norm.count >= mbrl.norm_freeze_samples:
            for norm in norms:
                norm.frozen.fill_(True)

    def _dynamics_norms(self) -> tuple[RunningNorm, ...]:
        """The dynamics model's normalizers, in the order of ``_norm_features``."""
        d = self.dynamics
        return (
            (d.in_norm, d.out_norm, d.inc_norm)
            if self._structured
            else (d.in_norm, d.out_norm)
        )

    def _update_dynamics_norms(
        self, rows: tuple[Tensor, Tensor, Tensor, Tensor], valid: Tensor
    ) -> None:
        """The dynamics model's normalizers on the ``valid`` transitions of ``rows``
        (state, next state, action, context), until they hold enough samples.
        ``mbrl.no_sync``: the invalid rows are masked, with no host read."""
        mbrl, d = self.config.mbrl, self.dynamics
        if mbrl.norm_from_collection and mbrl.dynamics_update_backend == "mlx":
            # MLX fits its structured output from replay. Collection owns these two norms.
            limit = mbrl.norm_freeze_samples
            if math.isfinite(limit):
                limit = math.ceil(limit)
            if d.in_norm.count < limit and valid.any():
                s0, s1, action, context = (row[valid] for row in rows)
                d.in_norm.update(self.task.dynamics_input(s0, action, context))
                d.inc_norm.update(self.task.increment(s0, s1))
            for norm in (d.in_norm, d.inc_norm):
                norm.frozen.logical_or_(norm.count >= limit)
            return
        if mbrl.no_sync:
            live = d.out_norm.count < mbrl.norm_freeze_samples
            features = self._norm_features_fn()(*rows)
            for norm, x in zip(self._dynamics_norms(), features, strict=True):
                update_norm_on_device(norm, x, valid, live)
        elif d.out_norm.count < mbrl.norm_freeze_samples and valid.any():
            features = self._valid_norm_features(rows, valid)
            for norm, x in zip(self._dynamics_norms(), features, strict=True):
                norm.update(x)

    @staticmethod
    def _first_transition(
        win: dict[str, Tensor],
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return (
            win["state"][:, 0],
            win["next_state"][:, 0],
            win["action"][:, 0],
            win["context"][:, 0],
        )

    def _norm_features(
        self, state: Tensor, next_state: Tensor, action: Tensor, ctx: Tensor
    ) -> tuple[Tensor, ...]:
        """What the dynamics model's normalizers fit (``_dynamics_norms``): its input and its
        output, and with ``mbrl.dynamics_structured`` also the plain increments."""
        inc = self.task.increment(state, next_state)
        if self._structured:
            return (
                self.task.dynamics_input(state, action, ctx),
                self.task.structured_targets(state, next_state),
                inc,
            )  # type: ignore[attr-defined]
        return self.task.dynamics_input(state, action, ctx), inc

    def _norm_features_fn(self):
        fn = getattr(self, "_compiled_norm_features", None)
        if fn is None:
            fn = (
                torch.compile(self._norm_features, dynamic=False)
                if self.config.mbrl.compile_eager
                else self._norm_features
            )
            self._compiled_norm_features = fn
        return fn

    def _valid_norm_features(
        self, rows: tuple[Tensor, Tensor, Tensor, Tensor], v: Tensor
    ) -> tuple[Tensor, ...]:
        """The normalizers' features of the transitions ``v`` keeps."""
        if self.config.mbrl.compile_eager:
            # Every row, so the compiled function sees one shape; features are per row.
            return tuple(x[v] for x in self._norm_features_fn()(*rows))
        return self._norm_features(*(row[v] for row in rows))

    def _step_if_finite(
        self, optimizer: Any, params: Iterable[Tensor], grad_norm: Tensor, count: str
    ) -> None:
        """``mbrl.no_sync``: ``optimizer``'s step unless ``grad_norm`` is non-finite,
        decided on the device; a skip adds one to the named device count."""
        finite = torch.isfinite(grad_norm)
        self._device_counts[DEVICE_COUNTS.index(count)] += ~finite
        zero_nonfinite_grads(params, finite)
        gated_step(optimizer, finite)

    @torch.no_grad()
    def _dynamics_eval(self) -> dict[str, float]:
        """Open-loop k-step error on replay windows in physical units."""
        mbrl = self.config.mbrl
        assert self.replay is not None
        L = mbrl.eval_window
        if self.replay.steps - self.replay.oldest < L + 2:
            return {}
        if mbrl.dynamics_update_backend == "mlx":
            windows = self.replay.dynamics_windows(1, mbrl.eval_batch, L)
            errs, mask, scale = self._mlx_dynamics_model().evaluate(
                {k: v[0] for k, v in windows.items()}
            )
        else:
            if self._mlx_dynamics is not None:
                self._mlx_dynamics.publish_to_torch()
            tau, env = self.replay.sample_starts(mbrl.eval_batch, L)
            win = self.replay.window(tau, env, L + 1)
            errs, mask = self._dynamics_rollout(win, L, grad=False)
            scale = self._error_scale()
        # Device values, read together: one host read per horizon (the selection's
        # size) and one for all values, rather than one per value.
        out: dict[str, Tensor] = {}
        for k in (1, 8, 32):
            if k > L:
                continue
            m = mask[:, k - 1] > 0
            e = errs[m, k - 1]
            if e.shape[0] == 0:
                continue
            out[f"dynamics_eval/k{k}_root_pos_mm"] = (
                e[:, 0:3].norm(dim=-1).mean() * 1000
            )
            out[f"dynamics_eval/k{k}_root_rot_deg"] = (
                e[:, 3:6].norm(dim=-1).mean() * 180 / math.pi
            )
            out[f"dynamics_eval/k{k}_root_lin_vel"] = e[:, 6:9].norm(dim=-1).mean()
            out[f"dynamics_eval/k{k}_joint_pos_deg"] = (
                e[:, 12:41].abs().mean() * 180 / math.pi
            )
            out[f"dynamics_eval/k{k}_joint_vel"] = e[:, 41:70].abs().mean()
            out[f"dynamics_eval/k{k}_normalized"] = (e / scale).square().mean()
            out[f"dynamics_eval/k{k}_windows"] = m.float().sum()
        return _read_scalars(out)

    # ------------------------------------------------------------ actor and critic
    def _critic_obs_fn(self):
        fn = getattr(self, "_compiled_critic_obs", None)
        if fn is None:
            fn = self.task.critic_obs
            if self.config.mbrl.compile_eager:
                fn = torch.compile(fn, dynamic=False)
            self._compiled_critic_obs = fn
        return fn

    def _critic_obs_seq(self, out: dict[str, Tensor]) -> Tensor:
        """Critic inputs (B * (H + 1), D) of a rollout's states."""
        states = out["states"]
        B, H1, S = states.shape
        frames = out["frame0"].unsqueeze(1) + torch.arange(H1, device=self.device)
        rank = out["rank"].unsqueeze(1).expand(B, H1)
        ctx = out["ctx"].unsqueeze(1).expand(B, H1, out["ctx"].shape[-1])
        return self._critic_obs_fn()(
            states.reshape(B * H1, S),
            ctx.reshape(B * H1, -1),
            rank.reshape(-1),
            frames.reshape(-1),
        )

    def _critic_values(self, out: dict[str, Tensor]) -> Tensor:
        B, H1 = out["states"].shape[:2]
        return self.critic(
            self._critic_obs_seq(out), bf16=self.config.mbrl.bf16
        ).reshape(B, H1)

    def _actor_rollout(self) -> dict[str, Tensor]:
        """Run the actor rollout for this learner."""
        msg = (
            f"{type(self).__name__} does not implement actor_source="
            f"{self.config.mbrl.actor_source!r}. Use SuperMimic, SVG, DiffSR, or MBRL."
        )
        raise NotImplementedError(msg)

    def _critic_real_rollout(self) -> dict[str, Tensor]:
        msg = (
            f"{type(self).__name__} does not implement critic_source='real'. "
            "Use SVG or MBRL."
        )
        raise NotImplementedError(msg)

    def _critic_imagined_rollout(self) -> dict[str, Tensor]:
        msg = (
            f"{type(self).__name__} does not implement critic_source='imagined'. "
            "Use SuperMimic, DiffSR, or MBRL."
        )
        raise NotImplementedError(msg)

    def _rebar_gradient(self, metrics: dict[str, list]) -> dict[str, Tensor]:
        msg = (
            f"{type(self).__name__} does not implement REBAR gradients. "
            "Use SVG or MBRL."
        )
        raise NotImplementedError(msg)

    def _update_actor_critic(self, metrics: dict[str, list]) -> None:
        mbrl = self.config.mbrl
        if mbrl.ac_update_backend == "mlx":
            if self._mlx_ac is None:
                from .mlx import MLXActorCritic  # noqa: PLC0415

                self._mlx_ac = MLXActorCritic(self)
            start = self._imagination_start(
                mbrl.imagine_batch, mbrl.horizon, start_perturb=mbrl.imag_start_perturb
            )
            for name, value in self._mlx_ac.update(
                start, self.dynamics, self._mlx_dynamics, self._iteration
            ).items():
                metrics[name].append(value)
            return
        if self._mlx_ac is not None:
            self._mlx_ac.export_optimizers()
            self._mlx_ac = None
        if self._mlx_dynamics is not None:
            self._mlx_dynamics.publish_to_torch()
        real_actor = mbrl.actor_source == "real"
        self.dynamics.requires_grad_(False)
        self.critic.requires_grad_(False)
        try:
            self.actor_optim.zero_grad(set_to_none=True)
            if self._rebar is not None:
                out = self._rebar_gradient(metrics)
            else:
                out = self._actor_rollout()
                loss = -out["objective"].mean()
                self._has_split_gradients = (
                    mbrl.log_split_gradients
                    and mbrl.actor_estimator == "pathwise"
                    and not real_actor
                    and "imm_objective" in out
                    and "boot_objective" in out
                )
                if (
                    self._has_split_gradients
                    and self._iteration % max(1, mbrl.log_interval_iters) == 0
                ):
                    ap = list(self.actor.net.parameters())
                    g_imm = torch.autograd.grad(
                        -out["imm_objective"].mean(),
                        ap,
                        retain_graph=True,
                        allow_unused=True,
                    )
                    g_boot = torch.autograd.grad(
                        -out["boot_objective"].mean(),
                        ap,
                        retain_graph=True,
                        allow_unused=True,
                    )
                    vi = torch.cat(
                        [g.detach().reshape(-1) for g in g_imm if g is not None]
                    )
                    vb = torch.cat(
                        [g.detach().reshape(-1) for g in g_boot if g is not None]
                    )
                    ni, nb = vi.norm(), vb.norm()
                    metrics["actor/grad_imm_norm"].append(ni)
                    metrics["actor/grad_boot_norm"].append(nb)
                    metrics["actor/grad_boot_frac"].append(
                        nb / (ni + nb).clamp_min(1e-12)
                    )
                    metrics["actor/grad_imm_boot_cos"].append(
                        (vi * vb).sum() / (ni * nb).clamp_min(1e-12)
                    )
                loss.backward()
        finally:
            self.dynamics.requires_grad_(True)
            self.critic.requires_grad_(True)
        params = list(self.actor.net.parameters())
        if self.paired is not None:
            self.paired.gradients()
        gn = nn.utils.clip_grad_norm_(params, mbrl.actor_grad_clip_norm)
        if mbrl.actor_grad_clip_value > 0:
            nn.utils.clip_grad_value_(params, mbrl.actor_grad_clip_value)
        if mbrl.no_sync:
            self._step_if_finite(self.actor_optim, params, gn, "actor/nonfinite")
        elif torch.isfinite(gn):
            self.actor_optim.step()
        if self.paired is not None:
            self.paired.hidden()
        for avg in self._averages():
            avg.update()
        metrics["actor/objective"].append(
            out.get("J", out["objective"].detach()).mean()
        )
        metrics["actor/grad_norm"].append(gn.detach())
        if "advantages" in out:
            metrics["actor/sf_surrogate"].append(out["objective"].detach().mean())
            metrics["actor/sf_adv_std"].append(out["advantages"].std())
        if real_actor:
            metrics["real/alive_H"].append(out["inep"][:, -1].mean())
            metrics["real/term_frac"].append(out["term"].sum(1).mean())
            metrics["real/trunc_frac"].append(out["trunc"].sum(1).mean())
            # In-episode steps only: past an episode end the re-simulation
            # runs on without a recording (masked out of the objective).
            inep1 = out["inep"][:, 1:]
            metrics["real/reward_mean"].append(
                (out["rewards"].detach() * inep1).sum() / inep1.sum().clamp_min(1.0)
            )
            metrics["real/pelvis_dev_mm"].append(out["pelvis_dev_mm"])
            metrics["real/action_dev0"].append(out["action_dev0"])
        else:
            metrics["imagine/alive_H"].append(out["alive_H"].detach().mean())
            metrics["imagine/reward_mean"].append(out["rewards"].detach().mean())
            metrics["imagine/done_mean"].append(out["dones"].detach().mean())
        try:
            if (
                mbrl.critic_fit
                and self._iteration % max(1, mbrl.critic_update_every) == 0
            ):
                if mbrl.critic_source == "real":
                    # The recorded states, not the actor's re-simulated ones.
                    self._update_critic_real(self._critic_real_rollout(), metrics)
                else:
                    self._update_critic(
                        self._critic_imagined_rollout() if real_actor else out,
                        metrics,
                    )
        finally:
            if mbrl.reference_window:
                # The critic read the rollout's rows by window slot; bank ranks again.
                self.task.library.close_window()  # type: ignore[attr-defined]

    def _update_critic(self, out: dict[str, Tensor], metrics: dict[str, list]) -> None:
        mbrl = self.config.mbrl
        with torch.no_grad():
            B, H1 = out["states"].shape[:2]
            H = H1 - 1
            cobs = self._critic_obs_seq(out)
            self._update_norm(self.critic.obs_norm, cobs)
            # With a single critic the bootstrap and every fit epoch use
            # identical statistics. Keep the normalized rows through both.
            normalized = mbrl.bf16 and cobs.is_cuda
            if normalized:
                cobs = self.critic.bf16_fit_inputs(cobs)
                bootstrap_net = self.critic.forward_normalized
            else:
                bootstrap_net = self.critic
            values = bootstrap_net(cobs, bf16=mbrl.bf16).reshape(B, H1)
            notdone = (1 - out["dones"].detach()) * out["cont"].detach()
            targets = lambda_returns(
                out["rewards"].detach(), values, notdone, mbrl.gamma, mbrl.gae_lambda
            )
            cobs = cobs.reshape(B, H1, -1)[:, :H].reshape(B * H, -1)
            targets = targets.reshape(-1)
        self._fit_critic(cobs, targets, metrics, normalized=normalized)

    def _fit_critic(
        self,
        cobs: Tensor,
        targets: Tensor,
        metrics: dict[str, list],
        *,
        normalized: bool = False,
    ) -> None:
        """``critic_epochs`` x ``critic_minibatches`` regression steps."""
        mbrl = self.config.mbrl
        n = targets.shape[0]
        if n == 0:
            return
        mb = max(1, n // mbrl.critic_minibatches)
        # Statistics stay fixed across epochs. Actor bootstraps still take
        # the differentiable path from raw inputs.
        if not normalized and mbrl.critic_epochs > 1 and mbrl.bf16 and cobs.is_cuda:
            cobs = self.critic.bf16_fit_inputs(cobs)
            normalized = True
        predict = self.critic.forward_normalized if normalized else self.critic
        compile_loss = normalized and mbrl.compile and cobs.is_cuda
        histogram_loss = None
        if isinstance(self.critic, HistogramCritic):
            metrics["critic/hl_clipped"].append(
                (targets.abs() > self.critic.limit).float().mean()
            )
            histogram_loss = self.critic.histogram_loss
            if compile_loss:
                if not hasattr(self, "_compiled_histogram_loss"):
                    self._compiled_histogram_loss = torch.compile(
                        histogram_loss, dynamic=False, fullgraph=True
                    )
                histogram_loss = self._compiled_histogram_loss
        losses = []
        for _ in range(mbrl.critic_epochs):
            perm = torch.randperm(n, device=self.device)
            for j in range(mbrl.critic_minibatches):
                idx = perm[j * mb : (j + 1) * mb]
                if histogram_loss is not None:
                    loss = histogram_loss(cobs, targets, idx, normalized, mbrl.bf16)
                else:
                    v = predict(cobs.index_select(0, idx), bf16=mbrl.bf16)
                    loss = (v - targets[idx]).square().mean()
                self.critic_optim.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.critic.net.parameters(), mbrl.critic_grad_clip_norm
                )
                self.critic_optim.step()
                losses.append(loss.detach())
        metrics["critic/loss"].append(torch.stack(losses).mean())
        metrics["critic/target_mean"].append(targets.mean())

    # ------------------------------------------------------------ loop
    def _flush(
        self, metrics: dict[str, list], stats: dict[str, list], it_time: float
    ) -> dict[str, float]:
        means: dict[str, Tensor] = {}
        for src in (metrics, stats):
            for k, vals in src.items():
                if not vals:
                    continue
                name = k if "/" in k else f"env/{k}"
                values = [
                    torch.as_tensor(v, device=self.device, dtype=torch.float32)
                    for v in vals
                ]
                means[name] = torch.stack(values).mean()
            src.clear()
        out = _read_scalars(means)  # one host read for every mean
        out.update(self._dynamics_eval())
        if self._unpublished_ends is not None:
            self._check_final_obs()
        out["train/lr_factor"] = self._lr_factor()
        if self._actor_lr.on:
            self._observe_actor_lr(out)
        if self._device_counts is not None:
            self._read_device_counts(out)
        out["perf/iteration_s"] = it_time
        if "env/env_reward" in out:
            out["train/step_reward_mean"] = out["env/env_reward"]
        count, length, reward = self._episode_sums.tolist()
        self._episode_sums.zero_()
        if count > 0:
            out["episode/length"] = length / count
            out["episode/return"] = reward / count
        if self._eprobe is not None:
            out.update(self._eprobe.log_metrics())  # host values, set once per sweep
        return out

    def _check_final_obs(self) -> None:
        """At a log row: an env without ``final_obs`` must not turn the option off quietly."""
        missing = int(self._unpublished_ends)
        if missing:
            msg = (
                f"mbrl.fit_terminal_transitions and mbrl.norm_from_collection read the true last state of an episode, "
                f"and {missing} episodes ended since the last log row with no final_obs. This env does not publish it."
            )
            raise RuntimeError(msg)

    def _read_device_counts(self, row: dict[str, float]) -> None:
        """``mbrl.no_sync``: at a log row, the only host read of the device counts."""
        row.update(zip(DEVICE_COUNTS, self._device_counts.tolist(), strict=True))
        self._device_counts.zero_()
        if row["imagine/risk_draws"]:
            self.log.info(
                "replay risk starts it=%d proposed_hits=%.0f inserts=%.0f starts=%.0f",
                self._iteration,
                row["imagine/risk_hits"],
                row["imagine/risk_inserts"],
                row["imagine/risk_draws"],
            )
        if row["imagine/invalid_starts"] > 0:
            msg = (
                f"mbrl.no_sync: {row['imagine/invalid_starts']:.0f} imagination starts since the last log row had fewer "
                "than the horizon's frames left, because under half of the candidates were valid. Unset mbrl.no_sync or "
                "reduce mbrl.horizon."
            )
            raise RuntimeError(msg)

    def _observe_actor_lr(self, row: dict[str, float]) -> None:
        """At a log row, the only host read of the return's device sums."""
        ret = None
        if self._actor_lr.watches_return:
            total, steps = self._return_sums.tolist()
            self._return_sums.zero_()
            if steps > 0:
                ret = total / steps
                row["train/normalized_return"] = ret
        message = self._actor_lr.observe(self._iteration, ret)
        if message:
            self.log.info(message)
        row["train/actor_lr_mult"] = self._actor_lr.at(self._iteration)

    def _env_log_metrics(self) -> dict[str, Any]:
        """The env's live scalars; ``_collect_step`` averages ``extras["log"]`` itself."""
        reader = self._env_attribute("live_log_metrics", None)
        if not callable(reader):
            return {}
        return _read_scalars(reader())

    def _checkpoint_dir(self) -> Path:
        return self.log_dir / self.config.logger.save_path

    def ensure_replay(self) -> SequenceReplay:
        """Allocate the per-env replay on first use (training, or an offline
        probe that collects with ``_collect_step``)."""
        if self.replay is None:
            self._apply_training_compile_options()
            mbrl, t = self.config.mbrl, self.task
            self.replay = SequenceReplay(
                self._num_envs,
                mbrl.replay_steps,
                t.state_dim,
                t.action_dim,
                t.context_dim,
                self.device,
                terminal_states=mbrl.fit_terminal_transitions,
                host_mapped=mbrl.replay_host_mapped,
            )
            # Collection draws its sensor noise as a function of (seed, env,
            # replay row), so a real-window re-simulation sees the same noise.
            self._noise_seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
            self._env_ids = torch.arange(self._num_envs, device=self.device)
            self._episode_length = torch.zeros(self._num_envs, device=self.device)
            self._episode_return = torch.zeros(self._num_envs, device=self.device)
            self._episode_sums = torch.zeros(3, device=self.device)
            if self._actor_lr.watches_return:
                self._return_sums = torch.zeros(2, device=self.device)
            if mbrl.no_sync:
                self._device_counts = torch.zeros(
                    len(DEVICE_COUNTS), device=self.device
                )
            if mbrl.fit_terminal_transitions or mbrl.norm_from_collection:
                self._unpublished_ends = torch.zeros(
                    (), dtype=torch.long, device=self.device
                )
            if mbrl.update_graphs:
                self.replay.use_device_head(fill=mbrl.graph_early)
                self._build_update_graphs()
        return self.replay

    # ------------------------------------------------------------ update graphs
    def _build_update_graphs(self) -> None:
        """``mbrl.update_graphs``: the two updates as ``GraphedUpdate``s on one memory
        pool, replayed in the order they capture: dynamics model, then actor-critic.
        Both wait for a full ring, where the sampling bounds stop changing size, or
        with ``mbrl.graph_early`` for nothing, the fill level being on the device; the
        actor-critic update also waits for the policy average's first copy, which is
        a host branch."""
        rp = self.replay
        assert rp is not None
        pool = torch.cuda.graph_pool_handle()
        early = self.config.mbrl.graph_early

        def sampling_capturable() -> bool:
            return early or rp.steps >= rp.capacity

        def average_started() -> bool:
            return all(avg.updates > 0 for avg in self._averages())

        self._graphs = {
            "dynamics": GraphedUpdate(
                lambda: _stacked(self._fit_dynamics),
                sampling_capturable,
                "the dynamics-model update",
                pool=pool,
                log=self.log.info,
            ),
            "actor_critic": GraphedUpdate(
                lambda: _stacked(self._update_actor_critic),
                lambda: sampling_capturable() and average_started(),
                "the actor-critic update",
                pool=pool,
                on_replay=self._count_average_step,
                log=self.log.info,
            ),
        }

    def _count_average_step(self) -> None:
        """The captured policy averages' steps leave their host counters behind."""
        for avg in self._averages():
            avg.updates += 1

    def _run_update(
        self,
        name: str,
        update: Callable[[dict[str, list]], None],
        metrics: dict[str, list],
    ) -> None:
        """``update`` eagerly, or through its graph with ``mbrl.update_graphs``."""
        if self._graphs is None:
            update(metrics)
            return
        graph = self._graphs[name]
        # Warmup reveals whether this rollout logs separate return and bootstrap
        # gradients. Keep their periodic backwards out of capture and replay.
        interval = self.config.mbrl.log_interval_iters
        if (
            name == "actor_critic"
            and graph.calls >= graph.warmup
            and self._has_split_gradients
            and self.config.mbrl.log_split_gradients
            and interval > 1
            and self._iteration % interval == 0
        ):
            update(metrics)
            return
        for key, values in graph().items():
            metrics[key].extend(values.unbind(0))

    def _imagination_horizon(self) -> int:
        mbrl = self.config.mbrl
        switch = getattr(mbrl, "short_horizon_iters", 0)
        return 16 if switch and self._iteration < switch else mbrl.horizon

    def _prepare_updates(self) -> None:
        switch = getattr(self.config.mbrl, "short_horizon_iters", 0)
        if switch and self._iteration in (0, switch):
            self.log.info(
                "ramp step=%d actual_horizon=%d",
                self._iteration,
                self._imagination_horizon(),
            )
        if switch and self._iteration == switch and self._graphs is not None:
            # Rebuild only the fixed-length actor rollout. The shared pool
            # is safe because dynamics still runs first on every iteration.
            old = self._graphs["actor_critic"]
            if old.calls:
                torch.cuda.synchronize()
                self._graphs["actor_critic"] = GraphedUpdate(
                    old.fn,
                    old.ready,
                    old.name,
                    pool=old.pool,
                    on_replay=old.on_replay,
                    log=old.log,
                    warmup=old.warmup,
                )
        self._set_lrs()
        refresh = getattr(self.task, "refresh", None)
        if callable(refresh):
            refresh()  # e.g. curriculum-moved termination thresholds

    def _updates_due(self) -> list[tuple[str, Callable[[dict[str, list]], None]]]:
        """This iteration's updates: none until the replay holds a window, and no
        actor-critic update during the dynamics model's warm-up."""
        mbrl = self.config.mbrl
        assert self.replay is not None
        held = self.replay.steps - self.replay.oldest
        if held <= max(mbrl.dynamics_window, self.task.history) + 2:
            return []
        due = [("dynamics", self._fit_dynamics)]
        if self._iteration >= mbrl.dynamics_warmup_iters:
            due.append(("actor_critic", self._update_actor_critic))
        return due

    def _collect_beside_updates(
        self,
        obs: dict[str, Any],
        n_steps: int,
        phase: MutableMapping[str, float],
        metrics: dict[str, list],
        stats: dict[str, list],
    ) -> dict[str, Any]:
        """``mbrl.overlap_env_step``: each update runs while the env computes a step.
        The last steps carry one update each and the very last any that remain, so
        an update samples the replay up to the row its step is taken from."""
        due = self._updates_due()
        first = max(0, n_steps - len(due))
        for j in range(n_steps):
            carried = due[max(0, j - first) : j - first + 1]
            if j == n_steps - 1:
                carried = due[max(0, j - first) :]
            with self._profile_iteration_phase(phase, "collect"):
                rows, action = self._begin_collect_step(obs)
                self._isaac.step_async(action)
            try:
                for name, update in carried:
                    with self._profile_iteration_phase(phase, name):
                        self._run_update(name, update, metrics)
            finally:  # a step in flight is always read back
                with self._profile_iteration_phase(phase, "collect"):
                    result = self._isaac.step_wait()
            with self._profile_iteration_phase(phase, "collect"):
                obs = self._finish_collect_step(rows, action, result, stats)
        return obs

    @honours_train_time_budget
    def train(self) -> None:  # type: ignore[override]
        if self._inference_loaded:
            msg = "load_policy restores a policy for inference; resume training with load_model."
            raise RuntimeError(msg)
        mbrl = self.config.mbrl
        t = self.task
        self.ensure_replay()
        total_frames = int(self.config.collector.total_frames)
        self.log.info("MBRL task: %s", t.describe())
        obs, _ = self._isaac.reset()
        self._frames_processed = self._resume_frame_offset
        metrics: dict[str, list] = defaultdict(list)
        stats: dict[str, list] = defaultdict(list)
        meta = TrainingMetadata(total_iterations=0)
        started = False
        last_log = time.monotonic()
        iters_since_log = 0
        writer = self._checkpoint_writer = (
            CheckpointWriter() if mbrl.ckpt_light else None
        )
        self._last_full_seconds = self.train_elapsed_seconds()
        try:
            if mbrl.eprobe_share > 0:
                self._start_eprobe()
            while True:
                if self._eprobe is not None:
                    # NDM Gym's ``probe.tick(it, ...)``: before this iteration's collection.
                    self._eprobe.tick(self._iteration, self._deployed_payload)
                self._step_acc += mbrl.env_steps_per_iter
                n_steps = int(self._step_acc)
                self._step_acc -= n_steps
                if not started:
                    n_steps = max(n_steps, mbrl.min_replay_steps)
                frames_before = self._frames_processed
                phase: dict[str, float] = {}
                if mbrl.overlap_env_step and started and n_steps > 0:
                    self._prepare_updates()
                    obs = self._collect_beside_updates(
                        obs, n_steps, phase, metrics, stats
                    )
                else:
                    with self._profile_iteration_phase(phase, "collect"):
                        for _ in range(n_steps):
                            obs = self._collect_step(obs, stats)
                    if not started:
                        self._start_train_clock()
                        started = True
                    self._prepare_updates()
                    for name, update in self._updates_due():
                        with self._profile_iteration_phase(phase, name):
                            self._run_update(name, update, metrics)
                for name, sec in phase.items():
                    metrics[f"perf/{name}_s"].append(torch.tensor(sec))
                self._iteration += 1
                iters_since_log += 1
                meta.frames_processed = self._frames_processed
                stop = (
                    self._train_time_budget_reached()
                    or (total_frames > 0 and self._frames_processed >= total_frames)
                    or self._calibration_step(self._frames_processed)
                )
                if self._iteration % mbrl.log_interval_iters == 0 or stop:
                    now = time.monotonic()
                    flushed = self._flush(
                        metrics, stats, (now - last_log) / max(1, iters_since_log)
                    )
                    last_log, iters_since_log = now, 0
                    self.log_training_metrics(
                        flushed,
                        frames=self._frames_processed,
                        iteration=self._iteration,
                    )
                    self.log.info(
                        "it=%d frames=%d t=%.0fs dyn=%.4f k8_root=%.1fmm k8_joint=%.2fdeg obj=%.3f alive_H=%.3f env_r=%.4f it_s=%.3f",
                        self._iteration,
                        self._frames_processed,
                        self.train_elapsed_seconds(),
                        flushed.get("dynamics/loss", float("nan")),
                        flushed.get("dynamics_eval/k8_root_pos_mm", float("nan")),
                        flushed.get("dynamics_eval/k8_joint_pos_deg", float("nan")),
                        flushed.get("actor/objective", float("nan")),
                        flushed.get("imagine/alive_H", float("nan")),
                        flushed.get("env/env_reward", float("nan")),
                        flushed.get("perf/iteration_s", float("nan")),
                    )
                    if "real/pelvis_dev_mm" in flushed:
                        self.log.info(
                            "real windows: pelvis_dev=%.1fmm action_dev0=%.4f alive_H=%.3f reward=%.4f",
                            flushed["real/pelvis_dev_mm"],
                            flushed.get("real/action_dev0", float("nan")),
                            flushed.get("real/alive_H", float("nan")),
                            flushed.get("real/reward_mean", float("nan")),
                        )
                    if "perf/collect_s" in flushed:
                        self.log.info(
                            "phases: collect=%.3fs dynamics=%.3fs actor_critic=%.3fs",
                            flushed.get("perf/collect_s", float("nan")),
                            flushed.get("perf/dynamics_s", float("nan")),
                            flushed.get("perf/actor_critic_s", float("nan")),
                        )
                if self._should_save_checkpoint(
                    frames_processed=self._frames_processed,
                    frames_in_iteration=self._frames_processed - frames_before,
                ):
                    if writer is None:
                        self.save_model(
                            self._checkpoint_dir(), step=self._frames_processed
                        )
                    elif (
                        not stop
                    ):  # the end's full file holds these frames (NDM: ``not final_ck``)
                        self._write_light_checkpoint(writer)
                if stop:
                    meta.stop_after_iteration = True
                    break
            self._save_after_writer(writer, lambda: self._save_end(meta))
        except KeyboardInterrupt:
            self._save_after_writer(
                writer,
                lambda: self.save_model(
                    self._checkpoint_dir(), step=self._frames_processed
                ),
            )
            raise
        finally:
            self._checkpoint_writer = None
            if writer is not None:
                writer.close()
            if self._eprobe is not None:
                self._eprobe.close()
                self._eprobe = None

    def _start_eprobe(self) -> None:
        """``mbrl.eprobe_share``: the env's probe, with a resumed run's probe state."""
        self._eprobe = self._isaac.make_eval_probe(self.config.mbrl, self.log_dir)
        if self._eprobe_resume is not None:
            self._eprobe.load_state_dict(self._eprobe_resume)
            self._eprobe_resume = None

    def _deployed_payload(self) -> dict[str, Any]:
        """What a probe sweep runs: the checkpoint's policy entries, copied to the CPU."""
        self._publish_mlx_checkpoint()
        return cpu_snapshot(
            {
                "policy_state_dict": self.collector_policy.state_dict(),
                "policy_meta": self.policy_meta(),
            }
        )

    def _save_end(self, meta: TrainingMetadata) -> None:
        if self._train_time_budget_reached():
            self._finish_train_time_budget(meta)
        else:
            self.save_model(self._checkpoint_dir(), step=self._frames_processed)

    @staticmethod
    def _save_after_writer(
        writer: CheckpointWriter | None, save: Callable[[], None]
    ) -> None:
        """``save`` on the main thread once ``mbrl.ckpt_light``'s writer is idle.

        Both can write one ``model_step_<frames>.pt``, and two writes through one
        temporary name leave a crash and a corrupt file. A failed background
        write still raises, after ``save``.
        """
        try:
            if writer is not None:
                writer.close()
        finally:
            save()

    # ------------------------------------------------------------ checkpoint
    def policy_meta(self) -> dict[str, Any]:
        t = self.task
        # Only a residual policy records it: the default metadata stays the baseline's.
        residual = {"actor_residual": True} if self._residual else {}
        return {
            "arch": ARCH_TAG,
            "in_keys": [list(k) for k in t.policy_in_keys],
            "policy_obs_dim": t.policy_obs_dim,
            "action_dim": t.action_dim,
            **self._actor_meta,
            "task_model": str(self.config.mbrl.task_model),
            "sensor_noise": bool(self.config.mbrl.sensor_noise),
            "bf16": bool(self.config.mbrl.bf16),
            "goal_binding": _plain(t.goal_binding())
            if hasattr(t, "goal_binding")
            else None,
            **residual,
        }

    def _publish_mlx_checkpoint(self) -> None:
        if self._mlx_dynamics is not None:
            self._mlx_dynamics.publish_to_torch()
            self._mlx_dynamics.export_optimizer()
        if self._mlx_ac is not None:
            self._mlx_ac.export_optimizers()

    def _checkpoint_payload(self, frames: int) -> dict[str, Any]:
        self._publish_mlx_checkpoint()
        payload = {
            "policy_state_dict": self.collector_policy.state_dict(),
            "policy_meta": self.policy_meta(),
            "dynamics_state_dict": self.dynamics.state_dict(),
            "critic_state_dict": self.critic.state_dict(),
            "optimizers": {
                "dynamics": self.dynamics_optim.state_dict(),
                "actor": self.actor_optim.state_dict(),
                "critic": self.critic_optim.state_dict(),
            },
            "dynamics_config": _plain(dataclasses.asdict(self.config.mbrl)),
            "task": _plain(self.task.describe()),
            "iteration": int(self._iteration),
            "cumulative_env_frames": frames,
            "cumulative_train_seconds": self.train_elapsed_seconds(),
        }
        if self._rebar is not None:
            payload["rebar"] = self._rebar.state_dict()
        if self.actor_avg is not None:
            payload["policy_live_state_dict"] = self.policy.state_dict()
            payload["actor_ema_updates"] = self.actor_avg.updates
        if self._extra_avgs:
            # Before its first update an average holds stale normalizers, as in
            # ``_deploys_average``: save the live actor.
            payload["extra_policy_state_dicts"] = {
                key: (policy if avg.updates > 0 else self.policy).state_dict()
                for key, (avg, policy) in self._extra_avgs.items()
            }
            payload["extra_policy_updates"] = {
                key: avg.updates for key, (avg, _) in self._extra_avgs.items()
            }
        payload.update(self._actor_lr.state_dict())
        if run_metadata := getattr(self, "_run_metadata", None):
            payload["imitationlab"] = run_metadata
        if self._eprobe is not None:
            payload["eprobe"] = (
                self._eprobe.state_dict()
            )  # NDM Gym's eprobe_fail, eprobe_focus, eprobe_focus_share
        return payload

    def save_model(
        self, path: str | Path | None = None, step: int | None = None
    ) -> None:
        base = Path(path) if path else self._checkpoint_dir()
        frames = int(step if step is not None else self._frames_processed)
        target = base if base.suffix == ".pt" else base / f"model_step_{frames}.pt"
        target.parent.mkdir(parents=True, exist_ok=True)
        if self._checkpoint_writer is not None:
            # The run's last periodic checkpoint can be a background write of this file.
            self._checkpoint_writer.wait()
        atomic_save(self._checkpoint_payload(frames), target)

    def _write_light_checkpoint(self, writer: CheckpointWriter) -> None:
        """``mbrl.ckpt_light``: the periodic checkpoint. The copy to the CPU blocks
        the loop; the write to disk does not. ``policy_step_<frames>.pt`` is not
        a name a resume looks for, and ``load_model`` refuses the file anyway."""
        frames, directory = self._frames_processed, self._checkpoint_dir()
        payload = self._checkpoint_payload(frames)
        light = {key: payload[key] for key in LIGHT_CHECKPOINT_KEYS}
        for key in ("imitationlab", "extra_policy_state_dicts", "extra_policy_updates"):
            if key in payload:
                light[key] = payload[key]
        writer.submit(cpu_snapshot(light), directory / f"policy_step_{frames}.pt")
        elapsed = self.train_elapsed_seconds()
        if full_checkpoint_due(
            elapsed, self._last_full_seconds, self.config.mbrl.last_every_min
        ):
            writer.submit(cpu_snapshot(payload), directory / f"model_step_{frames}.pt")
            self._last_full_seconds = elapsed

    def save(self, path: str | Path) -> None:
        self.save_model(path)

    def _read_checkpoint(
        self, path: str, map_location: torch.device | str, *, inference: bool = False
    ) -> dict[str, Any]:
        """A checkpoint whose policy interface matches this agent, and for a resume
        (not ``inference``) its actor's shape too."""
        if torch.device(map_location).type == "mps":
            map_location = "cpu"  # Checkpoints may contain float64 normalizer counts.
        data = torch.load(path, map_location=map_location, weights_only=False)
        meta = data.get("policy_meta") or {}
        if meta.get("arch") != ARCH_TAG:
            msg = f"{path} is not a {ARCH_TAG} checkpoint (arch={meta.get('arch')!r})."
            raise ValueError(msg)
        mine = self.policy_meta()
        keys = ["in_keys", "policy_obs_dim", "action_dim"]
        # Checkpoints written before the activation field were ELU.
        meta.setdefault("actor_activation", "elu")
        if not inference:  # an inference load builds the checkpoint's actor
            theirs, ours = actor_shape(meta), actor_shape(mine)
            for key in ACTOR_SHAPE_KEYS:
                if theirs.get(key) != ours.get(key):
                    msg = f"checkpoint policy_meta[{key!r}]={theirs.get(key)!r} != agent {ours.get(key)!r}"
                    raise ValueError(msg)
        # The goal input is bound by what produces it (e.g. the frozen skill
        # encoder's weights), not by its width; older checkpoints predate it.
        if meta.get("goal_binding") is not None:
            keys.append("goal_binding")
        for key in keys:
            if meta.get(key) != mine[key]:
                msg = f"checkpoint policy_meta[{key!r}]={meta.get(key)!r} != agent {mine[key]!r}"
                raise ValueError(msg)
        return data

    def load_policy(self, path: str) -> None:
        """Inference load: ``policy_state_dict`` and ``policy_meta``, nothing else.

        The checkpoint's dynamics model, critic and optimizers do not matter here,
        so a run with other sizes or optimizers scores on an agent built from
        the task's default config. How the policy acts comes from the
        checkpoint, not from that default config. An agent loaded this way
        refuses to train: use ``load_model`` to resume.
        """
        data = self._read_checkpoint(path, "cpu", inference=True)
        meta = data["policy_meta"]
        assert self.policy is not None
        shape = actor_shape(meta)
        if shape != actor_shape(self.policy_meta()):
            self._build_inference_actor(shape)
        self.policy.load_state_dict(data["policy_state_dict"], strict=True)
        # Checkpoints written before ``policy_meta["bf16"]`` keep it in ``dynamics_config``.
        self.policy_net.bf16 = bool(
            meta.get(
                "bf16",
                (data.get("dynamics_config") or {}).get("bf16", self.policy_net.bf16),
            )
        )
        if "sensor_noise" in meta and hasattr(self.task, "sensor_noise"):
            self.task.sensor_noise = bool(meta["sensor_noise"])
        # Checkpoints written before ``policy_meta["actor_residual"]`` output the action itself.
        self._set_residual(bool(meta.get("actor_residual", False)))
        for avg in self._averages():
            avg.updates = 0  # ``self.policy`` now holds what is deployed
        self._inference_loaded = True

    def _build_inference_actor(self, shape: dict[str, Any]) -> None:
        """``load_policy``: the checkpoint's actor shape in place of this agent's. The
        agent's own average goes: the loaded ``policy_state_dict`` is what deploys."""
        goal, task_goal = (
            shape.get("actor_goal_dim"),
            getattr(self.task, "policy_goal_dim", None),
        )
        if goal is not None and task_goal is not None and goal != task_goal:
            msg = f"checkpoint policy_meta['actor_goal_dim']={goal} != the task's goal width {task_goal}"
            raise ValueError(msg)
        self.actor = self._build_actor(shape)
        self.policy_net.actor = self.actor
        self.actor_avg = None
        self.policy_avg = None
        self._extra_avgs = {}
        self._actor_meta = {
            k: v for k, v in shape.items() if (k, v) != ("actor_arch", "flat")
        }

    def load_model(self, path: str) -> None:
        """Resume load: every component, strictly. A checkpoint from another
        configuration or without the training state raises (see ``load_policy``)."""
        data = self._read_checkpoint(path, self.device)
        mbrl = self.config.mbrl
        required = ["dynamics_state_dict", "critic_state_dict", "optimizers"]
        if mbrl.actor_ema > 0:
            required += ["policy_live_state_dict", "actor_ema_updates"]
        if self._extra_avgs:
            required += ["extra_policy_state_dicts", "extra_policy_updates"]
        missing = [key for key in required if data.get(key) is None]
        if missing:
            msg = f"{path} has no {missing}: it cannot resume training. Use load_policy to score it."
            raise ValueError(msg)
        if mbrl.eprobe_share > 0 and data.get("eprobe") is None:
            msg = f"{path} holds no probe state (eprobe): it cannot resume mbrl.eprobe_share; resume it with the option off."
            raise ValueError(msg)
        saved = data.get("dynamics_config") or {}
        if getattr(mbrl, "actor_parity", False) and not saved.get(
            "actor_mirror_symmetry"
        ):
            raise ValueError("mbrl.actor_parity requires a paired training checkpoint.")
        for name, before_the_field in RESUME_MATCH.items():
            if saved.get(name, before_the_field) != getattr(mbrl, name):
                msg = f"mbrl.{name}={getattr(mbrl, name)!r} must match the checkpoint's {saved.get(name, before_the_field)!r} to resume."
                raise ValueError(msg)
        assert self.policy is not None
        if self.actor_avg is not None:
            self.policy.load_state_dict(data["policy_live_state_dict"], strict=True)
            self.policy_avg.load_state_dict(data["policy_state_dict"], strict=True)  # type: ignore[union-attr]
            self.actor_avg.updates = int(data["actor_ema_updates"])
        else:
            self.policy.load_state_dict(data["policy_state_dict"], strict=True)
        if getattr(mbrl, "actor_parity", False):
            assert self.paired is not None
            self._parity.check_weights(self.paired)
        for key, (avg, policy) in self._extra_avgs.items():
            policy.load_state_dict(data["extra_policy_state_dicts"][key], strict=True)
            avg.updates = int(data["extra_policy_updates"][key])
        self.dynamics.load_state_dict(data["dynamics_state_dict"])
        self.critic.load_state_dict(data["critic_state_dict"])
        for name, opt in (
            ("dynamics", self.dynamics_optim),
            ("actor", self.actor_optim),
            ("critic", self.critic_optim),
        ):
            opt.load_state_dict(data["optimizers"][name])
        # The compiled update is rebuilt from the loaded model and its own moments.
        self._mlx_dynamics = self._mlx_ac = None
        if "dynamics_mlx" in data["optimizers"]:
            restore_legacy_mlx_moments(
                self.dynamics, self.dynamics_optim, data["optimizers"]["dynamics_mlx"]
            )
        self._conform_loaded_optimizers()
        if self._graphs is not None:
            # The loaded optimizer state is new tensors, which a captured graph does not
            # read: new graphs, on a new pool, warm up and capture again.
            self._build_update_graphs()
        if self._rebar is not None and "rebar" in data:
            self._rebar.load_state_dict(data["rebar"])
        self._actor_lr.load_state_dict(data)
        if mbrl.eprobe_share > 0:
            self._eprobe_resume = data["eprobe"]
            if self._eprobe is not None:  # a load during training
                self._eprobe.load_state_dict(self._eprobe_resume)
                self._eprobe_resume = None
        self._iteration = int(data.get("iteration", 0))
        frames = data.get("cumulative_env_frames")
        if frames is not None:
            self._resume_frame_offset = int(frames)
        self._restore_train_clock(data)
