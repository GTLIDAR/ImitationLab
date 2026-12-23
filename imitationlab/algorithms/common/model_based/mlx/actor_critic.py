"""Pathwise imagined actor updates and detached TD(lambda) regression on MLX."""

from functools import partial
from weakref import finalize, proxy

import mlx.core as mx
import mlx.nn as nn
import torch

from . import ops
from .dynamics import forward
from ..muon import MuonAdam


def _import(tensors):
    return {name: mx.from_dlpack(t.detach()) for name, t in tensors.items()}


def _copy(tensors, values):
    for name, t in tensors.items():
        t.copy_(torch.from_dlpack(values[name]))


def _split(optimizer):
    return (
        (optimizer.muon, optimizer.adam)
        if isinstance(optimizer, MuonAdam)
        else (None, optimizer)
    )


def _init(module, optimizer):
    params = {
        k: mx.array(v.detach().cpu().numpy()) for k, v in module.named_parameters()
    }
    muon, adam = _split(optimizer)
    state = ops.optimizer_state(params, muon is not None)
    ops.import_moments(state, dict(module.named_parameters()), muon, adam)
    return state


def _step(optimizer, clip, value=0):
    muon, adam = _split(optimizer)
    group = adam.param_groups[0]
    return ops.make_optimizer_step(
        group["betas"],
        group["eps"],
        group["weight_decay"],
        muon.param_groups[0] if muon else None,
        clip,
        value,
        skip_nonfinite=True,
    )


def _rates(optimizer):
    muon, adam = _split(optimizer)
    return tuple(mx.array(float(o.param_groups[0]["lr"])) for o in (muon or adam, adam))


def _elu(x):
    # Reverse mode also evaluates the inactive exponential's derivative.
    return mx.where(x > 0, x, mx.expm1(mx.minimum(x, 80.0)))


def _activation(name):
    return _elu if name.lower() == "elu" else getattr(nn, name.lower())


def _normalize(obs, norm):
    return (obs - norm["mean"]) * mx.rsqrt(norm["var"] + 1e-4)


def _network(layers, x, activation):
    for _, wt, bias in layers[:-1]:
        x = activation(ops.affine_precast(x, wt, bias))
    _, wt, bias = layers[-1]
    return ops.affine_precast(x, wt, bias)


class MLXActorCritic:
    """Own the trained networks and moments. Torch owns the live policy normalizer."""

    def __init__(self, learner):
        self.mbrl = mbrl = learner.config.mbrl
        self.task = learner.task.mlx_task()
        self.actor, self.critic = learner.actor, learner.critic
        self.ao, self.co = learner.actor_optim, learner.critic_optim
        self.actor_state = _init(self.actor, self.ao)
        self.critic_state = _init(self.critic, self.co)
        self.critic_norm = _import(dict(self.critic.obs_norm.named_buffers()))
        self.average = learner.actor_avg
        if self.average:
            # Independent snapshots: publication overwrites these Torch buffers.
            sd = self.average.module.state_dict()
            self.ema = {
                k: mx.array(v.cpu().numpy())
                for k, v in sd.items()
                if k.startswith("net.")
            }
            self.ema_norm = {
                k: mx.array(v.cpu().numpy())
                for k, v in self.average.module.obs_norm.named_buffers()
            }
        self.actor_activation = _activation(mbrl.actor_activation)
        self.critic_activation = _activation(mbrl.critic_activation)
        self.actor_step = mx.compile(
            _step(self.ao, mbrl.actor_grad_clip_norm, mbrl.actor_grad_clip_value)
        )
        self.critic_step = _step(self.co, mbrl.critic_grad_clip_norm)
        # MLX owns the compiled callables. A strong bound method would also keep
        # the learner's reference bank and all its optimizer buffers alive.
        owner = proxy(self)
        self.rollout_grad = mx.compile(
            mx.value_and_grad(partial(type(self)._rollout, owner))
        )
        self.targets = mx.compile(partial(type(self)._targets, owner))
        self.fit_critic = mx.compile(partial(type(self)._fit_critic, owner))
        self.seed = learner.config.seed
        self._published = torch.mps.Event()
        # Keep the fence alive through the last asynchronous MPS copy.
        finalize(self, self._published.synchronize)

    def _value(self, params, norm, x):
        return self._critic_value_prenorm(params, _normalize(x, norm))

    def _critic_value_prenorm(self, params, x):
        layers = ops.precast_params(params, self.mbrl.bf16)
        return _network(layers, x, self.critic_activation)[..., 0]

    def _rollout(self, actor, anorm, critic, cnorm, dp, dn, start, noise):
        state, prop, prev, ctx, rank, frame = start
        mbrl, t = self.mbrl, self.task
        actor_layers = ops.precast_params(actor, mbrl.bf16)
        dynamics_layers = ops.precast_params(dp, mbrl.bf16)
        H = mbrl.horizon
        window = t.reference_window(rank, frame, H)
        ref = {k: v[:, 0] for k, v in window.items()}
        cobs = [
            mx.stop_gradient(t.critic_obs(state, ctx, ref, t.body_states(state)[0]))
        ]
        alive = mx.ones(rank.shape)
        total = mx.zeros(rank.shape)
        rewards, dones, continuations = [], [], []
        actor_h = mbrl.actor_horizon if 0 < mbrl.actor_horizon < H else H
        for j in range(H):
            obs = t.policy_obs(prop, ref)
            a = _network(actor_layers, _normalize(obs, anorm), self.actor_activation)
            if mbrl.actor_residual:
                a = a + t.reference_setpoint(obs)
            out = forward(
                dp, dn, t.dynamics_input(state, a, ctx), layers=dynamics_layers
            )
            state = t.structured_integrate(state, out)
            cont = ~t.clip_end(ref)
            ref = {k: v[:, j + 1] for k, v in window.items()}
            bodies = t.body_states(state)
            r, _ = t.reward(state, a, prev, ref, bodies)
            d = t.termination(
                state,
                ref,
                imagine_termination=mbrl.imagine_termination,
                termination_gradient=mbrl.termination_gradient,
            )
            new = t.proprio(state, a, ctx, ref, noise[j] if mbrl.sensor_noise else None)
            prop = mx.concatenate((prop[:, 1:], new[:, None]), axis=1)
            prev = a
            total = total + (mbrl.gamma**j) * alive * r
            alive = alive * (1 - d) * cont
            features = t.critic_obs(state, ctx, ref, bodies[0])
            cobs.append(mx.stop_gradient(features))
            rewards.append(r)
            dones.append(d)
            continuations.append(cont)
            if j + 1 == actor_h:
                objective = total
                if mbrl.critic_bootstrap:
                    objective = objective + mbrl.gamma**actor_h * alive * self._value(
                        critic, cnorm, features
                    )
                if actor_h < H:
                    state, prop, prev = map(mx.stop_gradient, (state, prop, prev))
        aux = [
            mx.stop_gradient(mx.stack(xs, axis=1))
            for xs in (cobs, rewards, dones, continuations)
        ]
        return -objective.mean(), (*aux, mx.stop_gradient(alive.mean()))

    def _targets(self, critic, norm, cobs, r, d, cont):
        B, T, D = cobs.shape
        flat = cobs.reshape(-1, D)
        finite = mx.isfinite(flat).all(axis=-1)
        safe_flat = mx.where(finite[:, None], flat, 0.0)
        norm = ops.update_norm(norm, safe_flat, finite, mx.array(True))
        values = self._value(critic, norm, flat).reshape(B, T)
        nxt = values[:, -1]
        targets = []
        lam = self.mbrl.gae_lambda
        for j in reversed(range(T - 1)):
            nxt = r[:, j] + self.mbrl.gamma * (1 - d[:, j]) * cont[:, j] * (
                (1 - lam) * values[:, j + 1] + lam * nxt
            )
            targets.append(nxt)
        return (
            norm,
            cobs[:, :-1].reshape(-1, D),
            mx.stack(targets[::-1], axis=1).flatten(),
        )

    def _fit_batch(self, state, x, y, indices, lr):
        def loss(params):
            return (
                (self._critic_value_prenorm(params, x[indices]) - y[indices]) ** 2
            ).mean()

        value, grad = mx.value_and_grad(loss)(state["params"])
        state, _ = self.critic_step(state, grad, lr, lr)
        return state, value

    def _fit_critic(self, state, norm, x, y, perms, lr):
        x = _normalize(x, norm)
        if self.mbrl.bf16:
            x = x.astype(mx.bfloat16)
        losses = []
        for epoch in perms:
            for indices in epoch:
                state, loss = self._fit_batch(state, x, y, indices, lr)
                losses.append(loss)
        return state, mx.stack(losses).mean()

    @torch.no_grad()
    def update(self, start, dynamics, hybrid, iteration, *, noise=None, perms=None):
        """Fit from replay starts, then publish the live and averaged policies for collection."""
        mbrl = self.mbrl
        b = start[0].shape[0]
        fit = mbrl.critic_fit and iteration % max(1, mbrl.critic_update_every) == 0
        noise_key, perm_key = mx.random.split(mx.random.key(self.seed + iteration))
        snapshot = {k: v.clone() for k, v in self.actor.obs_norm.named_buffers()}
        torch.mps.synchronize()
        start = tuple(mx.from_dlpack(x.detach()) for x in start)
        if noise is None:
            noise = (
                mx.random.uniform(
                    -1, 1, (mbrl.horizon, b, start[1].shape[-1]), key=noise_key
                )
                if mbrl.sensor_noise
                else mx.array(0.0)
            )
        elif isinstance(noise, torch.Tensor):
            noise = mx.from_dlpack(noise)
        anorm = _import(snapshot)
        if hybrid is None:
            dp = _import(dict(dynamics.named_parameters()))
            dn = {
                k: _import(dict(getattr(dynamics, k).named_buffers()))
                for k in ops.NORM_EPS
            }
        else:
            dp, dn = hybrid.state["params"], hybrid.state["norms"]
        (loss, (features, r, d, cont, alive)), grads = self.rollout_grad(
            self.actor_state["params"],
            anorm,
            self.critic_state["params"],
            self.critic_norm,
            dp,
            dn,
            start,
            noise,
        )
        self.actor_state, gn = self.actor_step(
            self.actor_state, grads, *_rates(self.ao)
        )
        params = self.actor_state["params"]
        metrics = {
            "actor/objective": -loss,
            "actor/grad_norm": gn,
            "imagine/reward_mean": r.mean(),
            "imagine/done_mean": d.mean(),
            "imagine/alive_H": alive,
        }
        if self.average:

            def blend(old, new):
                return (
                    old + (1 - self.average.decay) * (new - old)
                    if self.average.updates
                    else new
                )

            self.ema = {k: blend(self.ema[k], v) for k, v in params.items()}
            self.ema_norm = {
                k: blend(self.ema_norm[k], v) if v.dtype == mx.float32 else v
                for k, v in anorm.items()
            }
        if fit:
            self.critic_norm, x, y = self.targets(
                self.critic_state["params"], self.critic_norm, features, r, d, cont
            )
            n = mbrl.critic_minibatches
            mb = y.size // n
            if not mb:
                raise ValueError(
                    "MLX critic_minibatches exceeds the number of critic samples"
                )
            if perms is None:
                perms = mx.argsort(
                    mx.random.uniform(shape=(mbrl.critic_epochs, y.size), key=perm_key),
                    axis=-1,
                )
            elif isinstance(perms, torch.Tensor):
                perms = mx.from_dlpack(perms)
            if perms.ndim == 2:
                perms = perms[:, : n * mb].reshape(mbrl.critic_epochs, n, mb)
            self.critic_state, loss = self.fit_critic(
                self.critic_state, self.critic_norm, x, y, perms, _rates(self.co)[1]
            )
            metrics.update({"critic/loss": loss, "critic/target_mean": y.mean()})
        mx.eval(
            self.actor_state,
            self.critic_state,
            self.critic_norm,
            metrics,
            (self.ema, self.ema_norm) if self.average else (),
        )
        _copy(dict(self.actor.named_parameters()), params)
        if self.average:
            _copy(dict(self.average.module.named_parameters()), self.ema)
            _copy(dict(self.average.module.obs_norm.named_buffers()), self.ema_norm)
            self.average.updates += 1
        self._published.record()
        return {k: torch.from_dlpack(v) for k, v in metrics.items()}

    @torch.no_grad()
    def export_optimizers(self):
        """Publish the critic and materialize both native optimizers for resume."""
        _copy(dict(self.critic.named_parameters()), self.critic_state["params"])
        _copy(dict(self.critic.obs_norm.named_buffers()), self.critic_norm)
        for state, model, opt in (
            (self.actor_state, self.actor, self.ao),
            (self.critic_state, self.critic, self.co),
        ):
            ops.export_moments(state, dict(model.named_parameters()), *_split(opt))
        self._published.record()
