"""MLX dynamics and explicit imagined-rollout math for imitation-g1-v1."""

from __future__ import annotations

import mlx.core as mx

from imitationlab.envs.isaaclab.task_model.g1_math import (
    CONTROL_DT,
    GOAL_FRAME_DIM,
    REWARD_WEIGHTS,
    drift_weight,
    mirror_joint_map,
)
from imitationlab.envs.isaaclab.task_model.g1_task import INCREMENT_FLOOR

from ..g1_contact import CONTACT_WIDTH, CONTACT_Z, FEET, SLIP_SPEED
from .fk import MLXKinematics


def unpack(state):
    return (
        state[..., 0:3],
        state[..., 3:7],
        state[..., 7:10],
        state[..., 10:13],
        state[..., 13:42],
        state[..., 42:71],
    )


def quat_to_matrix(quat):
    quat = quat / mx.maximum(mx.linalg.norm(quat, axis=-1, keepdims=True), 1e-12)
    w, x, y, z = (quat[..., i] for i in range(4))
    rows = (
        (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
        (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
        (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
    )
    return mx.stack([mx.stack(row, axis=-1) for row in rows], axis=-2)


def rotate(rotation, vector):
    return (rotation * vector[..., None, :]).sum(-1)


def _mm3(a, b):
    return (a[..., :, :, None] * b[..., None, :, :]).sum(-2)


def transpose(rotation):
    return mx.swapaxes(rotation, -1, -2)


def heading(rotation):
    x, y = rotation[..., 0, 0], rotation[..., 1, 0]
    norm = mx.sqrt(x * x + y * y + 1e-9)
    c, s = x / norm, y / norm
    zero, one = mx.zeros_like(c), mx.ones_like(c)
    return mx.stack((c, -s, zero, s, c, zero, zero, zero, one), axis=-1).reshape(
        *c.shape, 3, 3
    )


def _quat_rotation_vector(quat):
    w, x, y, z = (quat[..., i : i + 1] for i in range(4))
    # At an exact half turn both signs have w=0. Match the reference log's
    # positive largest axis component, including x/y/z tie order.
    axis = mx.where(mx.abs(x) >= mx.abs(y), x, y)
    axis = mx.where(mx.abs(axis) >= mx.abs(z), axis, z)
    quat = mx.where((w < 0) | ((w == 0) & (axis < 0)), -quat, quat)
    xyz, w = quat[..., 1:], quat[..., :1]
    sine = mx.sqrt(mx.maximum((xyz * xyz).sum(-1, keepdims=True), 1e-16))
    angle = 2 * mx.arctan2(sine, w)
    scale = mx.where(sine < 1e-6, 2 / mx.maximum(w, 1e-6), angle / (sine + 1e-12))
    return xyz * scale


def quat_conj(quat):
    return mx.concatenate((quat[..., :1], -quat[..., 1:]), axis=-1)


def quat_mul(a, b):
    aw, ax, ay, az = (a[..., i] for i in range(4))
    bw, bx, by, bz = (b[..., i] for i in range(4))
    return mx.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    )


def quat_exp(rotvec):
    theta2 = (rotvec * rotvec).sum(-1, keepdims=True)
    theta = mx.sqrt(mx.maximum(theta2, 1e-12))
    small = theta2 < 1e-8
    w = mx.where(small, 1 - theta2 / 8, mx.cos(0.5 * theta))
    s = mx.where(small, 0.5 - theta2 / 48, mx.sin(0.5 * theta) / theta)
    return mx.concatenate((w, s * rotvec), axis=-1)


def normalize_context(context):
    return mx.concatenate(
        (
            (context[..., :1] - 0.75) / 0.45,
            context[..., 1:30] / 0.01,
            context[..., 30:33] / 0.05,
        ),
        axis=-1,
    )


def invariant_features(state):
    p, quat, v, w, q, qd = unpack(state)
    rotation = quat_to_matrix(quat)
    local = _mm3(transpose(heading(rotation)), rotation)
    return mx.concatenate(
        (
            p[..., 2:3],
            local[..., :, :2].reshape(*local.shape[:-2], 6),
            rotate(transpose(rotation), v),
            rotate(transpose(rotation), w),
            q,
            qd,
        ),
        axis=-1,
    )


def increment(state, next_state):
    p, quat, v, w, q, qd = unpack(state)
    pn, quatn, vn, wn, qn, qdn = unpack(next_state)
    rotation = quat_to_matrix(quat)
    rt = transpose(rotation)
    return mx.concatenate(
        (
            rotate(transpose(heading(rotation)), pn - p),
            _quat_rotation_vector(quat_mul(quat_conj(quat), quatn)),
            rotate(rt, vn - v),
            rotate(rt, wn - w),
            qn - q,
            qdn - qd,
        ),
        axis=-1,
    )


def integrate(state, residual):
    p, quat, v, w, q, qd = unpack(state)
    rotation = quat_to_matrix(quat)
    turned = quat_mul(quat, quat_exp(residual[..., 3:6]))
    turned = turned / mx.maximum(mx.linalg.norm(turned, axis=-1, keepdims=True), 1e-9)
    return mx.concatenate(
        (
            p + rotate(heading(rotation), residual[..., :3]),
            turned,
            v + rotate(rotation, residual[..., 6:9]),
            w + rotate(rotation, residual[..., 9:12]),
            q + residual[..., 12:41],
            qd + residual[..., 41:70],
        ),
        axis=-1,
    )


def _drift(state, v1, w1, qd1, weight):
    _, quat, v, w, _, qd = unpack(state)
    rotation = quat_to_matrix(quat)
    a, b = CONTROL_DT * (1 - weight), CONTROL_DT * weight
    return (
        rotate(transpose(heading(rotation)), a * v + b * v1),
        rotate(transpose(rotation), a * w + b * w1),
        a * qd + b * qd1,
    )


def _with_drift(values, gp, gth, gq, sign):
    return mx.concatenate(
        (
            values[..., :3] + sign * gp,
            values[..., 3:6] + sign * gth,
            values[..., 6:12],
            values[..., 12:41] + sign * gq,
            values[..., 41:70],
        ),
        axis=-1,
    )


class G1DynamicsMath:
    """What the MLX dynamics update needs from the G1 task (``mbrl.dynamics_structured``)."""

    state_dim, action_dim, context_dim, output_dim = 71, 29, 33, 70

    def __init__(self, weight: float | None = None):
        # The task's four physics substeps per control step unless given.
        self.weight = drift_weight(4) if weight is None else float(weight)
        self.increment_floor = mx.array(INCREMENT_FLOOR)
        perm, sign = mirror_joint_map()
        self._perm, self._sign = mx.array(perm), mx.array(sign)
        self._vector = mx.array([1.0, -1.0, 1.0])
        self._quat = mx.array([1.0, -1.0, 1.0, -1.0])
        self.input_dim = self.dynamics_input(
            mx.zeros((1, 71)) + mx.array([0.0] * 3 + [1.0] + [0.0] * 67),
            mx.zeros((1, 29)),
            mx.zeros((1, 33)),
        ).shape[-1]

    def dynamics_input(self, state, action, context):
        return mx.concatenate(
            (invariant_features(state), action, normalize_context(context)), axis=-1
        )

    increment = staticmethod(increment)

    def state_error(self, predicted, truth):
        return increment(truth, predicted)

    def structured_targets(self, state, next_state):
        _, _, v1, w1, _, qd1 = unpack(next_state)
        return _with_drift(
            increment(state, next_state), *_drift(state, v1, w1, qd1, self.weight), -1.0
        )

    def structured_integrate(self, state, output):
        _, quat, v, w, _, qd = unpack(state)
        rotation = quat_to_matrix(quat)
        v1 = v + rotate(rotation, output[..., 6:9])
        w1 = w + rotate(rotation, output[..., 9:12])
        qd1 = qd + output[..., 41:70]
        return integrate(
            state, _with_drift(output, *_drift(state, v1, w1, qd1, self.weight), 1.0)
        )

    def mirror_joints(self, x):
        return x[..., self._perm] * self._sign

    def mirror_state(self, state):
        p, quat, v, w, q, qd = unpack(state)
        return mx.concatenate(
            (
                p * self._vector,
                quat * self._quat,
                v * self._vector,
                -w * self._vector,
                self.mirror_joints(q),
                self.mirror_joints(qd),
            ),
            axis=-1,
        )

    def mirror_context(self, context):
        return mx.concatenate(
            (
                context[..., :1],
                self.mirror_joints(context[..., 1:30]),
                context[..., 30:33] * self._vector,
            ),
            axis=-1,
        )

    def mirror_window(self, window, n):
        """The window with its first ``n`` rows mirrored on every physical key."""
        out = dict(window)
        for key, mirror in (
            ("state", self.mirror_state),
            ("next_state", self.mirror_state),
            ("action", self.mirror_joints),
            ("context", self.mirror_context),
        ):
            x = window[key]
            out[key] = mx.concatenate((mirror(x[:n]), x[n:]), axis=0)
        return out


def _rot6d(rotation):
    return rotation[..., :, :2].reshape(*rotation.shape[:-2], 6)


def _rows(parts, index):
    """Gather bank rows from one tensor or a tuple of page-aligned shards."""
    if len(parts) == 1:
        return parts[0][index]
    result = parts[0][mx.minimum(index, parts[0].shape[0] - 1)]
    start = parts[0].shape[0]
    for part in parts[1:]:
        local = mx.clip(index - start, 0, part.shape[0] - 1)
        mask = (index >= start).reshape(*index.shape, *((1,) * (part.ndim - 1)))
        result = mx.where(mask, part[local], result)
        start += part.shape[0]
    return result


class G1MLXTask(G1DynamicsMath):
    """Explicit G1 task with immutable, shared bank views. Rebind before compiling when storage changes."""

    @classmethod
    def bind(cls, task, previous=None):
        import torch

        lib, mdp = task.library, task.mdp
        tensors = dict(
            state=lib.states,
            start=lib.start,
            length=lib.length,
            default_q=mdp.default_q,
            lo=mdp.soft_lo,
            hi=mdp.soft_hi,
            width=mdp.noise_width,
        )
        if lib.goal_table is not None:
            if lib.goal_table.shape[-1] != task.goal_frames * GOAL_FRAME_DIM:
                raise ValueError(
                    "The reference table has a different explicit goal width"
                )
            tensors["goal"] = lib.goal_table
        if lib.body_table is not None:
            tensors.update(zip(("bp", "br", "bv", "bw"), lib.body_table, strict=True))
        if task.contact_reward:
            tensors["contact"] = task._reference_contact
        if task._setpoint_columns is not None:
            tensors["scale"] = task._setpoint_scale

        parts = {key: tuple(getattr(t, "parts", (t,))) for key, t in tensors.items()}
        signature = {
            key: tuple((t.data_ptr(), t.shape, t.stride(), t.dtype) for t in ts)
            for key, ts in parts.items()
        }
        options = (
            mdp.reward_kernel_scale,
            mdp.reward_heading_velocity,
            task.contact_reward,
            task.sensor_noise,
            task._setpoint_columns,
            task._drift_weight,
        )
        if (
            previous is not None
            and previous.signature == signature
            and options == previous.options
        ):
            return previous
        ready = {} if previous is None else previous.views
        changed = {
            key: ts
            for key, ts in parts.items()
            if previous is None or signature[key] != previous.signature.get(key)
        }
        if any(t.device.type == "mps" for ts in changed.values() for t in ts):
            torch.mps.synchronize()
        views = {
            k: tuple(mx.from_dlpack(t.detach()) for t in changed[k])
            if k in changed
            else ready[k]
            for k in parts
        }
        obj = cls(task._drift_weight)
        obj.kin = previous.kin if previous is not None else MLXKinematics()
        obj.views, obj.signature, obj.options = views, signature, options
        (
            obj.kernel_scale,
            obj.turn_velocity,
            obj.contact_weight,
            obj.sensor_noise,
            obj.columns,
            _,
        ) = options
        obj.goal_frames = task.goal_frames
        obj.feet = mx.array([lib.body_names.index(name) for name in FEET])
        return obj

    def body_states(self, state):
        p, quat, v, w, q, qd = unpack(state)
        return self.kin(p, quat_to_matrix(quat), q, v, w, qd)

    def prepare_reference(self, rank, frame, horizon):
        """Bridge Torch replay cursors. Keep the cursor storage immutable until evaluation.

        A trainer which already fenced its complete replay batch can call the pure
        reference_window directly with its imported MLX cursors.
        """
        import torch

        if rank.device.type == "mps":
            torch.mps.synchronize()
        return self.reference_window(
            mx.from_dlpack(rank), mx.from_dlpack(frame), horizon
        )

    def reference_window(self, rank, frame, horizon):
        """Return (B,H+1,...) arrays indexed by physical bank rank and current frame."""
        frame = frame[:, None] + mx.arange(horizon + 1)
        start = self.views["start"][0][rank][:, None]
        length = self.views["length"][0][rank][:, None]
        current = mx.clip(frame, 0, length - 1)
        row = start + current
        state = _rows(self.views["state"], row)
        p, quat, _, _, q, _ = unpack(state)
        rot = quat_to_matrix(quat)
        ref = dict(pos=p, rot=rot, q=q, end=frame >= length - 1)
        names = ("bp", "br", "bv", "bw")
        if "bp" in self.views:
            ref.update({k: _rows(self.views[k], row) for k in names})
        else:
            ref.update(zip(names, self.body_states(state), strict=True))
        if "contact" in self.views:
            ref["contact"] = _rows(self.views["contact"], row)
        if "goal" in self.views:
            ref["goal"] = _rows(self.views["goal"], row)
        else:
            future = current[..., None] + mx.arange(1, self.goal_frames + 1)
            rows = start[..., None] + mx.minimum(future, length[..., None] - 1)
            fp, fquat, v, w, fq, qd = unpack(_rows(self.views["state"], rows))
            fr = quat_to_matrix(fquat)
            ht = transpose(heading(rot))[..., None, :, :]
            valid = (future < length[..., None])[..., None]
            ref["goal"] = mx.concatenate(
                (
                    rotate(ht, fp - p[..., None, :]),
                    _rot6d(_mm3(ht, fr)),
                    mx.where(valid, rotate(transpose(fr), v), 0),
                    mx.where(valid, rotate(transpose(fr), w), 0),
                    fq,
                    mx.where(valid, 0.1 * qd, 0),
                ),
                axis=-1,
            ).reshape(*frame.shape, self.goal_frames * GOAL_FRAME_DIM)
        return ref

    @staticmethod
    def clip_end(ref):
        return ref["end"]

    def proprio(self, state, action, context, ref, noise=None):
        """noise contains independent uniform draws in [-1,1] for this frame."""
        _, quat, _, w, q, qd = unpack(state)
        rot = quat_to_matrix(quat)
        obs = mx.concatenate(
            (
                q - self.views["default_q"][0] - context[..., 1:30],
                qd,
                rotate(transpose(rot), w),
                -rot[..., 2, :],
                action,
                _rot6d(_mm3(transpose(rot), ref["rot"])),
            ),
            axis=-1,
        )
        if self.sensor_noise:
            if noise is None:
                raise ValueError("sensor_noise requires explicit uniform draws")
            obs = obs + noise * self.views["width"][0]
        return obs

    @staticmethod
    def policy_obs(history, ref):
        return mx.concatenate((history.flatten(start_axis=-2), ref["goal"]), axis=-1)

    def reference_setpoint(self, obs):
        if self.columns is None:
            raise ValueError(
                "Bind the Torch task's reference setpoint before mlx_task()"
            )
        return (obs[..., self.columns] - self.views["default_q"][0]) / self.views[
            "scale"
        ][0]

    @staticmethod
    def _targets(pos, rot, ref):
        delta = heading(_mm3(rot, transpose(ref["rot"])))[..., None, :, :]
        origin = mx.concatenate((pos[..., :2], ref["pos"][..., 2:3]), axis=-1)
        target = origin[..., None, :] + rotate(
            delta, ref["bp"] - ref["pos"][..., None, :]
        )
        return target, delta

    def critic_obs(self, state, context, ref, body_pos):
        p, quat, _, _, q, _ = unpack(state)
        rot = quat_to_matrix(quat)
        target, _ = self._targets(p, rot, ref)
        ht = transpose(heading(rot))
        return mx.concatenate(
            (
                invariant_features(state),
                ref["q"] - q,
                rotate(ht[..., None, :, :], target - body_pos).flatten(start_axis=-2),
                rotate(ht, ref["pos"] - p),
                _rot6d(_mm3(transpose(rot), ref["rot"])),
                normalize_context(context),
                ref["goal"],
            ),
            axis=-1,
        )

    def reward(self, state, action, previous_action, ref, bodies):
        p, quat, _, _, q, _ = unpack(state)
        rot = quat_to_matrix(quat)
        target, delta = self._targets(p, rot, ref)
        bp, br, bv, bw = bodies
        lin, ang = ref["bv"], ref["bw"]
        if self.turn_velocity:
            lin, ang = rotate(delta, lin), rotate(delta, ang)

        def angle2(a, b):
            cos = ((a * b).sum(axis=(-1, -2)) - 1) * 0.5
            return mx.arccos(mx.clip(cos, -1 + 1e-6, 1 - 1e-6)) ** 2

        def kernel(error, width):
            return mx.exp(-error / (width * self.kernel_scale) ** 2)

        terms = dict(
            body_pos=kernel(((target - bp) ** 2).sum(-1).mean(-1), 0.3),
            body_ori=kernel(angle2(_mm3(delta, ref["br"]), br).mean(-1), 0.4),
            body_lin_vel=kernel(((lin - bv) ** 2).sum(-1).mean(-1), 1),
            body_ang_vel=kernel(((ang - bw) ** 2).sum(-1).mean(-1), 3.14),
            root_pos=kernel(((ref["pos"] - p) ** 2).sum(-1), 0.3),
            root_ori=kernel(angle2(ref["rot"], rot), 0.4),
            action_rate=((action - previous_action) ** 2).sum(-1),
            joint_limit=(
                mx.maximum(q - self.views["hi"][0], 0)
                + mx.maximum(self.views["lo"][0] - q, 0)
            ).sum(-1),
        )
        parts = {k: v * (REWARD_WEIGHTS[k] * CONTROL_DT) for k, v in terms.items()}
        if self.contact_weight:
            c = mx.sigmoid((CONTACT_Z - bp[..., self.feet, 2]) / CONTACT_WIDTH)
            slip = (bv[..., self.feet, :2] ** 2).sum(-1) / SLIP_SPEED**2
            flag = ref["contact"].astype(mx.float32)
            parts["contact"] = (
                self.contact_weight
                * CONTROL_DT
                * (1 - (c - flag) ** 2 + flag * mx.exp(-slip)).mean(-1)
            )
        return sum(parts.values()), parts

    @staticmethod
    def termination(state, ref, *, imagine_termination=True, termination_gradient=True):
        ez = mx.abs(ref["pos"][..., 2] - state[..., 2])
        er = mx.abs(ref["rot"][..., 2, 2] - quat_to_matrix(state[..., 3:7])[..., 2, 2])
        if not imagine_termination:
            return mx.zeros_like(ez)
        d = 1 - (1 - mx.sigmoid((ez - 0.25) / 0.02)) * (
            1 - mx.sigmoid((er - 0.8) / 0.04)
        )
        return d if termination_gradient else mx.stop_gradient(d)
