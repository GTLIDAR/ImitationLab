"""G1 sole features, same 71 -> 20 map as G1TrackingTask._foot_support.

One thread per leg. A joint coordinate is read once, a shared root coordinate
once per leg. Each shared root gradient has exactly two atomic contributions
to a zeroed buffer so their order cannot affect the sum.
"""

import torch
import warp as wp

from imitationlab.envs.isaaclab.task_model.g1_kinematics import G1Kinematics
from imitationlab.envs.isaaclab.task_model.g1_math import CONTROL_DT
from imitationlab.envs.isaaclab.task_model.g1_contact import FEET


def _chain(fk, link):
    i = fk.link_index(link)
    indices = []
    while i:
        indices.append(i - 1)
        i = fk._parent_index[i - 1]
    return tuple(reversed(indices))


# Specialize to the registered G1 asset only. No independent robot constants.
_fk = G1Kinematics()
_legs = tuple(_chain(_fk, link) for link in FEET)
assert all(len(leg) == 6 for leg in _legs)
_offsets = tuple(wp.vec3(*p) for p in _fk.origin_pos.tolist())
_rotations = tuple(wp.mat33(*r) for r in _fk.origin_rot.flatten(1).tolist())
for left, right in zip(*_legs, strict=True):
    assert _fk._qpos_index[right] == _fk._qpos_index[left] + 1
    assert _fk._axis_slot[right] == _fk._axis_slot[left] >= 0
    assert torch.equal(_fk.origin_rot[right], _fk.origin_rot[left])
_half_dt = CONTROL_DT * 0.5


@wp.func
def _root(s: wp.array2d(dtype=float), i: int):
    w0, x0, y0, z0 = s[i, 3], s[i, 4], s[i, 5], s[i, 6]
    n = wp.max(wp.sqrt(w0 * w0 + x0 * x0 + y0 * y0 + z0 * z0), 1.0e-12)
    w, x, y, z = w0 / n, x0 / n, y0 / n, z0 / n
    return wp.mat33(
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - w * z),
        2.0 * (x * z + w * y),
        2.0 * (x * y + w * z),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - w * x),
        2.0 * (x * z - w * y),
        2.0 * (y * z + w * x),
        1.0 - 2.0 * (y * y + x * x),
    )


@wp.func
def _sigmoid(x: float):
    return 1.0 / (1.0 + wp.exp(-x))


@wp.func_grad(_sigmoid)
def _sigmoid_backward(x: float, g: float):
    # Use the same saturated gradient as torch.sigmoid, including exp overflow.
    y = _sigmoid(x)
    wp.adjoint[x] += g * y * (1.0 - y)


@wp.func
def _peak(c: wp.vec4):
    return wp.max(c)


@wp.func_grad(_peak)
def _peak_backward(c: wp.vec4, g: float):
    # torch.amax distributes the derivative equally across tied corners.
    mask = wp.vec4()
    for j in range(4):
        mask[j] = float(c[j] == wp.max(c))
    wp.adjoint[c] += mask * (g / wp.dot(mask, mask))


@wp.kernel(enable_backward=True)
def _feet(
    s: wp.array2d(dtype=float),
    sole: wp.array(dtype=wp.vec3),
    out: wp.array2d(dtype=float),
):
    side, i = wp.tid()
    root = _root(s, i)
    p = wp.vec3(s[i, 0], s[i, 1], s[i, 2])
    r = root
    v = wp.vec3(s[i, 7], s[i, 8], s[i, 9])
    w = wp.vec3(s[i, 10], s[i, 11], s[i, 12])
    for j in range(6):
        k = wp.static(_legs[0][j])
        q = wp.static(_fk._qpos_index[k]) + side
        a = wp.static(_fk._axis_slot[k])
        nxt = p + r * wp.where(
            side == 0, wp.static(_offsets[k]), wp.static(_offsets[_legs[1][j]])
        )
        v = v + wp.cross(w, nxt - p)
        p = nxt
        if wp.static(_fk._origin_rotated[k]):
            r = r * wp.static(_rotations[k])
        w = w + wp.vec3(r[0, a], r[1, a], r[2, a]) * s[i, 42 + q]
        angle = s[i, 13 + q]
        c, b = wp.cos(angle), wp.sin(angle)
        if wp.static(a == 0):
            r = r * wp.mat33(1.0, 0.0, 0.0, 0.0, c, -b, 0.0, b, c)
        elif wp.static(a == 1):
            r = r * wp.mat33(c, 0.0, b, 0.0, 1.0, 0.0, -b, 0.0, c)
        else:
            r = r * wp.mat33(c, -b, 0.0, b, c, 0.0, 0.0, 0.0, 1.0)
    contact = wp.vec4()
    slip = wp.vec3()
    for corner in range(4):
        arm = r * sole[corner]
        vel = v + wp.cross(w, arm)
        z = p[2] + arm[2] - 0.005 + wp.static(_half_dt) * vel[2]
        prob = _sigmoid((0.003 - z) * 180.0)
        contact[corner] = prob
        slip = slip + wp.transpose(r) * vel
        out[i, 10 * side + corner] = wp.tanh(z / 0.012)
        out[i, 10 * side + corner + 4] = prob * vel[2]
    peak = _peak(contact)
    out[i, 10 * side + 8] = wp.tanh(0.25 * slip[0] * peak)
    out[i, 10 * side + 9] = wp.tanh(0.25 * slip[1] * peak)


def _launch(x, sole, y, *, adjoint=False, dx=None, dy=None):
    device = wp.device_from_torch(x.device)
    stream = None
    if x.is_cuda:
        # Reuse a Warp-owned active capture. Wrapping it anew can unregister it.
        stream = wp.get_stream(device)
        current = torch.cuda.current_stream(x.device)
        if current.cuda_stream != stream.cuda_stream:
            stream = wp.stream_from_torch(current)

    def wrap(z, dtype=wp.float32):
        return wp.from_torch(z, dtype=dtype, requires_grad=False)

    wp.launch(
        _feet,
        dim=(2, x.shape[0]),
        block_dim=32,
        inputs=[wrap(x), wrap(sole, wp.vec3)],
        outputs=[wrap(y)],
        adjoint=adjoint,
        adj_inputs=[wrap(dx), None] if adjoint else [],
        adj_outputs=[wrap(dy)] if adjoint else [],
        device=device,
        stream=stream,
        record_tape=False,
    )


def _validate_inputs(x: torch.Tensor, sole: torch.Tensor) -> None:
    if (
        x.ndim != 2
        or x.shape[1] != 71
        or sole.shape != (4, 3)
        or sole.device != x.device
        or x.dtype != torch.float32
        or sole.dtype != torch.float32
        or sole.requires_grad
    ):
        raise ValueError("Expected state (B,71) and four sole points on one device")


@torch.library.custom_op("imitationlab::g1_feet", mutates_args=())
def _forward(x: torch.Tensor, sole: torch.Tensor) -> torch.Tensor:
    _validate_inputs(x, sole)
    y = x.new_empty((x.shape[0], 20))
    if x.shape[0]:
        _launch(x, sole.contiguous(), y)
    return y


@_forward.register_fake
def _fake(x, sole):
    return x.new_empty((x.shape[0], 20))


@torch.library.custom_op("imitationlab::g1_feet_vjp", mutates_args=())
def _vjp(
    x: torch.Tensor, sole: torch.Tensor, y: torch.Tensor, dy: torch.Tensor
) -> torch.Tensor:
    _validate_inputs(x, sole)
    for t in (y, dy):
        if t.shape != (x.shape[0], 20) or t.device != x.device or t.dtype != x.dtype:
            raise ValueError(
                "Expected FP32 sole output and cotangent (B,20) on state device"
            )
    dx = torch.zeros_like(x, memory_format=torch.contiguous_format)
    if x.shape[0]:
        _launch(x, sole.contiguous(), y, adjoint=True, dx=dx, dy=dy)
    return dx


@_vjp.register_fake
def _fake_grad(x, sole, y, dy):
    return x.new_empty(x.shape)


def _save(ctx, inputs, output):
    ctx.save_for_backward(*inputs, output)


def _backward(ctx, dy):
    return _vjp(*ctx.saved_tensors, dy), None


_forward.register_autograd(_backward, setup_context=_save)


def prepare(kin: G1Kinematics):
    """Ensure the compiled leg geometry belongs to this task before graph capture."""
    if kin._joints != _fk._joints or kin._qpos_index != _fk._qpos_index:
        raise ValueError("G1 leg topology or joint ordering differs")
    wp.init()
    return _forward
