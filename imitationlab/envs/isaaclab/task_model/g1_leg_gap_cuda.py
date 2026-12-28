"""Sparse, capture-safe G1 frame-zero projection on the current Torch stream."""

import torch
import warp as wp


@wp.struct
class _Parameters:
    leg: wp.array[wp.int64]
    lower: wp.array[float]
    upper: wp.array[float]
    offset: wp.array[float]
    span: wp.array[float]
    forward: wp.array[float]
    backward: wp.array[float]
    bias: wp.array[float]
    output: wp.array[float]
    gap: float
    target: float
    steps: int
    max_step: float


# One block per world, one thread per hidden unit. All exits are block-uniform.
# Store both matrix orientations so adjacent lanes read adjacent weights.
_PROJECT = r"""
constexpr int H = 384;
const int i = threadIdx.x;
if (i == 0) wp::index(moved, row) = false;
if (!wp::index(mask, row) || wp::index(start, row) != 0.f) return;

__shared__ float y[12], s[12], c[12], h[H], partial[12], value;
if (i < 12) y[i] = wp::index(q, row, static_cast<int>(p.leg[i]));
__syncthreads();

for (int step = 0; step < p.steps; ++step) {
    if (i < 12) {
        h[i] = (y[i] - p.offset[i]) / p.span[i] * 2.f - 1.f;
        h[i+12] = s[i] = sinf(y[i]);
        h[i+24] = c[i] = cosf(y[i]);
    }
    __syncthreads();
    float derivative[3];
    const float* w = p.forward.data;
    #pragma unroll
    for (int layer = 0; layer < 3; ++layer) {
        const int n = layer == 0 ? 36 : H;
        float z = p.bias[layer*H+i];
        #pragma unroll 8
        for (int j = 0; j < n; ++j) z += h[j] * w[j*H+i];
        w += n*H;
        const float sigmoid = 1.f / (1.f + expf(-z));
        derivative[layer] = sigmoid * (1.f + z * (1.f - sigmoid));
        __syncthreads();
        h[i] = z * sigmoid;
        __syncthreads();
    }

    float sum = h[i] * p.output[i];
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffff, sum, d);
    if (i % 32 == 0) partial[i/32] = sum;
    __syncthreads();
    if (i == 0) {
        float g = p.bias[3*H];
        for (int j = 0; j < 12; ++j) g += partial[j];
        value = g * 0.05f;
    }
    __syncthreads();
    if (step == 0 && !(value < p.gap)) return;
    // With clamped joints, a zero update is a fixed point.
    const float need = p.target - value;
    if (need <= 0.f) break;

    float grad = p.output[i];
    w = p.backward.data;
    #pragma unroll
    for (int layer = 2; layer >= 0; --layer) {
        const int n = layer == 0 ? 36 : H;
        __syncthreads();
        h[i] = grad * derivative[layer];
        __syncthreads();
        grad = 0.f;
        if (i < n) {
            #pragma unroll 8
            for (int j = 0; j < H; ++j) grad += h[j] * w[j*n+i];
        }
        w += H*n;
    }
    __syncthreads();
    if (i < 36) h[i] = grad;
    __syncthreads();
    if (i < 12) {
        grad = 0.05f * (h[i]*2.f/p.span[i] + h[i+12]*c[i] - h[i+24]*s[i]);
        partial[i] = grad * grad;
    }
    __syncthreads();
    if (i < 12) {
        float norm2 = 0.f;
        for (int j = 0; j < 12; ++j) norm2 += partial[j];
        norm2 = fmaxf(norm2, 1.e-6f);
        const float scale = fminf(need / norm2, p.max_step * rsqrtf(norm2));
        const float next = y[i] + scale * grad;
        y[i] = fminf(fmaxf(next, p.lower[i]), p.upper[i]);
    }
    __syncthreads();
}
if (i < 12) wp::index(q, row, static_cast<int>(p.leg[i])) = y[i];
if (i == 0) wp::index(moved, row) = true;
"""


@wp.func_native(_PROJECT)
def _project(
    row: int,
    q: wp.array2d[float],
    mask: wp.array[bool],
    start: wp.array[float],
    moved: wp.array[bool],
    p: _Parameters,
): ...


@wp.kernel(enable_backward=False)
def _separate(
    q: wp.array2d[float],
    mask: wp.array[bool],
    start: wp.array[float],
    moved: wp.array[bool],
    p: _Parameters,
):
    row, lane = wp.tid()
    _project(row, q, mask, start, moved, p)


@torch.no_grad()
def prepare_separator(separator):
    """Freeze the fitted network once. Keep the returned callable alive through replay."""
    device = separator.leg_idx.device
    if device.type != "cuda":
        raise ValueError("The sparse G1 leg separator requires CUDA")
    wp.load_module(module=__name__, device=str(device), block_dim=384)
    net = separator.net
    layers = list(net.net[::2])
    if [tuple(m.weight.shape) for m in layers] != [
        (384, 36),
        (384, 384),
        (384, 384),
        (1, 384),
    ]:
        raise ValueError("Expected the 384-wide G1 leg gap network")
    p = _Parameters()
    p.leg = wp.from_torch(separator.leg_idx)
    p.lower = wp.from_torch(separator.lo)
    p.upper = wp.from_torch(separator.hi)
    p.offset = wp.from_torch(net.lo)
    p.span = wp.from_torch(net.span)
    p.forward = wp.from_torch(torch.cat([m.weight.T.flatten() for m in layers[:-1]]))
    p.backward = wp.from_torch(torch.cat([m.weight.flatten() for m in layers[-2::-1]]))
    p.bias = wp.from_torch(torch.cat([m.bias for m in layers]))
    p.output = wp.from_torch(layers[-1].weight.flatten())
    p.gap = separator.gap
    p.steps = separator.steps
    p.max_step = separator.max_step
    p.target = separator.target_gap

    def apply(q: torch.Tensor, mask: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
        moved = torch.empty_like(mask)
        # Newton already owns the active Warp stream while capturing the step.
        # Rewrapping its CUDA handle can unregister that capture on destruction.
        stream = wp.get_stream(str(device))
        current = torch.cuda.current_stream(device)
        if current.cuda_stream != stream.cuda_stream:
            stream = wp.stream_from_torch(current)
        wp.launch(
            _separate,
            dim=(len(q), 384),
            block_dim=384,
            inputs=[wp.from_torch(t) for t in (q, mask, start, moved)] + [p],
            stream=stream,
        )
        return moved

    return apply
