#include <metal_stdlib>
using namespace metal;

// One thread owns a pose and its entire tree. Rows are packed, including
// 3x3 rotations in PyTorch row-major order, without SIMD alignment padding.
inline float3 read_vec(device const float *p) { return float3(p[0], p[1], p[2]); }
inline float3x3 read_mat(device const float *p) {
    return transpose(float3x3(read_vec(p), read_vec(p + 3), read_vec(p + 6)));
}
inline void put(device float *p, float3 v) {
    p[0] = v.x;
    p[1] = v.y;
    p[2] = v.z;
}
inline void put(device float *p, float3x3 m) {
    m = transpose(m);
    put(p, m[0]);
    put(p + 3, m[1]);
    put(p + 6, m[2]);
}
inline float3x3 outer3(float3 a, float3 b) { return float3x3(a * b.x, a * b.y, a * b.z); }
inline float3x3 skew3(float3 a) {
    return float3x3(float3(0, a.z, -a.y), float3(-a.z, 0, a.x), float3(a.y, -a.x, 0));
}
inline float3x3 rotation(float3 a, float q) {
    float3x3 k = skew3(a);
    return float3x3(1.0f) + sin(q) * k + (1.0f - cos(q)) * (k * k);
}

// Input packs pelvis position, rotation, linear and angular velocity,
// followed by joint positions and velocities. Each output row packs a link
// in that same 18-value pose/twist layout.
inline void fk_row(device float *out, device const float *input, device const float *offsets,
               device const int *topology, int links, int joints,
               uint count, uint sample) {
    if (sample >= count) return;
    input += size_t(sample) * (18 + 2 * joints);
    out += size_t(sample) * links * 18;
    for (int c = 0; c < 18; ++c)
        out[c] = input[c];
    for (int j = 1; j < links; ++j) {
        int parent = topology[2 * j - 2], coord = topology[2 * j - 1];
        device const float *spec = offsets + (j - 1) * 15;
        device const float *src = out + parent * 18;
        device float *dst = out + j * 18;
        float3x3 R = read_mat(src + 3), base = R * read_mat(spec + 3);
        float3 r = R * read_vec(spec), omega = read_vec(src + 15), axis = read_vec(spec + 12);
        put(dst, read_vec(src) + r);
        put(dst + 12, read_vec(src + 12) + cross(omega, r));
        if (coord >= 0) {
            put(dst + 3, base * rotation(axis, input[18 + coord]));
            omega += (base * axis) * input[18 + joints + coord];
        } else
            put(dst + 3, base);
        put(dst + 15, omega);
    }
}

// Reverse the tree. A child's position and velocity both depend on its
// parent's rotating lever arm. The velocity also receives its joint twist.
inline void fk_backward_row(device float *grad, device float *adjoints, device const float *out,
                        device const float *input, device const float *offsets,
                        device const int *topology, int links, int joints,
                        uint count, uint sample) {
    if (sample >= count) return;
    int width = 18 + 2 * joints;
    grad += size_t(sample) * width;
    input += size_t(sample) * width;
    adjoints += size_t(sample) * links * 18;
    out += size_t(sample) * links * 18;
    for (int j = links - 1; j > 0; --j) {
        int parent = topology[2 * j - 2], coord = topology[2 * j - 1];
        device const float *spec = offsets + (j - 1) * 15;
        device const float *src = out + parent * 18;
        device const float *child = adjoints + j * 18;
        device float *dest = adjoints + parent * 18;
        float3 d = read_vec(spec), gp = read_vec(child), gv = read_vec(child + 12),
               gw = read_vec(child + 15);
        float3x3 R = read_mat(src + 3), local = read_mat(spec + 3), gR = read_mat(child + 3);
        float3 r = R * d;
        put(dest, read_vec(dest) + gp);
        put(dest + 12, read_vec(dest + 12) + gv);
        put(dest + 15, read_vec(dest + 15) + gw + cross(r, gv));
        float3x3 parentGrad = outer3(gp + cross(gv, read_vec(src + 15)), d);
        if (coord >= 0) {
            float3 a = read_vec(spec + 12), axis = local * a;
            parentGrad += outer3(gw, axis * input[18 + joints + coord]);
            float3x3 tangent = read_mat(out + j * 18 + 3) * skew3(a);
            grad[18 + coord] =
                dot(gR[0], tangent[0]) + dot(gR[1], tangent[1]) + dot(gR[2], tangent[2]);
            grad[18 + joints + coord] = dot(gw, R * axis);
            local = local * rotation(a, input[18 + coord]);
        }
        put(dest + 3, read_mat(dest + 3) + parentGrad + gR * transpose(local));
    }
    for (int c = 0; c < 18; ++c)
        grad[c] = adjoints[c];
}
