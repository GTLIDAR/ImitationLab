#include "../isaaclab/task_model/mlx/g1_fk.metal"
kernel void fk(device float *out, device const float *input, device const float *offsets,
               device const int *topology, constant int &links, constant int &joints,
               constant uint &count, uint sample [[thread_position_in_grid]]) {
    fk_row(out, input, offsets, topology, links, joints, count, sample);
}

kernel void fk_backward(device float *grad, device float *adjoints, device const float *out,
                        device const float *input, device const float *offsets,
                        device const int *topology, constant int &links, constant int &joints,
                        constant uint &count, uint sample [[thread_position_in_grid]]) {
    fk_backward_row(grad, adjoints, out, input, offsets, topology, links, joints, count, sample);
}
