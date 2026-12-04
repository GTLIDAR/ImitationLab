"""Differentiable link-origin poses and twists on MLX's Metal stream."""

from pathlib import Path

import mlx.core as mx

from ..g1_kinematics import G1_TRACKED_BODY_NAMES, G1Kinematics


class MLXKinematics:
    def __init__(self):
        kin = G1Kinematics()
        offsets = mx.concatenate(
            [
                mx.array(x.numpy())
                for x in (kin.origin_pos, kin.origin_rot.flatten(1), kin.axes)
            ],
            axis=-1,
        )
        topology = mx.array(
            list(zip(kin._parent_index, kin._qpos_index, strict=True)), mx.int32
        )
        links, joints = len(kin._parent_index) + 1, len(kin.joint_names)
        self.tracked = mx.array(
            [kin.link_index(name) for name in G1_TRACKED_BODY_NAMES]
        )
        header = Path(__file__).with_name("g1_fk.metal").read_text()
        fwd = mx.fast.metal_kernel(
            name="g1_fk",
            input_names=["rows", "offsets", "topology"],
            output_names=["out"],
            header=header,
            source="""
            fk_row(out, rows, offsets, topology, L, J, rows_shape[0], thread_position_in_grid.x);
            """,
        )
        reverse = mx.fast.metal_kernel(
            name="g1_fk_vjp",
            input_names=["rows", "offsets", "topology", "tree", "dy"],
            output_names=["grad", "adj"],
            header=header,
            source="""
            uint sample = thread_position_in_grid.x;
            if (sample >= uint(rows_shape[0])) return;
            size_t base = size_t(sample) * L * 18;
            for (int i = 0; i < L * 18; ++i) adj[base+i] = dy[base+i];
            fk_backward_row(grad, adj, tree, rows, offsets, topology, L, J, rows_shape[0], sample);
            """,
        )

        def dispatch(kernel, inputs, shapes):
            return kernel(
                inputs=inputs,
                template=[("L", links), ("J", joints)],
                grid=(inputs[0].shape[0], 1, 1),
                threadgroup=(64, 1, 1),
                output_shapes=shapes,
                output_dtypes=[mx.float32] * len(shapes),
            )

        @mx.custom_function
        def fk(rows):
            return dispatch(
                fwd, [rows, offsets, topology], [(rows.shape[0], links, 18)]
            )[0]

        @fk.vjp
        def pullback(rows, dy, tree):
            return dispatch(
                reverse, [rows, offsets, topology, tree, dy], [rows.shape, tree.shape]
            )[0]

        self._fk = fk

    def __call__(self, pos, rot, joints, vel, omega, rates):
        lead = pos.shape[:-1]
        rows = mx.concatenate(
            (pos, rot.reshape(*lead, 9), vel, omega, joints, rates), axis=-1
        )
        rows = mx.contiguous(rows.astype(mx.float32).reshape(-1, rows.shape[-1]))
        if rows.shape[0]:
            selected = self._fk(rows)[:, self.tracked, :].reshape(
                *lead, self.tracked.size, 18
            )
        else:
            selected = mx.zeros((*lead, self.tracked.size, 18))
        return (
            selected[..., :3],
            selected[..., 3:12].reshape(*lead, self.tracked.size, 3, 3),
            selected[..., 12:15],
            selected[..., 15:18],
        )
