"""Runtime compatibility shims for MuJoCo Warp 4.1+."""

from __future__ import annotations

from math import ceil

MAX_QFRC_CONSTRAINT_BLOCK_DIM = 256


def _safe_qfrc_block_dim(
    solver_mod,
    sc: bool,
    det_atomics: bool,
    nworld: int,
    njmax: int,
    max_rownnz: int,
    device,
    wp,
) -> tuple[int, object]:
    """Bound block_dim using occupancy of the compiled kernel, not a 32-thread probe."""
    block_dim = 1
    if device.is_cuda:
        probe = solver_mod._update_constraint_init_qfrc_constraint_blocks(
            sc, 32, 1 if det_atomics else 0, det_atomics
        )
        block_size, _ = wp.get_suggested_block_size(probe, device)
        candidate = min(
            block_size,
            solver_mod.efc_threads_per_world(nworld, njmax, device, probe, num_waves=1),
            MAX_QFRC_CONSTRAINT_BLOCK_DIM,
        )
        block_dim = max(1, candidate)
        if block_dim >= 32:
            block_dim = (block_dim // 32) * 32

    while True:
        max_records = ceil(njmax / block_dim) * max_rownnz if det_atomics else 0
        kernel = solver_mod._update_constraint_init_qfrc_constraint_blocks(
            sc, block_dim, max_records, det_atomics
        )
        if not device.is_cuda or block_dim <= 32:
            return block_dim, kernel
        actual_max, _ = wp.get_suggested_block_size(kernel, device)
        if actual_max > 0 and block_dim <= actual_max:
            return block_dim, kernel
        if actual_max >= 32:
            next_block_dim = max(32, min(block_dim - 32, (actual_max // 32) * 32))
        else:
            next_block_dim = max(32, block_dim // 2)
        if next_block_dim >= block_dim:
            return block_dim, kernel
        block_dim = next_block_dim


def install_mjwarp_compat() -> bool:
    """Guard ``_update_qfrc_constraint_blocks`` against CUDA error 701 on Hopper.

    MuJoCo Warp 4.1.0 probes occupancy at ``block_dim=32`` and can then launch the
    tiled constraint-force kernel with a much larger ``block_dim`` when ``nworld``
    is small relative to the GPU SM count (for example 128 envs on H200).
    """
    try:
        import mujoco_warp._src.solver as solver_mod
        import warp as wp
    except ImportError:
        return False

    orig = getattr(solver_mod, "_update_qfrc_constraint_blocks", None)
    if orig is None:
        return False
    if getattr(orig, "_imitationlab_patched", False):
        return True

    def _patched_update_qfrc_constraint_blocks(m, d, ctx, changed):
        sc = solver_mod._sparse_compact(ctx)
        mj = ctx.compact_m_full if sc else m
        dj = ctx.compact_d_full if sc else d
        device = d.qacc.device
        det_atomics = bool(
            m.opt.deterministic & solver_mod.types.DeterminismType.ATOMICS
        )
        block_dim, kernel = _safe_qfrc_block_dim(
            solver_mod,
            sc,
            det_atomics,
            d.nworld,
            d.njmax,
            mj.max_efc_J_rownnz,
            device,
            wp,
        )
        wp.launch(
            kernel,
            dim=(d.nworld, block_dim),
            inputs=[
                dj.efc.jtdaj_adr,
                dj.efc.jtdaj_nrow,
                dj.efc.jtdaj_nblock,
                dj.efc.J_rownnz,
                dj.efc.J_rowadr,
                dj.efc.J_colind,
                dj.efc.J,
                d.efc.force,
                dj.dof_cdof,
                d.njmax,
                changed,
                ctx.done,
            ],
            outputs=[d.qfrc_constraint],
            block_dim=block_dim,
        )

    _patched_update_qfrc_constraint_blocks._imitationlab_patched = True  # type: ignore[attr-defined]
    solver_mod._update_qfrc_constraint_blocks = _patched_update_qfrc_constraint_blocks
    return True


__all__ = ["MAX_QFRC_CONSTRAINT_BLOCK_DIM", "install_mjwarp_compat"]
