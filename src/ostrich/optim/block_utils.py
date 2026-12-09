"""Helpers for the one-launch solvers (pcr_fused, gmres_fused): one thread
block per world runs a whole linear solve.

Every thread of the block must reach every barrier and reduction, so the
branches around these calls must be block-uniform. CUDA only (the barrier is
a native __syncthreads).
"""

import warp as wp
from ostrich.mechanics import compute_spatial_momentum


@wp.func_native("__syncthreads();")
def block_sync():
    ...


@wp.func
def scatter_inv_mass_Jt(
    w: int,
    lane: int,
    nt: int,
    n_act: int,
    n_b: int,
    rows: wp.array(dtype=wp.int32, ndim=2),
    src: wp.array(dtype=wp.float32, ndim=2),
    J_values: wp.array(dtype=wp.spatial_vector, ndim=3),
    body_idx: wp.array(dtype=wp.int32, ndim=3),
    inv_mass: wp.array(dtype=wp.float32, ndim=2),
    inv_inertia: wp.array(dtype=wp.mat33, ndim=2),
    dyn: wp.array(dtype=wp.spatial_vector, ndim=2),
):
    """dyn[w] = M⁻¹ Jᵀ src over the listed rows. Ends with a barrier, so dyn
    is ready for the gather phase (J · dyn) when it returns."""
    block_sync()  # previous readers of dyn are done
    k = lane
    while k < n_b:
        dyn[w, k] = wp.spatial_vector()
        k += nt
    block_sync()
    k = lane
    while k < n_act:
        i = rows[w, k]
        xi = src[w, i]
        b1 = body_idx[w, i, 0]
        b2 = body_idx[w, i, 1]
        if b1 >= 0:
            wp.atomic_add(dyn, w, b1, compute_spatial_momentum(
                inv_mass[w, b1], inv_inertia[w, b1], xi * J_values[w, i, 0]))
        if b2 >= 0:
            wp.atomic_add(dyn, w, b2, compute_spatial_momentum(
                inv_mass[w, b2], inv_inertia[w, b2], xi * J_values[w, i, 1]))
        k += nt
    block_sync()


@wp.func
def jdot(
    J_values: wp.array(dtype=wp.spatial_vector, ndim=3),
    body_idx: wp.array(dtype=wp.int32, ndim=3),
    vec: wp.array(dtype=wp.spatial_vector, ndim=2),
    w: int,
    c: int,
):
    """Row c of J times the per-body vector vec (both of the row's bodies)."""
    r = float(0.0)
    b1 = body_idx[w, c, 0]
    b2 = body_idx[w, c, 1]
    if b1 >= 0:
        r += wp.dot(J_values[w, c, 0], vec[w, b1])
    if b2 >= 0:
        r += wp.dot(J_values[w, c, 1], vec[w, b2])
    return r
