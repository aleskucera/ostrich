"""Preconditioned conjugate residual in one kernel launch per solve.

PCRSolver runs each CR iteration as ~12 graph nodes (preconditioner,
three tiled dots, two vector updates, the two operator kernels, a memset,
a copy, the convergence check and the conditional node). The vectors are a
few thousand entries, so every node is launch-latency bound and a solve costs
node count x latency, whatever the problem size.

Here one thread block per world runs the whole solve. It first lists the
rows with a non-zero active mask (a block scan; contact slots past the
contact count are most of N_c), and every pass runs over that list. Vector
updates are strided over the block, the dot products are block reductions (tile_sum,
whose result every thread reads), and the two phases of the operator
(scatter M⁻¹Jᵀx into the bodies, gather J·) are separated by block
barriers. Same algorithm and stopping rule as PCRSolver (Jacobi
preconditioner, A = J M⁻¹ Jᵀ + C + reg I); each world stops at its own
convergence. CUDA only (the barrier is a native __syncthreads).
"""

import warp as wp
from ostrich.mechanics import compute_spatial_momentum

_FLT_MIN = wp.constant(wp.float32(1.1754944e-38))  # denormal guard, as in pcr_solver


@wp.func_native("__syncthreads();")
def _block_sync():
    ...


@wp.func
def _block_sum(s: float):
    return wp.tile_sum(wp.tile(s))[0]


@wp.func
def _matvec(
    w: int,
    lane: int,
    nt: int,
    n_act: int,
    n_b: int,
    rows: wp.array(dtype=wp.int32, ndim=2),
    src: wp.array(dtype=wp.float32, ndim=2),
    J_values: wp.array(dtype=wp.spatial_vector, ndim=3),
    body_idx: wp.array(dtype=wp.int32, ndim=3),
    mask: wp.array(dtype=wp.float32, ndim=2),
    C_values: wp.array(dtype=wp.float32, ndim=2),
    reg: float,
    inv_mass: wp.array(dtype=wp.float32, ndim=2),
    inv_inertia: wp.array(dtype=wp.mat33, ndim=2),
    dyn: wp.array(dtype=wp.spatial_vector, ndim=2),
    dst: wp.array(dtype=wp.float32, ndim=2),
):
    """dst = A src on the listed rows (mask != 0), as SystemOperator; rows
    with mask <= 0 get 0. Unlisted rows of dst are not touched (they are 0)."""
    _block_sync()  # previous readers of dyn are done
    k = lane
    while k < n_b:
        dyn[w, k] = wp.spatial_vector()
        k += nt
    _block_sync()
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
    _block_sync()
    k = lane
    while k < n_act:
        i = rows[w, k]
        v = float(0.0)
        if mask[w, i] > 0.0:
            b1 = body_idx[w, i, 0]
            b2 = body_idx[w, i, 1]
            if b1 >= 0:
                v += wp.dot(J_values[w, i, 0], dyn[w, b1])
            if b2 >= 0:
                v += wp.dot(J_values[w, i, 1], dyn[w, b2])
            v += (C_values[w, i] + reg) * src[w, i]
        dst[w, i] = v
        k += nt


@wp.kernel
def _pcr_fused_kernel(
    b: wp.array(dtype=wp.float32, ndim=2),
    J_values: wp.array(dtype=wp.spatial_vector, ndim=3),
    body_idx: wp.array(dtype=wp.int32, ndim=3),
    mask: wp.array(dtype=wp.float32, ndim=2),
    C_values: wp.array(dtype=wp.float32, ndim=2),
    reg: float,
    inv_mass: wp.array(dtype=wp.float32, ndim=2),
    inv_inertia: wp.array(dtype=wp.mat33, ndim=2),
    P_inv: wp.array(dtype=wp.float32, ndim=2),
    n_c: int,
    n_b: int,
    iters: int,
    tol_sq: float,
    atol_sq: float,
    log: int,
    # work vectors
    rows: wp.array(dtype=wp.int32, ndim=2),
    r: wp.array(dtype=wp.float32, ndim=2),
    z: wp.array(dtype=wp.float32, ndim=2),
    Az: wp.array(dtype=wp.float32, ndim=2),
    p: wp.array(dtype=wp.float32, ndim=2),
    Ap: wp.array(dtype=wp.float32, ndim=2),
    dyn: wp.array(dtype=wp.spatial_vector, ndim=2),
    # in/out
    x: wp.array(dtype=wp.float32, ndim=2),
    iter_count: wp.array(dtype=wp.int32),
    r_sq: wp.array(dtype=wp.float32),
    history: wp.array(dtype=wp.float32, ndim=2),
):
    w, lane = wp.tid()
    nt = wp.block_dim()

    # List the rows with mask != 0, in order (each thread a contiguous chunk,
    # offsets from a block scan). The other rows stay constant through the
    # solve: A row = 0, so r = b, z = p = Ap = Az = 0 and x is unchanged;
    # they enter only through their b² in |r|².
    chunk = (n_c + nt - 1) / nt
    lo = wp.min(lane * chunk, n_c)
    hi = wp.min(lo + chunk, n_c)
    cnt = int(0)
    for i in range(lo, hi):
        if mask[w, i] != 0.0:
            cnt += 1
    o = wp.tile_scan_exclusive(wp.tile(cnt))[lane]
    n_act = wp.tile_sum(wp.tile(cnt))[0]
    s_in = float(0.0)
    for i in range(lo, hi):
        if mask[w, i] != 0.0:
            rows[w, o] = i
            o += 1
        else:
            bi = b[w, i]
            s_in += bi * bi
            r[w, i] = bi
            z[w, i] = 0.0
            p[w, i] = 0.0
            Ap[w, i] = 0.0
            Az[w, i] = 0.0
    rr_in = _block_sum(s_in)  # includes a barrier: rows is complete

    # r = b - A x, z = P r, Az = A z, p = z, Ap = Az (listed rows).
    _matvec(w, lane, nt, n_act, n_b, rows, x, J_values, body_idx, mask, C_values, reg, inv_mass, inv_inertia,
            dyn, Az)
    sb = float(0.0)
    k = lane
    while k < n_act:
        i = rows[w, k]
        bi = b[w, i]
        sb += bi * bi
        ri = bi - Az[w, i]
        r[w, i] = ri
        zi = float(0.0)
        if mask[w, i] > 0.0:
            zi = P_inv[w, i] * ri
        z[w, i] = zi
        k += nt
    _matvec(w, lane, nt, n_act, n_b, rows, z, J_values, body_idx, mask, C_values, reg, inv_mass, inv_inertia,
            dyn, Az)
    s_zAz = float(0.0)
    s_rr = float(0.0)
    k = lane
    while k < n_act:
        i = rows[w, k]
        zi = z[w, i]
        azi = Az[w, i]
        p[w, i] = zi
        Ap[w, i] = azi
        s_zAz += zi * azi
        s_rr += r[w, i] * r[w, i]
        k += nt
    b_sq = _block_sum(sb) + rr_in
    zAz = _block_sum(s_zAz)
    rr = _block_sum(s_rr) + rr_in
    target = wp.max(atol_sq, tol_sq * b_sq)
    if log != 0 and lane == 0:
        history[0, w] = rr

    it = int(0)
    # At least one iteration, then stop once converged (as PCRSolver).
    while it < iters and (it == 0 or rr > target):
        # y = P Ap (recomputed where needed), alpha = zAz / (y . Ap)
        s_yAp = float(0.0)
        k = lane
        while k < n_act:
            i = rows[w, k]
            if mask[w, i] > 0.0:
                api = Ap[w, i]
                s_yAp += P_inv[w, i] * api * api
            k += nt
        yAp = _block_sum(s_yAp)
        alpha = float(0.0)
        if yAp > _FLT_MIN:
            alpha = zAz / yAp
        # x += alpha p, r -= alpha Ap, z -= alpha y
        s_rr = float(0.0)
        k = lane
        while k < n_act:
            i = rows[w, k]
            api = Ap[w, i]
            yi = float(0.0)
            if mask[w, i] > 0.0:
                yi = P_inv[w, i] * api
            x[w, i] = x[w, i] + alpha * p[w, i]
            ri = r[w, i] - alpha * api
            r[w, i] = ri
            z[w, i] = z[w, i] - alpha * yi
            s_rr += ri * ri
            k += nt
        _matvec(w, lane, nt, n_act, n_b, rows, z, J_values, body_idx, mask, C_values, reg, inv_mass,
                inv_inertia, dyn, Az)
        s_zAz = float(0.0)
        k = lane
        while k < n_act:
            i = rows[w, k]
            s_zAz += z[w, i] * Az[w, i]
            k += nt
        zAz_old = zAz
        zAz = _block_sum(s_zAz)
        rr = _block_sum(s_rr) + rr_in
        beta = float(0.0)
        if zAz_old > _FLT_MIN:
            beta = zAz / zAz_old
        k = lane
        while k < n_act:
            i = rows[w, k]
            p[w, i] = z[w, i] + beta * p[w, i]
            Ap[w, i] = Az[w, i] + beta * Ap[w, i]
            k += nt
        it += 1
        if log != 0 and lane == 0:
            history[it, w] = rr

    if lane == 0:
        r_sq[w] = rr
        wp.atomic_max(iter_count, 0, it)


class FusedPCRSolver:
    """Drop-in for PCRSolver (same solve() signature and result buffers) with
    the SystemOperator and a JacobiPreconditioner."""

    def __init__(self, max_iters: int, batch_dim: int, vec_dim: int, n_bodies: int, device: wp.Device,
                 block_dim: int = 512):
        if not wp.get_device(device).is_cuda:
            raise ValueError("linear.solver='pcr_fused' needs a CUDA device")
        self.max_iters, self.batch_dim, self.vec_dim, self.device = max_iters, batch_dim, vec_dim, device
        self.block_dim = block_dim
        shape = (batch_dim, vec_dim)
        with wp.ScopedDevice(device):
            self.rows = wp.zeros(shape, dtype=wp.int32)
            self.r = wp.zeros(shape, dtype=wp.float32)
            self.z = wp.zeros(shape, dtype=wp.float32)
            self.Az = wp.zeros(shape, dtype=wp.float32)
            self.p = wp.zeros(shape, dtype=wp.float32)
            self.Ap = wp.zeros(shape, dtype=wp.float32)
            self.dyn = wp.zeros((batch_dim, n_bodies), dtype=wp.spatial_vector)
            self.r_sq = wp.zeros((batch_dim,), dtype=wp.float32)
            self.iter_count = wp.zeros((1,), dtype=wp.int32)
            self.history_r_sq = wp.zeros((max_iters + 1, batch_dim), dtype=wp.float32)

    def solve(self, A, b, x, preconditioner, iters, tol=1e-5, atol=1e-5, log=False):
        assert x.shape == (self.batch_dim, self.vec_dim)
        assert b.shape == (self.batch_dim, self.vec_dim)
        assert iters <= self.max_iters
        d = A.data
        tol_sq = float(tol**2) if tol >= 0 else -1.0
        atol_sq = float(atol**2) if atol >= 0 else -1.0
        self.iter_count.zero_()
        if log:
            self.history_r_sq.zero_()
        wp.launch_tiled(
            _pcr_fused_kernel, dim=[self.batch_dim],
            inputs=[b, d.J_values, d.constraint_body_idx, d.constraint_active_mask, d.C_values,
                    A.regularization, d.body_inv_mass, d.world_inv_inertia, preconditioner._P_inv_diag,
                    self.vec_dim, d.N_b, iters, tol_sq, atol_sq, int(log),
                    self.rows, self.r, self.z, self.Az, self.p, self.Ap, self.dyn],
            outputs=[x, self.iter_count, self.r_sq, self.history_r_sq],
            block_dim=self.block_dim, device=self.device,
        )
