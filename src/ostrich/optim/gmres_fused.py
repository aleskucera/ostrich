"""GMRES for the friction-model (ContactModelSolver) system in one kernel launch.

Same method as CapturableGMRES (one GMRES(m) cycle, x0 = 0, right Jacobi
preconditioning, classical Gram-Schmidt twice, Givens rotations, stop at
|r| <= max(tol |b|, atol)), but one thread block per world runs the whole
solve instead of ~10 launches per iteration:

- the rows with a non-zero mask are listed once (block scan). The rhs and
  the preconditioner are 0 on the other rows, so every Krylov vector and x
  are 0 there;
- the operator (scatter M⁻¹Jᵀ into the bodies, gather J· and the 3x3
  contact blocks G3/E3, as _cm_matvec_kernel) runs between block barriers;
- the j+1 Gram-Schmidt dot products are done 16 at a time with a
  warp-shuffle block reduction (native CUDA).

CUDA only. Every thread of the block must reach every reduction and
barrier, so all branches around them are block-uniform.
"""

import warp as wp
from ostrich.mechanics import compute_spatial_momentum

from .contact_models import _row_of

vec16 = wp.types.vector(length=16, dtype=wp.float32)

_SUM16 = """
    __shared__ float wp_bs16[32][16];
    const int ln = threadIdx.x & 31;
    const int wq = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;
    float v[16];
    for (int t = 0; t < 16; ++t) {
        float a = p.c[t];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
        v[t] = a;
    }
    __syncthreads();
    if (ln == 0) for (int t = 0; t < 16; ++t) wp_bs16[wq][t] = v[t];
    __syncthreads();
    wp::vec_t<16, float> out;
    for (int t = 0; t < 16; ++t) {
        float s = 0.0f;
        for (int k = 0; k < nw; ++k) s += wp_bs16[k][t];
        out.c[t] = s;
    }
    return out;
"""


@wp.func_native(_SUM16)
def _block_sum16(p: vec16) -> vec16:
    ...


@wp.func_native("__syncthreads();")
def _block_sync():
    ...


@wp.func
def _block_sum(s: float):
    v = vec16()
    v[0] = s
    return _block_sum16(v)[0]


@wp.func
def _jdot_s(J_values: wp.array(dtype=wp.spatial_vector, ndim=3),
            body_idx: wp.array(dtype=wp.int32, ndim=3),
            dyn: wp.array(dtype=wp.spatial_vector, ndim=2), w: int, c: int):
    r = float(0.0)
    b1 = body_idx[w, c, 0]
    b2 = body_idx[w, c, 1]
    if b1 >= 0:
        r += wp.dot(J_values[w, c, 0], dyn[w, b1])
    if b2 >= 0:
        r += wp.dot(J_values[w, c, 1], dyn[w, b2])
    return r


@wp.func
def _apply(
    w: int, lane: int, nt: int, n_act: int, n_b: int,
    rows: wp.array(dtype=wp.int32, ndim=2),
    src: wp.array(dtype=wp.float32, ndim=2),
    J_values: wp.array(dtype=wp.spatial_vector, ndim=3),
    body_idx: wp.array(dtype=wp.int32, ndim=3),
    mask: wp.array(dtype=wp.float32, ndim=2),
    C_values: wp.array(dtype=wp.float32, ndim=2),
    G3: wp.array(dtype=wp.mat33, ndim=2),
    E3: wp.array(dtype=wp.mat33, ndim=2),
    offset_n: int, offset_f: int, nk: int, dt: float, reg: float,
    inv_mass: wp.array(dtype=wp.float32, ndim=2),
    inv_inertia: wp.array(dtype=wp.mat33, ndim=2),
    dyn: wp.array(dtype=wp.spatial_vector, ndim=2),
    dst: wp.array(dtype=wp.float32, ndim=2),
):
    """dst = A src on the listed rows (as ContactModelSolver._matvec)."""
    _block_sync()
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
        c = rows[w, k]
        Ax = float(0.0)
        if mask[w, c] > 0.0:
            kk, li = _row_of(c, offset_n, offset_f, nk)
            if kk >= 0:
                tri = wp.vec3i(offset_n + kk, offset_f + 2 * kk, offset_f + 2 * kk + 1)
                G = G3[w, kk]
                E = E3[w, kk]
                for jj in range(3):
                    rj = tri[jj]
                    if mask[w, rj] > 0.0:
                        Ax += G[li, jj] * _jdot_s(J_values, body_idx, dyn, w, rj) + E[li, jj] * src[w, rj] / dt
                Ax += reg * src[w, c]
            else:
                Ax = _jdot_s(J_values, body_idx, dyn, w, c) + (C_values[w, c] + reg) * src[w, c]
        dst[w, c] = Ax
        k += nt


@wp.kernel
def _gmres_fused_kernel(
    b: wp.array(dtype=wp.float32, ndim=2),
    P_inv: wp.array(dtype=wp.float32, ndim=2),
    J_values: wp.array(dtype=wp.spatial_vector, ndim=3),
    body_idx: wp.array(dtype=wp.int32, ndim=3),
    mask: wp.array(dtype=wp.float32, ndim=2),
    C_values: wp.array(dtype=wp.float32, ndim=2),
    G3: wp.array(dtype=wp.mat33, ndim=2),
    E3: wp.array(dtype=wp.mat33, ndim=2),
    offset_n: int, offset_f: int, nk: int, dt: float, reg: float,
    inv_mass: wp.array(dtype=wp.float32, ndim=2),
    inv_inertia: wp.array(dtype=wp.mat33, ndim=2),
    n_c: int, n_b: int, m: int, tol: float, atol: float,
    # work
    rows: wp.array(dtype=wp.int32, ndim=2),
    V: wp.array(dtype=wp.float32, ndim=3),
    H: wp.array(dtype=wp.float32, ndim=3),
    g: wp.array(dtype=wp.float32, ndim=2),
    cs: wp.array(dtype=wp.float32, ndim=2),
    sn: wp.array(dtype=wp.float32, ndim=2),
    cg: wp.array(dtype=wp.float32, ndim=2),
    y: wp.array(dtype=wp.float32, ndim=2),
    zb: wp.array(dtype=wp.float32, ndim=2),
    wb: wp.array(dtype=wp.float32, ndim=2),
    dyn: wp.array(dtype=wp.spatial_vector, ndim=2),
    info: wp.array(dtype=wp.float32, ndim=2),
    # out
    x: wp.array(dtype=wp.float32, ndim=2),
):
    w, lane = wp.tid()
    nt = wp.block_dim()

    # Listed rows (mask != 0), in order; x = 0 on the others.
    chunk = (n_c + nt - 1) / nt
    lo = wp.min(lane * chunk, n_c)
    hi = wp.min(lo + chunk, n_c)
    cnt = int(0)
    for i in range(lo, hi):
        if mask[w, i] != 0.0:
            cnt += 1
    o = wp.tile_scan_exclusive(wp.tile(cnt))[lane]
    n_act = wp.tile_sum(wp.tile(cnt))[0]
    for i in range(lo, hi):
        if mask[w, i] != 0.0:
            rows[w, o] = i
            o += 1
        else:
            x[w, i] = 0.0
    e = lane
    while e < (m + 1) * m:
        H[w, e / m, e % m] = 0.0
        e += nt
    _block_sync()

    s = float(0.0)
    k = lane
    while k < n_act:
        bi = b[w, rows[w, k]]
        s += bi * bi
        k += nt
    beta = wp.sqrt(_block_sum(s))
    tl = wp.max(tol * beta, atol)
    if beta <= tl:
        k = lane
        while k < n_act:
            x[w, rows[w, k]] = 0.0
            k += nt
        return
    k = lane
    while k < n_act:
        i = rows[w, k]
        V[w, 0, i] = b[w, i] / beta
        k += nt
    if lane == 0:
        for t in range(m + 1):
            g[w, t] = 0.0
        g[w, 0] = beta

    kc = int(0)
    for j in range(m):
        # w = A P v_j
        k = lane
        while k < n_act:
            i = rows[w, k]
            zb[w, i] = P_inv[w, i] * V[w, j, i]
            k += nt
        _apply(w, lane, nt, n_act, n_b, rows, zb, J_values, body_idx, mask, C_values, G3, E3,
               offset_n, offset_f, nk, dt, reg, inv_mass, inv_inertia, dyn, wb)
        # classical Gram-Schmidt, twice: c = V^T w, w -= V c
        for _pass in range(2):
            base = int(0)
            while base <= j:
                part = vec16()
                k = lane
                while k < n_act:
                    i = rows[w, k]
                    wi = wb[w, i]
                    for t in range(16):
                        if base + t <= j:
                            part[t] = part[t] + V[w, base + t, i] * wi
                    k += nt
                tot = _block_sum16(part)
                if lane == 0:
                    for t in range(16):
                        if base + t <= j:
                            cg[w, base + t] = tot[t]
                            H[w, base + t, j] = H[w, base + t, j] + tot[t]
                base += 16
            _block_sync()  # cg visible
            k = lane
            while k < n_act:
                i = rows[w, k]
                acc = float(0.0)
                for t in range(j + 1):
                    acc += cg[w, t] * V[w, t, i]
                wb[w, i] = wb[w, i] - acc
                k += nt
        s = float(0.0)
        k = lane
        while k < n_act:
            wi = wb[w, rows[w, k]]
            s += wi * wi
            k += nt
        h_next = wp.sqrt(_block_sum(s))
        if lane == 0:
            for t in range(j):
                a = H[w, t, j]
                bb = H[w, t + 1, j]
                H[w, t, j] = cs[w, t] * a + sn[w, t] * bb
                H[w, t + 1, j] = -sn[w, t] * a + cs[w, t] * bb
            a = H[w, j, j]
            rr = wp.sqrt(a * a + h_next * h_next)
            c_ = float(1.0)
            s_ = float(0.0)
            if rr > 0.0:
                c_ = a / rr
                s_ = h_next / rr
            cs[w, j] = c_
            sn[w, j] = s_
            H[w, j, j] = rr
            H[w, j + 1, j] = 0.0
            g[w, j + 1] = -s_ * g[w, j]
            g[w, j] = c_ * g[w, j]
            done = float(0.0)
            if wp.abs(g[w, j + 1]) <= tl or h_next <= 1.0e-30:
                done = 1.0
            info[w, 0] = done
        _block_sync()  # info visible
        kc = j + 1
        if h_next > 1.0e-30:
            k = lane
            while k < n_act:
                i = rows[w, k]
                V[w, j + 1, i] = wb[w, i] / h_next
                k += nt
        if info[w, 0] != 0.0:
            break

    # y = H⁻¹ g (upper triangular, kc columns), x = P V y
    if lane == 0:
        for t in range(kc):
            ii = kc - 1 - t
            sv = g[w, ii]
            for l in range(ii + 1, kc):
                sv -= H[w, ii, l] * y[w, l]
            y[w, ii] = 0.0
            if H[w, ii, ii] != 0.0:
                y[w, ii] = sv / H[w, ii, ii]
    _block_sync()
    k = lane
    while k < n_act:
        i = rows[w, k]
        acc = float(0.0)
        for t in range(kc):
            acc += y[w, t] * V[w, t, i]
        x[w, i] = P_inv[w, i] * acc
        k += nt
    if lane == 0:
        info[w, 1] = float(kc)


class FusedContactGMRES:
    """One-launch GMRES for ContactModelSolver (any number of worlds)."""

    def __init__(self, n_w: int, n_c: int, n_b: int, m: int, device, block_dim: int = 256):
        self.n_w, self.n_c, self.n_b, self.m, self.device, self.block_dim = n_w, n_c, n_b, m, device, block_dim
        with wp.ScopedDevice(device):
            self.rows = wp.zeros((n_w, n_c), dtype=wp.int32)
            self.V = wp.zeros((n_w, m + 1, n_c), dtype=wp.float32)
            self.H = wp.zeros((n_w, m + 1, m), dtype=wp.float32)
            self.g = wp.zeros((n_w, m + 1), dtype=wp.float32)
            self.cs = wp.zeros((n_w, m), dtype=wp.float32)
            self.sn = wp.zeros((n_w, m), dtype=wp.float32)
            self.cg = wp.zeros((n_w, m + 1), dtype=wp.float32)
            self.y = wp.zeros((n_w, m), dtype=wp.float32)
            self.zb = wp.zeros((n_w, n_c), dtype=wp.float32)
            self.wb = wp.zeros((n_w, n_c), dtype=wp.float32)
            self.dyn = wp.zeros((n_w, n_b), dtype=wp.spatial_vector)
            # [done flag, columns used]
            self.info = wp.zeros((n_w, 2), dtype=wp.float32)

    def solve(self, cms, b, x, P_inv, tol: float, atol: float):
        """x = A⁻¹ b for ContactModelSolver cms's operator (G3/E3 filled by apply(linear=True))."""
        e = cms.e
        data, m_ = e.data, e.ostrich_model
        d = e.dims
        wp.launch_tiled(
            _gmres_fused_kernel, dim=[self.n_w],
            inputs=[b, P_inv, data.J_values.full, data.constr_body_idx.full, data.constr_active_mask.full,
                    data.C_values.full, cms.G3, cms.E3, d.offset_n, d.offset_f, d.contact_count, data.dt,
                    e.config.linear.regularization, m_.body_inv_mass, data.world_inv_inertia,
                    self.n_c, self.n_b, self.m, tol, atol,
                    self.rows, self.V, self.H, self.g, self.cs, self.sn, self.cg, self.y, self.zb, self.wb,
                    self.dyn, self.info],
            outputs=[x], block_dim=self.block_dim, device=self.device,
        )
