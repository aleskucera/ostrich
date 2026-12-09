"""GMRES for the fbsoc system (optim/fbsoc.py) in one kernel launch.

Same method as CapturableGMRES (one GMRES(m) cycle, x0 = 0, right Jacobi
preconditioning, classical Gram-Schmidt twice, Givens rotations, stop at
|r| <= max(tol |b|, atol)), but one thread block per world runs the whole
solve instead of ~10 launches per iteration:

- the rows with a non-zero mask are listed once (block scan). The rhs and
  the preconditioner are 0 on the other rows, so every Krylov vector and x
  are 0 there;
- the operator (scatter M⁻¹Jᵀ into the bodies, then fbsoc.schur_row per
  row) runs between block barriers;
- the j+1 Gram-Schmidt dot products are done GS_BATCH at a time with a
  warp-shuffle block reduction (native CUDA).

CUDA only. Every thread of the block must reach every reduction and
barrier, so all branches around them are block-uniform.
"""

import warp as wp

from .block_utils import block_sync
from .block_utils import scatter_inv_mass_Jt
from .capturable_gmres import H_NEGLIGIBLE
from .capturable_gmres import back_substitute
from .capturable_gmres import givens_update
from .fbsoc import schur_row

GS_BATCH = 16  # Gram-Schmidt dot products per block reduction
MAX_BLOCK_DIM = 1024  # the reduction's shared buffer has one row per warp: 32 warps
vec_gs = wp.types.vector(length=GS_BATCH, dtype=wp.float32)

_SUM_GS = """
    __shared__ float wp_bs[32][{n}];
    const int ln = threadIdx.x & 31;
    const int wq = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;
    float v[{n}];
    for (int t = 0; t < {n}; ++t) {{
        float a = p.c[t];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
        v[t] = a;
    }}
    __syncthreads();
    if (ln == 0) for (int t = 0; t < {n}; ++t) wp_bs[wq][t] = v[t];
    __syncthreads();
    wp::vec_t<{n}, float> out;
    for (int t = 0; t < {n}; ++t) {{
        float s = 0.0f;
        for (int k = 0; k < nw; ++k) s += wp_bs[k][t];
        out.c[t] = s;
    }}
    return out;
""".format(n=GS_BATCH)


@wp.func_native(_SUM_GS)
def _block_sum_gs(p: vec_gs) -> vec_gs:
    """Block-wide sum of each component (every thread gets the totals)."""
    ...


@wp.func
def _block_sum(s: float):
    v = vec_gs()
    v[0] = s
    return _block_sum_gs(v)[0]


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
    """dst = A src on the listed rows (as FbsocSolver._matvec)."""
    scatter_inv_mass_Jt(w, lane, nt, n_act, n_b, rows, src, J_values, body_idx, inv_mass, inv_inertia, dyn)
    k = lane
    while k < n_act:
        c = rows[w, k]
        dst[w, c] = schur_row(w, c, dyn, src, J_values, body_idx, mask, C_values, G3, E3,
                              offset_n, offset_f, nk, dt, reg)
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
    done_flag: wp.array(dtype=wp.float32),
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
    block_sync()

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
                part = vec_gs()
                k = lane
                while k < n_act:
                    i = rows[w, k]
                    wi = wb[w, i]
                    for t in range(GS_BATCH):
                        if base + t <= j:
                            part[t] = part[t] + V[w, base + t, i] * wi
                    k += nt
                tot = _block_sum_gs(part)
                if lane == 0:
                    for t in range(GS_BATCH):
                        if base + t <= j:
                            cg[w, base + t] = tot[t]
                            H[w, base + t, j] = H[w, base + t, j] + tot[t]
                base += GS_BATCH
            block_sync()  # cg visible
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
            done = float(0.0)
            if givens_update(w, j, h_next, H, g, cs, sn) <= tl or h_next <= H_NEGLIGIBLE:
                done = 1.0
            done_flag[w] = done
        block_sync()  # done_flag visible
        kc = j + 1
        if h_next > H_NEGLIGIBLE:
            k = lane
            while k < n_act:
                i = rows[w, k]
                V[w, j + 1, i] = wb[w, i] / h_next
                k += nt
        if done_flag[w] != 0.0:
            break

    # y = H⁻¹ g (upper triangular, kc columns), x = P V y
    if lane == 0:
        back_substitute(w, kc, H, g, y)
    block_sync()
    k = lane
    while k < n_act:
        i = rows[w, k]
        acc = float(0.0)
        for t in range(kc):
            acc += y[w, t] * V[w, t, i]
        x[w, i] = P_inv[w, i] * acc
        k += nt


class FusedFbsocGMRES:
    """One-launch GMRES for FbsocSolver (any number of worlds)."""

    def __init__(self, n_w: int, n_c: int, n_b: int, m: int, device, block_dim: int = 256):
        assert block_dim <= MAX_BLOCK_DIM and block_dim % 32 == 0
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
            self.done_flag = wp.zeros(n_w, dtype=wp.float32)

    def solve(self, engine, G3, E3, b, x, P_inv, tol: float, atol: float):
        """x = A⁻¹ b for the engine's fbsoc operator (G3, E3 from FbsocSolver.apply(linear=True))."""
        data, model, d = engine.data, engine.ostrich_model, engine.dims
        wp.launch_tiled(
            _gmres_fused_kernel, dim=[self.n_w],
            inputs=[b, P_inv, data.J_values.full, data.constr_body_idx.full, data.constr_active_mask.full,
                    data.C_values.full, G3, E3, d.offset_n, d.offset_f, d.contact_count, data.dt,
                    engine.config.linear.regularization, model.body_inv_mass, data.world_inv_inertia,
                    self.n_c, self.n_b, self.m, tol, atol,
                    self.rows, self.V, self.H, self.g, self.cs, self.sn, self.cg, self.y, self.zb, self.wb,
                    self.dyn, self.done_flag],
            outputs=[x], block_dim=self.block_dim, device=self.device,
        )
