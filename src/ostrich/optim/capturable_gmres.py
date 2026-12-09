"""GMRES with preallocated buffers: capturable inside a conditional CUDA graph.

warp.optim.linear.gmres allocates its work arrays on every call, which CUDA
forbids inside a conditional (capture_while) body such as the engine's NR
loop. This one allocates everything once.

One cycle of GMRES(m), x0 = 0, right Jacobi preconditioning (x = P y):
Arnoldi with classical Gram-Schmidt applied twice; dot products and norms are
block-parallel tile reductions; Givens rotations run on one thread. The
iterations run under wp.capture_while (nested inside the engine's NR loop when
captured) and stop at convergence, |r| <= max(tol |b|, atol), or after m
iterations. Single vector (num_worlds == 1); the small Hessenberg arrays carry
a leading world axis of 1 so givens_update and back_substitute are shared
with optim/gmres_fused.py.
"""

import warp as wp


BLOCK = wp.constant(256)  # threads per block of the tiled (reduction) launches
H_NEGLIGIBLE = wp.constant(1.0e-30)  # |w| below this: Krylov space exhausted


@wp.func
def givens_update(
    w: int,
    j: int,
    h_next: float,
    H: wp.array(dtype=wp.float32, ndim=3),
    g: wp.array(dtype=wp.float32, ndim=2),
    cs: wp.array(dtype=wp.float32, ndim=2),
    sn: wp.array(dtype=wp.float32, ndim=2),
):
    """Column j of the Hessenberg matrix H[w] (h_next = H[j+1, j]): applies the
    previous Givens rotations, then the new one that zeroes H[j+1, j], and
    rotates g[w] with it. Returns |g[j+1]|, the residual norm after j+1 steps."""
    for i in range(j):
        a = H[w, i, j]
        b = H[w, i + 1, j]
        H[w, i, j] = cs[w, i] * a + sn[w, i] * b
        H[w, i + 1, j] = -sn[w, i] * a + cs[w, i] * b
    a = H[w, j, j]
    r = wp.sqrt(a * a + h_next * h_next)
    c_ = float(1.0)
    s_ = float(0.0)
    if r > 0.0:
        c_ = a / r
        s_ = h_next / r
    cs[w, j] = c_
    sn[w, j] = s_
    H[w, j, j] = r
    H[w, j + 1, j] = 0.0
    g[w, j + 1] = -s_ * g[w, j]
    g[w, j] = c_ * g[w, j]
    return wp.abs(g[w, j + 1])


@wp.func
def back_substitute(
    w: int,
    kc: int,
    H: wp.array(dtype=wp.float32, ndim=3),
    g: wp.array(dtype=wp.float32, ndim=2),
    y: wp.array(dtype=wp.float32, ndim=2),
):
    """y[w, :kc] = R⁻¹ g[w, :kc], R the upper-triangular first kc columns of H[w]."""
    for t in range(kc):
        i = kc - 1 - t
        s = g[w, i]
        for l in range(i + 1, kc):
            s -= H[w, i, l] * y[w, l]
        y[w, i] = 0.0
        if H[w, i, i] != 0.0:
            y[w, i] = s / H[w, i, i]


@wp.kernel
def _init_kernel(b: wp.array(dtype=wp.float32), n: int, m: int, tol: float, atol: float,
                 g: wp.array(dtype=wp.float32, ndim=2), H: wp.array(dtype=wp.float32, ndim=3),
                 info: wp.array(dtype=wp.float32), jd: wp.array(dtype=wp.int32),
                 run: wp.array(dtype=wp.int32)):
    # One block. info: [0] done flag, [1] columns used, [2] tolerance, [3] |r|
    _blk, lane = wp.tid()
    s = float(0.0)
    k = lane
    while k < n:
        s += b[k] * b[k]
        k += BLOCK
    e = lane
    while e < (m + 1) * m:
        H[0, e / m, e % m] = 0.0
        e += BLOCK
    e = lane
    while e < m + 1:
        g[0, e] = 0.0
        e += BLOCK
    tot = wp.tile_sum(wp.tile(s))
    if lane == 0:
        beta = wp.sqrt(tot[0])
        g[0, 0] = beta
        tl = wp.max(tol * beta, atol)
        info[2] = tl
        info[3] = beta
        info[1] = 0.0
        info[0] = 0.0
        jd[0] = 0
        run[0] = 1
        if beta <= tl:
            info[0] = 1.0
            run[0] = 0


@wp.kernel
def _init_basis_kernel(b: wp.array(dtype=wp.float32), info: wp.array(dtype=wp.float32),
                       V: wp.array(dtype=wp.float32, ndim=2)):
    k = wp.tid()
    beta = info[3]
    V[0, k] = 0.0
    if beta > 0.0:
        V[0, k] = b[k] / beta


@wp.kernel
def _precond_kernel(P_inv: wp.array(dtype=wp.float32), V: wp.array(dtype=wp.float32, ndim=2), jd: wp.array(dtype=wp.int32),
                    info: wp.array(dtype=wp.float32), z: wp.array(dtype=wp.float32)):
    k = wp.tid()
    j = jd[0]
    if info[0] != 0.0:
        return
    z[k] = P_inv[k] * V[j, k]


@wp.kernel
def _dots_kernel(V: wp.array(dtype=wp.float32, ndim=2), w: wp.array(dtype=wp.float32), jd: wp.array(dtype=wp.int32), n: int,
                 info: wp.array(dtype=wp.float32), c: wp.array(dtype=wp.float32),
                 H: wp.array(dtype=wp.float32, ndim=3)):
    # One block per basis vector i (the early return is uniform per block).
    i, lane = wp.tid()
    j = jd[0]
    if info[0] != 0.0 or i > j:
        return
    s = float(0.0)
    k = lane
    while k < n:
        s += V[i, k] * w[k]
        k += BLOCK
    tot = wp.tile_sum(wp.tile(s))
    if lane == 0:
        c[i] = tot[0]
        H[0, i, j] = H[0, i, j] + tot[0]


@wp.kernel
def _sub_kernel(V: wp.array(dtype=wp.float32, ndim=2), c: wp.array(dtype=wp.float32), jd: wp.array(dtype=wp.int32),
                info: wp.array(dtype=wp.float32), w: wp.array(dtype=wp.float32)):
    k = wp.tid()
    j = jd[0]
    if info[0] != 0.0:
        return
    s = float(0.0)
    for i in range(j + 1):
        s += c[i] * V[i, k]
    w[k] = w[k] - s


@wp.kernel
def _norm_givens_kernel(w: wp.array(dtype=wp.float32), jd: wp.array(dtype=wp.int32), n: int,
                        H: wp.array(dtype=wp.float32, ndim=3), g: wp.array(dtype=wp.float32, ndim=2),
                        cs: wp.array(dtype=wp.float32, ndim=2), sn: wp.array(dtype=wp.float32, ndim=2),
                        info: wp.array(dtype=wp.float32), nrm: wp.array(dtype=wp.float32)):
    # One block: parallel norm, then lane 0 applies the Givens rotations.
    _blk, lane = wp.tid()
    j = jd[0]
    if info[0] != 0.0:
        return
    s = float(0.0)
    k = lane
    while k < n:
        s += w[k] * w[k]
        k += BLOCK
    tot = wp.tile_sum(wp.tile(s))
    if lane != 0:
        return
    h_next = wp.sqrt(tot[0])
    nrm[0] = h_next
    res = givens_update(0, j, h_next, H, g, cs, sn)
    info[1] = float(j + 1)
    info[3] = res
    if res <= info[2] or h_next <= H_NEGLIGIBLE:
        info[0] = 1.0


@wp.kernel
def _normalize_kernel(w: wp.array(dtype=wp.float32), nrm: wp.array(dtype=wp.float32), jd: wp.array(dtype=wp.int32),
                      info: wp.array(dtype=wp.float32), V: wp.array(dtype=wp.float32, ndim=2)):
    k = wp.tid()
    j = jd[0]
    # Runs even on the iteration that just converged; harmless (column unused).
    h = nrm[0]
    if h > H_NEGLIGIBLE and float(j + 1) == info[1]:
        V[j + 1, k] = w[k] / h


@wp.kernel
def _advance_kernel(info: wp.array(dtype=wp.float32), m: int, jd: wp.array(dtype=wp.int32),
                    run: wp.array(dtype=wp.int32)):
    j = jd[0] + 1
    jd[0] = j
    run[0] = 0
    if info[0] == 0.0 and j < m:
        run[0] = 1


@wp.kernel
def _backsolve_kernel(H: wp.array(dtype=wp.float32, ndim=3), g: wp.array(dtype=wp.float32, ndim=2),
                      info: wp.array(dtype=wp.float32), y: wp.array(dtype=wp.float32, ndim=2)):
    back_substitute(0, int(info[1]), H, g, y)


@wp.kernel
def _update_kernel(V: wp.array(dtype=wp.float32, ndim=2), y: wp.array(dtype=wp.float32, ndim=2),
                   P_inv: wp.array(dtype=wp.float32), info: wp.array(dtype=wp.float32),
                   x: wp.array(dtype=wp.float32)):
    k = wp.tid()
    kc = int(info[1])
    s = float(0.0)
    for i in range(kc):
        s += y[0, i] * V[i, k]
    x[k] = P_inv[k] * s


class CapturableGMRES:
    def __init__(self, n: int, m: int, device):
        self.n, self.m, self.device = n, m, device
        self.V = wp.zeros((m + 1, n), dtype=wp.float32, device=device)
        self.H = wp.zeros((1, m + 1, m), dtype=wp.float32, device=device)
        self.g = wp.zeros((1, m + 1), dtype=wp.float32, device=device)
        self.cs = wp.zeros((1, m), dtype=wp.float32, device=device)
        self.sn = wp.zeros((1, m), dtype=wp.float32, device=device)
        self.c = wp.zeros(m + 1, dtype=wp.float32, device=device)
        self.y = wp.zeros((1, m), dtype=wp.float32, device=device)
        self.z = wp.zeros(n, dtype=wp.float32, device=device)
        self.w = wp.zeros(n, dtype=wp.float32, device=device)
        self.nrm = wp.zeros(1, dtype=wp.float32, device=device)
        # [done, columns used, tolerance, |r| estimate]
        self.info = wp.zeros(4, dtype=wp.float32, device=device)
        self.jd = wp.zeros(1, dtype=wp.int32, device=device)  # current iteration j
        self.run = wp.zeros(1, dtype=wp.int32, device=device)  # loop condition

    def solve(self, matvec, P_inv, b, x, tol: float, atol: float):
        """x = A⁻¹ b (approximately). matvec(x2d, y2d, z2d, alpha, beta): z = alpha A x + beta y
        on (1, n) arrays. P_inv: diagonal right preconditioner. All arrays 1-D of length n."""
        n, m, dev = self.n, self.m, self.device
        V, H, info, jd = self.V, self.H, self.info, self.jd
        wp.launch_tiled(_init_kernel, dim=[1], inputs=[b, n, m, tol, atol],
                        outputs=[self.g, H, info, jd, self.run], block_dim=BLOCK, device=dev)
        wp.launch(_init_basis_kernel, dim=n, inputs=[b, info], outputs=[V], device=dev)
        z2, w2 = self.z.reshape((1, n)), self.w.reshape((1, n))

        def iteration():
            wp.launch(_precond_kernel, dim=n, inputs=[P_inv, V, jd, info], outputs=[self.z], device=dev)
            matvec(z2, w2, w2, 1.0, 0.0)
            for _ in range(2):  # classical Gram-Schmidt, twice
                wp.launch_tiled(_dots_kernel, dim=[m + 1], inputs=[V, self.w, jd, n, info], outputs=[self.c, H],
                                block_dim=BLOCK, device=dev)
                wp.launch(_sub_kernel, dim=n, inputs=[V, self.c, jd, info], outputs=[self.w], device=dev)
            wp.launch_tiled(_norm_givens_kernel, dim=[1], inputs=[self.w, jd, n, H, self.g, self.cs, self.sn, info],
                            outputs=[self.nrm], block_dim=BLOCK, device=dev)
            wp.launch(_normalize_kernel, dim=n, inputs=[self.w, self.nrm, jd, info], outputs=[V], device=dev)
            wp.launch(_advance_kernel, dim=1, inputs=[info, m], outputs=[jd, self.run], device=dev)

        # Runs only until converged (device-side condition; on the host when eager).
        wp.capture_while(self.run, iteration)
        wp.launch(_backsolve_kernel, dim=1, inputs=[H, self.g, info, self.y], device=dev)
        wp.launch(_update_kernel, dim=n, inputs=[V, self.y, P_inv, info], outputs=[x], device=dev)
