"""
Direct Cholesky solve of the whole constraint system A x = b (linear.solver = "cholesky").

A baseline for (D)PCR, with no Krylov iterations. Per Newton iteration
(`CholeskyPreconditioner.update`, the preconditioner phase of the profiler):

    1. the active rows of each world are moved to the front (perm, n_act),
    2. the dense active block of A is assembled into a K x K matrix E, with an identity
       on the padding up to the next multiple of the block size B (the lower block triangle
       of the active blocks only; the rest of E is not used),
    3. E = L Lᵀ by a blocked Cholesky in global memory (B x B tiles, one block of threads
       per world) that stops after the world's ceil(n_act / B) active blocks.

The solve (`DirectCholeskySolver.solve`) is a blocked forward and back substitution,
followed by `refine_steps` steps of iterative refinement x += A⁻¹ (b − A x) (residual in
the engine's float32 operator). A world whose factor has a non-positive or non-finite pivot
is flagged in `DirectCholesky.factor_failure`; nothing else is done about it.

Precision: E, L and the substitutions are float32 or float64 (`precision`); with float64,
the entries of A are also computed in float64 from the float32 J, M⁻¹ and C. Float32 is not
enough for the wheeled scenes: there cond(D A D) with D = diag(A)^-1/2 reaches 3e7 > 1/eps,
and float32 Cholesky (also LAPACK's) hits a non-positive pivot.
"""
import warp as wp
from warp.optim.linear import LinearOperator

from .deflation import _mathdx_enabled
from .deflation import _row_coupling
from .pcr_solver import PCRSolver
from .preconditioner import JacobiPreconditioner
from .system_operator import SystemOperator


@wp.kernel
def _compact_active_kernel(
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
    block: int,
    perm: wp.array(dtype=wp.int32, ndim=2),
    n_act: wp.array(dtype=wp.int32),
    n_blocks: wp.array(dtype=wp.int32),
):
    """perm[w, :n_act] = the active rows of world w in order, −1 after; n_blocks = ceil(n_act / B)."""
    w = wp.tid()
    n = int(0)
    for r in range(constraint_active_mask.shape[1]):
        if constraint_active_mask[w, r] > 0.0:
            perm[w, n] = r
            n += 1
    for a in range(n, perm.shape[1]):
        perm[w, a] = -1
    n_act[w] = n
    n_blocks[w] = (n + block - 1) // block


@wp.func
def _row_coupling64(
    world_idx: int,
    row_i: int,
    row_j: int,
    J_values: wp.array(dtype=wp.spatial_vector, ndim=3),
    constraint_body_idx: wp.array(dtype=wp.int32, ndim=3),
    body_inv_mass: wp.array(dtype=wp.float32, ndim=2),
    world_inv_inertia: wp.array(dtype=wp.mat33, ndim=2),
) -> wp.float64:
    """(J M⁻¹ Jᵀ)_ij as deflation._row_coupling, accumulated in float64."""
    result = wp.float64(0.0)
    for s in range(2):
        body = constraint_body_idx[world_idx, row_i, s]
        if body >= 0:
            for t in range(2):
                if constraint_body_idx[world_idx, row_j, t] == body:
                    a = J_values[world_idx, row_i, s]
                    c = J_values[world_idx, row_j, t]
                    lin = wp.dot(wp.vec3d(wp.spatial_top(a)), wp.vec3d(wp.spatial_top(c)))
                    ang = wp.dot(wp.vec3d(wp.spatial_bottom(a)),
                                 wp.mat33d(world_inv_inertia[world_idx, body]) @ wp.vec3d(wp.spatial_bottom(c)))
                    result += wp.float64(body_inv_mass[world_idx, body]) * lin + ang
    return result


def _make_kernels(B: int, dtype):
    """The kernels of one block size B and one precision (wp.float32 or wp.float64)."""
    f64 = dtype == wp.float64

    @wp.kernel(module="unique")
    def assemble(
        perm: wp.array(dtype=wp.int32, ndim=2),
        n_act: wp.array(dtype=wp.int32),
        n_blocks: wp.array(dtype=wp.int32),
        J_values: wp.array(dtype=wp.spatial_vector, ndim=3),
        constraint_body_idx: wp.array(dtype=wp.int32, ndim=3),
        C_values: wp.array(dtype=wp.float32, ndim=2),
        body_inv_mass: wp.array(dtype=wp.float32, ndim=2),
        world_inv_inertia: wp.array(dtype=wp.mat33, ndim=2),
        regularization: float,
        E: wp.array(dtype=dtype, ndim=3),
    ):
        """E[a, b] = A[perm a, perm b] on the active rows, identity on the padding of the last
        active block. Only what blocked_cholesky reads is written: the lower block triangle of
        the world's n_blocks active blocks."""
        w, a, b = wp.tid()
        if a >= n_blocks[w] * B or b // B > a // B:
            return
        n = n_act[w]
        v = dtype(0.0)
        if a < n and b < n:
            ra, rb = perm[w, a], perm[w, b]
            if wp.static(f64):
                v = _row_coupling64(w, ra, rb, J_values, constraint_body_idx, body_inv_mass, world_inv_inertia)
            else:
                v = _row_coupling(w, ra, rb, J_values, constraint_body_idx, body_inv_mass, world_inv_inertia)
            if a == b:
                v += dtype(C_values[w, ra]) + dtype(regularization)
        elif a == b:
            v = dtype(1.0)
        E[w, a, b] = v

    @wp.kernel(module="unique")
    def check_factor(
        n_act: wp.array(dtype=wp.int32),
        L: wp.array(dtype=dtype, ndim=3),
        factor_failure: wp.array(dtype=wp.int32),
    ):
        """Flags a world whose factor has a non-positive or non-finite pivot in its active block."""
        w, a = wp.tid()
        if a < n_act[w]:
            d = L[w, a, a]
            if not (d > dtype(0.0)) or not wp.isfinite(d):
                factor_failure[w] = 1

    @wp.kernel(module="unique")
    def gather(
        perm: wp.array(dtype=wp.int32, ndim=2),
        n_act: wp.array(dtype=wp.int32),
        v: wp.array(dtype=wp.float32, ndim=2),
        out: wp.array(dtype=dtype, ndim=3),
    ):
        """out[a] = v[perm a] on the active rows, 0 on the padding."""
        w, a = wp.tid()
        value = dtype(0.0)
        if a < n_act[w]:
            value = dtype(v[w, perm[w, a]])
        out[w, a, 0] = value

    @wp.kernel(module="unique")
    def scatter_add(
        perm: wp.array(dtype=wp.int32, ndim=2),
        n_act: wp.array(dtype=wp.int32),
        y: wp.array(dtype=dtype, ndim=3),
        x: wp.array(dtype=wp.float32, ndim=2),
    ):
        """x[perm a] += y[a] on the active rows."""
        w, a = wp.tid()
        if a < n_act[w]:
            r = perm[w, a]
            x[w, r] = x[w, r] + wp.float32(y[w, a, 0])

    # Blocked Cholesky and forward/back substitution in B x B tiles from global memory, one
    # block of threads per world, over the world's first n_blocks[w] blocks only. As in
    # deflation._make_global_blocked_kernels, the block count is read at run time, so Warp does
    # not unroll the block loops. Only the lower block triangle of L is written.

    @wp.kernel(module="unique", enable_backward=False)
    def blocked_cholesky(
        E: wp.array(dtype=dtype, ndim=3),
        L: wp.array(dtype=dtype, ndim=3),
        n_blocks: wp.array(dtype=wp.int32),
    ):
        w = wp.tid()
        nb = n_blocks[w]
        for kb in range(nb):
            k = kb * B
            a = wp.tile_load(E[w], shape=(B, B), offset=(k, k), storage="shared")
            for jb in range(kb):
                l = wp.tile_load(L[w], shape=(B, B), offset=(k, jb * B))
                wp.tile_matmul(l, wp.tile_transpose(l), a, alpha=dtype(-1.0))
            lkk = wp.tile_cholesky(a)
            wp.tile_store(L[w], lkk, offset=(k, k))
            for ib in range(kb + 1, nb):
                i = ib * B
                aik = wp.tile_load(E[w], shape=(B, B), offset=(i, k), storage="shared")
                for jb in range(kb):
                    l1 = wp.tile_load(L[w], shape=(B, B), offset=(i, jb * B))
                    l2 = wp.tile_load(L[w], shape=(B, B), offset=(k, jb * B))
                    wp.tile_matmul(l1, wp.tile_transpose(l2), aik, alpha=dtype(-1.0))
                t = wp.tile_transpose(aik)
                wp.tile_lower_solve_inplace(lkk, t)
                wp.tile_store(L[w], wp.tile_transpose(t), offset=(i, k))

    @wp.kernel(module="unique", enable_backward=False)
    def blocked_solve(
        L: wp.array(dtype=dtype, ndim=3),
        y: wp.array(dtype=dtype, ndim=3),
        n_blocks: wp.array(dtype=wp.int32),
    ):
        """y ← L⁻ᵀ L⁻¹ y, in place (y has shape (N_w, K, 1))."""
        w = wp.tid()
        nb = n_blocks[w]
        for ib in range(nb):                       # L z = y
            i = ib * B
            t = wp.tile_load(y[w], shape=(B, 1), offset=(i, 0), storage="shared")
            for jb in range(ib):
                l = wp.tile_load(L[w], shape=(B, B), offset=(i, jb * B))
                zj = wp.tile_load(y[w], shape=(B, 1), offset=(jb * B, 0))
                wp.tile_matmul(l, zj, t, alpha=dtype(-1.0))
            lii = wp.tile_load(L[w], shape=(B, B), offset=(i, i), storage="shared")
            wp.tile_lower_solve_inplace(lii, t)
            wp.tile_store(y[w], t, offset=(i, 0))
        for kk in range(nb):                       # Lᵀ x = z
            ib = nb - 1 - kk
            i = ib * B
            t = wp.tile_load(y[w], shape=(B, 1), offset=(i, 0), storage="shared")
            for jb in range(ib + 1, nb):
                l = wp.tile_load(L[w], shape=(B, B), offset=(jb * B, i))
                xj = wp.tile_load(y[w], shape=(B, 1), offset=(jb * B, 0))
                wp.tile_matmul(wp.tile_transpose(l), xj, t, alpha=dtype(-1.0))
            lii = wp.tile_load(L[w], shape=(B, B), offset=(i, i), storage="shared")
            wp.tile_upper_solve_inplace(wp.tile_transpose(lii), t)
            wp.tile_store(y[w], t, offset=(i, 0))

    return dict(assemble=assemble, check_factor=check_factor, gather=gather, scatter_add=scatter_add,
                cholesky=blocked_cholesky, solve=blocked_solve)


class DirectCholesky:
    """Shared state of the direct solve: the active-row permutation and the factor of A."""

    # Bytes of shared memory kept free besides the tiles (as RowDeflation._SMEM_MARGIN).
    _SMEM_MARGIN = 1024

    def __init__(self, engine, regularization: float, block_size: int | None = None,
                 precision: str = "float64"):
        self.engine = engine
        self.regularization = regularization
        self.dtype = {"float32": wp.float32, "float64": wp.float64}[precision]
        f = 4 if precision == "float32" else 8
        dims, device = engine.dims, engine.device
        if not (device.is_cuda and _mathdx_enabled()):
            raise ValueError("linear.solver='cholesky' needs a CUDA device with libmathdx (Warp tile Cholesky)")
        if block_size is None:
            # The Cholesky kernel asks for six B x B tiles of shared memory (measured: float64,
            # B = 64 -> 196608 bytes). If that does not fit, Warp only warns and the kernel
            # returns garbage, so B is chosen with that margin: float32 64, float64 40 on an
            # RTX 3090 (101376 bytes per block).
            limit = device.max_shared_memory_per_block - self._SMEM_MARGIN
            block_size = next((b for b in (64, 56, 48, 40, 32, 24, 16) if 6 * f * b * b <= limit), 0)
            if block_size == 0:
                raise ValueError(f"linear.solver='cholesky': no tile block size fits {device}'s shared memory")
        self.B = block_size
        self.K = -(-dims.N_c // self.B) * self.B   # N_c rounded up to a whole number of blocks
        self._block_dim = 128
        with wp.ScopedDevice(device):
            self.perm = wp.zeros((dims.N_w, self.K), dtype=wp.int32)
            self.n_act = wp.zeros((dims.N_w,), dtype=wp.int32)
            self.n_blocks = wp.zeros((dims.N_w,), dtype=wp.int32)
            self.E = wp.zeros((dims.N_w, self.K, self.K), dtype=self.dtype)
            self.L = wp.zeros((dims.N_w, self.K, self.K), dtype=self.dtype)
            self.y = wp.zeros((dims.N_w, self.K, 1), dtype=self.dtype)
            self.factor_failure = wp.zeros((dims.N_w,), dtype=wp.int32)
        self._k = _make_kernels(self.B, self.dtype)

    def factor(self):
        """perm, n_act, E and its factor L for the current linear system."""
        dims, dev = self.engine.dims, self.engine.device
        data, model = self.engine.data, self.engine.ostrich_model
        mask = data.constr_active_mask.full
        wp.launch(_compact_active_kernel, dim=dims.N_w, inputs=[mask, self.B],
                  outputs=[self.perm, self.n_act, self.n_blocks], device=dev)
        wp.launch(
            self._k["assemble"], dim=(dims.N_w, self.K, self.K),
            inputs=[self.perm, self.n_act, self.n_blocks, data.J_values.full, data.constr_body_idx.full,
                    data.C_values.full, model.body_inv_mass, data.world_inv_inertia, self.regularization],
            outputs=[self.E], device=dev,
        )
        wp.launch_tiled(self._k["cholesky"], dim=[dims.N_w], inputs=[self.E, self.L, self.n_blocks],
                        block_dim=self._block_dim, device=dev)
        self.factor_failure.zero_()
        wp.launch(self._k["check_factor"], dim=(dims.N_w, self.K), inputs=[self.n_act, self.L],
                  outputs=[self.factor_failure], device=dev)

    def solve_add(self, r: wp.array, x: wp.array):
        """x += A⁻¹ r on the active rows."""
        dims, dev = self.engine.dims, self.engine.device
        wp.launch(self._k["gather"], dim=(dims.N_w, self.K), inputs=[self.perm, self.n_act, r],
                  outputs=[self.y], device=dev)
        wp.launch_tiled(self._k["solve"], dim=[dims.N_w], inputs=[self.L, self.y, self.n_blocks],
                        block_dim=self._block_dim, device=dev)
        wp.launch(self._k["scatter_add"], dim=(dims.N_w, self.K), inputs=[self.perm, self.n_act, self.y],
                  outputs=[x], device=dev)


class CholeskyPreconditioner(JacobiPreconditioner):
    """Factors A in `update` (the engine's preconditioner phase); the Jacobi diagonal is unused."""

    def __init__(self, engine, regularization, direct: DirectCholesky):
        super().__init__(engine, regularization)
        self.direct = direct

    def update(self, refactor: bool = True):
        self.direct.factor()


class DirectCholeskySolver(PCRSolver):
    """x = A⁻¹ b with the factor from CholeskyPreconditioner, plus `refine_steps` steps of
    iterative refinement. Same call signature as PCRSolver.solve; iters, tol and atol are
    ignored. iter_count = the number of triangular solves (1 + refine_steps). r_sq = ‖b − A x‖²
    of the last iterate that was checked: with log=True or refine_steps = 0 the final x (one
    extra product with A), otherwise the iterate before the last refinement step."""

    def __init__(self, base_op: SystemOperator, direct: DirectCholesky, refine_steps: int,
                 max_iters, batch_dim, vec_dim, device):
        super().__init__(max_iters=max_iters, batch_dim=batch_dim, vec_dim=vec_dim, device=device)
        self.base_op = base_op
        self.direct = direct
        self.refine_steps = refine_steps

    def solve(
        self,
        A: LinearOperator,
        b: wp.array,
        x: wp.array,
        preconditioner: LinearOperator,
        iters: int,
        tol: float = 1e-5,
        atol: float = 1e-5,
        log: bool = False,
    ):
        assert A is self.base_op, "DirectCholeskySolver solves with the operator it was built on"
        self.iter_count.fill_(1 + self.refine_steps)
        self.history_r_sq.zero_()
        self.tiled_dot.compute(b, b, self.b_sq)
        x.zero_()
        self.direct.solve_add(b, x)
        for _ in range(self.refine_steps):
            A.matvec(x, b, self.r, -1.0, 1.0)      # r = b − A x
            self.direct.solve_add(self.r, x)
        if self.refine_steps == 0 or log:
            A.matvec(x, b, self.r, -1.0, 1.0)
        self.tiled_dot.compute(self.r, self.r, self.r_sq)
