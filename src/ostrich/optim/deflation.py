"""
Deflated PCR (DPCR) with unit-vector deflation on a row set S.

S holds the joint and control rows (always the first `offset_n` rows) and,
optionally, contact rows picked per system, either as the top rows by a score
(the AMG strength of connection, or the raw stiffness ratio rho) or, in "DPCR with
rho-pivoted Cholesky", by a pivoted Cholesky on the Schur-updated stiffness ratio
(see `RowDeflation._select_pivots`).
With Z = unit vectors on S the Galerkin projection simplifies to

    AZ = A[:, S],   E = Zᵀ A Z = A_SS,   P = I − AQ,   Q = Z E⁻¹ Zᵀ,

and PCR on P A x̃ = P b iterates on the Schur complement of the rows outside S,
while the rows in S are solved exactly through a Cholesky factor of A_SS.
The solution is recovered as x = Q b + Pᵀ x̃.

Classes:
    RowDeflation              shared state: S, AZ, the Cholesky factor of A_SS
    DeflatedSystemOperator    P A, for the PCR iterations
    DeflationPreconditioner   updates the deflation, then Jacobi on diag(A_F) or diag(A)
    DeflatedPCRSolver         projects b, runs PCR, recovers x

The factor and S live in EngineData (`deflation_L`, `deflation_rows`) so the
TrajectoryBuffer can store them per step for the adjoint.
"""
import numpy as np
import warp as wp
from ostrich.mechanics import compute_spatial_momentum
from warp.optim.linear import LinearOperator

from .pcr_solver import PCRSolver
from .preconditioner import JacobiPreconditioner
from .system_operator import SystemOperator


@wp.func
def _row_coupling(
    world_idx: int,
    row_i: int,
    row_j: int,
    J_values: wp.array(dtype=wp.spatial_vector, ndim=3),
    constraint_body_idx: wp.array(dtype=wp.int32, ndim=3),
    body_inv_mass: wp.array(dtype=wp.float32, ndim=2),
    world_inv_inertia: wp.array(dtype=wp.mat33, ndim=2),
) -> float:
    """(J M⁻¹ Jᵀ)_ij: sum over the bodies the two rows share."""
    result = float(0.0)
    for s in range(2):
        body = constraint_body_idx[world_idx, row_i, s]
        if body >= 0:
            for t in range(2):
                if constraint_body_idx[world_idx, row_j, t] == body:
                    minv_J = compute_spatial_momentum(
                        body_inv_mass[world_idx, body],
                        world_inv_inertia[world_idx, body],
                        J_values[world_idx, row_j, t],
                    )
                    result += wp.dot(J_values[world_idx, row_i, s], minv_J)
    return result


@wp.kernel
def _diag_kernel(
    J_values: wp.array(dtype=wp.spatial_vector, ndim=3),
    constraint_body_idx: wp.array(dtype=wp.int32, ndim=3),
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
    C_values: wp.array(dtype=wp.float32, ndim=2),
    body_inv_mass: wp.array(dtype=wp.float32, ndim=2),
    world_inv_inertia: wp.array(dtype=wp.mat33, ndim=2),
    regularization: float,
    diag: wp.array(dtype=wp.float32, ndim=2),
):
    world_idx, i = wp.tid()
    d = float(0.0)
    if constraint_active_mask[world_idx, i] > 0.0:
        d = _row_coupling(
            world_idx, i, i, J_values, constraint_body_idx, body_inv_mass, world_inv_inertia
        ) + C_values[world_idx, i] + regularization
    diag[world_idx, i] = d


@wp.kernel
def _init_selection_kernel(
    first_candidate: int,
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
    score: wp.array(dtype=wp.float32, ndim=2),
):
    """score = 0 on active candidate rows (raised by _strength_pair_kernel), −1 elsewhere."""
    world_idx, r = wp.tid()
    s = float(-1.0)
    if r >= first_candidate and constraint_active_mask[world_idx, r] > 0.0:
        s = 0.0
    score[world_idx, r] = s


@wp.kernel
def _strength_pair_kernel(
    first_candidate: int,
    J_values: wp.array(dtype=wp.spatial_vector, ndim=3),
    constraint_body_idx: wp.array(dtype=wp.int32, ndim=3),
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
    body_inv_mass: wp.array(dtype=wp.float32, ndim=2),
    world_inv_inertia: wp.array(dtype=wp.mat33, ndim=2),
    diag: wp.array(dtype=wp.float32, ndim=2),
    score: wp.array(dtype=wp.float32, ndim=2),
):
    """score_r = max_{j≠r} |A_rj| / sqrt(A_rr A_jj), one thread per pair (r, j)."""
    world_idx, r, j = wp.tid()
    if r < first_candidate or j == r:
        return
    if constraint_active_mask[world_idx, r] == 0.0 or constraint_active_mask[world_idx, j] == 0.0:
        return
    a_rj = _row_coupling(world_idx, r, j, J_values, constraint_body_idx, body_inv_mass, world_inv_inertia)
    if a_rj != 0.0:
        wp.atomic_max(score, world_idx, r, wp.abs(a_rj) / wp.sqrt(diag[world_idx, r] * diag[world_idx, j]))


@wp.kernel
def _rho_score_kernel(
    first_candidate: int,
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
    C_values: wp.array(dtype=wp.float32, ndim=2),
    regularization: float,
    diag: wp.array(dtype=wp.float32, ndim=2),
    score: wp.array(dtype=wp.float32, ndim=2),
):
    """score = raw stiffness ratio (A_rr − c_r) / c_r, c = C + regularization, on active
    candidate rows; −1 elsewhere."""
    world_idx, r = wp.tid()
    s = float(-1.0)
    if r >= first_candidate and constraint_active_mask[world_idx, r] > 0.0:
        c = C_values[world_idx, r] + regularization
        s = (diag[world_idx, r] - c) / c
    score[world_idx, r] = s


@wp.kernel
def _init_rows_kernel(
    n_fixed: int,
    rows: wp.array(dtype=wp.int32, ndim=2),
):
    """S = the n_fixed joint/control rows; the strength slots start unused (−1)."""
    world_idx, a = wp.tid()
    r = int(-1)
    if a < n_fixed:
        r = a
    rows[world_idx, a] = r


@wp.kernel
def _select_rows_kernel(
    n_fixed: int,
    k_c: int,
    score: wp.array(dtype=wp.float32, ndim=2),
    rows: wp.array(dtype=wp.int32, ndim=2),
):
    """Put candidate r into strength slot `rank` if fewer than k_c rows score higher
    (ties broken by index); slots without a candidate keep −1."""
    world_idx, r = wp.tid()
    s = score[world_idx, r]
    if s <= 0.0:
        return
    rank = int(0)
    for j in range(score.shape[1]):
        sj = score[world_idx, j]
        if sj > s or (sj == s and j < r):
            rank += 1
    if rank < k_c:
        rows[world_idx, n_fixed + rank] = r


@wp.kernel
def _mark_rows_kernel(
    rows: wp.array(dtype=wp.int32, ndim=2),
    in_S: wp.array(dtype=wp.int32, ndim=2),
):
    world_idx, a = wp.tid()
    r = rows[world_idx, a]
    if r >= 0:
        in_S[world_idx, r] = 1


@wp.kernel
def _az_kernel(
    rows: wp.array(dtype=wp.int32, ndim=2),
    J_values: wp.array(dtype=wp.spatial_vector, ndim=3),
    constraint_body_idx: wp.array(dtype=wp.int32, ndim=3),
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
    C_values: wp.array(dtype=wp.float32, ndim=2),
    body_inv_mass: wp.array(dtype=wp.float32, ndim=2),
    world_inv_inertia: wp.array(dtype=wp.mat33, ndim=2),
    regularization: float,
    AZt: wp.array(dtype=wp.float32, ndim=3),
):
    """AZt[a, i] = A[i, S_a]; zero for an unused or inactive S_a and for inactive rows i."""
    world_idx, a, i = wp.tid()
    r = rows[world_idx, a]
    value = float(0.0)
    if r >= 0:
        if constraint_active_mask[world_idx, r] > 0.0 and constraint_active_mask[world_idx, i] > 0.0:
            value = _row_coupling(
                world_idx, i, r, J_values, constraint_body_idx, body_inv_mass, world_inv_inertia
            )
            if i == r:
                value += C_values[world_idx, r] + regularization
    AZt[world_idx, a, i] = value


@wp.func
def _row_used(
    world_idx: int,
    a: int,
    rows: wp.array(dtype=wp.int32, ndim=2),
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
) -> bool:
    r = rows[world_idx, a]
    if r < 0:
        return False
    return constraint_active_mask[world_idx, r] > 0.0


@wp.func
def _E_entry(
    world_idx: int,
    a: int,
    b: int,
    rows: wp.array(dtype=wp.int32, ndim=2),
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
    AZt: wp.array(dtype=wp.float32, ndim=3),
) -> float:
    """E = A_SS, with an identity row/column on unused slots of S."""
    if _row_used(world_idx, a, rows, constraint_active_mask) and _row_used(
        world_idx, b, rows, constraint_active_mask
    ):
        return AZt[world_idx, b, rows[world_idx, a]]
    if a == b:
        return 1.0
    return 0.0


@wp.kernel
def _cholesky_column_kernel(
    j: int,
    rows: wp.array(dtype=wp.int32, ndim=2),
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
    AZt: wp.array(dtype=wp.float32, ndim=3),
    L: wp.array(dtype=wp.float32, ndim=3),
    factor_failure: wp.array(dtype=wp.int32),
):
    """Column j of E = L Lᵀ, rows i >= j in parallel. Launched once per column, so
    the columns p < j it reads are final; every thread recomputes the pivot."""
    world_idx, i = wp.tid()
    if i < j:
        return
    d = _E_entry(world_idx, j, j, rows, constraint_active_mask, AZt)
    for p in range(j):
        d -= L[world_idx, j, p] * L[world_idx, j, p]
    if d <= 0.0:
        factor_failure[world_idx] = 1
        d = 1.0e-12
    d = wp.sqrt(d)
    if i == j:
        L[world_idx, j, j] = d
    else:
        v = _E_entry(world_idx, i, j, rows, constraint_active_mask, AZt)
        for p in range(j):
            v -= L[world_idx, i, p] * L[world_idx, j, p]
        L[world_idx, i, j] = v / d


@wp.kernel
def _lower_inverse_row_kernel(
    i: int,
    L: wp.array(dtype=wp.float32, ndim=3),
    Linv: wp.array(dtype=wp.float32, ndim=3),
):
    """Row i of L⁻¹ (all columns c in parallel), by forward substitution. Launched once per row."""
    world_idx, c = wp.tid()
    v = float(0.0)
    if c <= i:
        if c == i:
            v = 1.0
        for p in range(c, i):
            v -= L[world_idx, i, p] * Linv[world_idx, p, c]
        v = v / L[world_idx, i, i]
    Linv[world_idx, i, c] = v


@wp.kernel
def _einv_kernel(
    Linv: wp.array(dtype=wp.float32, ndim=3),
    Einv: wp.array(dtype=wp.float32, ndim=3),
):
    """E⁻¹ = L⁻ᵀ L⁻¹."""
    world_idx, a, b = wp.tid()
    v = float(0.0)
    for c in range(wp.max(a, b), Linv.shape[1]):
        v += Linv[world_idx, c, a] * Linv[world_idx, c, b]
    Einv[world_idx, a, b] = v


@wp.kernel
def _assemble_E_kernel(
    rows: wp.array(dtype=wp.int32, ndim=2),
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
    AZt: wp.array(dtype=wp.float32, ndim=3),
    E: wp.array(dtype=wp.float32, ndim=3),
):
    """Dense E = A_SS (identity on unused slots), the input of the tile factorization."""
    world_idx, a, b = wp.tid()
    E[world_idx, a, b] = _E_entry(world_idx, a, b, rows, constraint_active_mask, AZt)


@wp.kernel
def _any_failure_kernel(factor_failure: wp.array(dtype=wp.int32), any_failure: wp.array(dtype=wp.int32)):
    w = wp.tid()
    if factor_failure[w] != 0:
        any_failure[0] = 1


@wp.kernel
def _drop_strength_rows_kernel(
    n_fixed: int,
    factor_failure: wp.array(dtype=wp.int32),
    rows: wp.array(dtype=wp.int32, ndim=2),
):
    """Marks the strength slots of a world whose factor failed as unused (−1)."""
    world_idx, a = wp.tid()
    if a >= n_fixed and factor_failure[world_idx] != 0:
        rows[world_idx, a] = -1


@wp.kernel
def _check_factor_kernel(
    L: wp.array(dtype=wp.float32, ndim=3),
    factor_failure: wp.array(dtype=wp.int32),
):
    """Flags a world whose tile Cholesky produced a non-positive or non-finite pivot."""
    world_idx, i = wp.tid()
    d = L[world_idx, i, i]
    if not (d > 0.0) or not wp.isfinite(d):
        factor_failure[world_idx] = 1


# Tile kernels: one block per world factors and inverts the k x k matrix E in shared
# memory (libmathdx). The tile shape must be a compile-time constant, so the kernels are
# built per k by these factories.


def _make_tile_factor_kernel(K: int, with_einv: bool = True):
    """E -> L, L⁻¹ and (with_einv) E⁻¹ = L⁻ᵀ L⁻¹ in one launch. Needs two K x K tiles in
    shared memory."""

    @wp.kernel(module="unique", enable_backward=False)
    def tile_factor(
        E: wp.array(dtype=wp.float32, ndim=3),
        I: wp.array(dtype=wp.float32, ndim=2),
        L: wp.array(dtype=wp.float32, ndim=3),
        Linv: wp.array(dtype=wp.float32, ndim=3),
        Einv: wp.array(dtype=wp.float32, ndim=3),
    ):
        w = wp.tid()
        a = wp.tile_load(E[w], shape=(K, K), storage="shared")
        wp.tile_cholesky_inplace(a)
        wp.tile_store(L[w], a)
        x = wp.tile_load(I, shape=(K, K), storage="shared")
        wp.tile_lower_solve_inplace(a, x)
        wp.tile_store(Linv[w], x)
        if wp.static(with_einv):
            wp.tile_upper_solve_inplace(wp.tile_transpose(a), x)
            wp.tile_store(Einv[w], x)

    return tile_factor


def _make_tile_inverse_kernel(K: int, with_einv: bool = True):
    """L -> L⁻¹ and (with_einv) E⁻¹ in one launch (refactor=False). Needs two K x K tiles."""

    @wp.kernel(module="unique", enable_backward=False)
    def tile_inverse(
        L: wp.array(dtype=wp.float32, ndim=3),
        I: wp.array(dtype=wp.float32, ndim=2),
        Linv: wp.array(dtype=wp.float32, ndim=3),
        Einv: wp.array(dtype=wp.float32, ndim=3),
    ):
        w = wp.tid()
        a = wp.tile_load(L[w], shape=(K, K), storage="shared")
        x = wp.tile_load(I, shape=(K, K), storage="shared")
        wp.tile_lower_solve_inplace(a, x)
        wp.tile_store(Linv[w], x)
        if wp.static(with_einv):
            wp.tile_upper_solve_inplace(wp.tile_transpose(a), x)
            wp.tile_store(Einv[w], x)

    return tile_inverse


def _make_tile_triangular_solve_kernel(K: int):
    """s = E⁻¹ t = L⁻ᵀ (L⁻¹ t) by forward and back substitution, one block per world.
    Reads only the lower triangle of L. Needs one K x K tile and one K tile."""

    @wp.kernel(module="unique", enable_backward=False)
    def tile_triangular_solve(
        L: wp.array(dtype=wp.float32, ndim=3),
        t: wp.array(dtype=wp.float32, ndim=2),
        s: wp.array(dtype=wp.float32, ndim=2),
    ):
        w = wp.tid()
        a = wp.tile_load(L[w], shape=(K, K), storage="shared")
        x = wp.tile_load(t[w], shape=(K,), storage="shared")
        wp.tile_lower_solve_inplace(a, x)
        wp.tile_upper_solve_inplace(wp.tile_transpose(a), x)
        wp.tile_store(s[w], x)

    return tile_triangular_solve


def _make_tile_cholesky_kernel(K: int):
    """E -> L only. One K x K tile; used when two do not fit."""

    @wp.kernel(module="unique", enable_backward=False)
    def tile_cholesky(E: wp.array(dtype=wp.float32, ndim=3), L: wp.array(dtype=wp.float32, ndim=3)):
        w = wp.tid()
        a = wp.tile_load(E[w], shape=(K, K), storage="shared")
        wp.tile_cholesky_inplace(a)
        wp.tile_store(L[w], a)

    return tile_cholesky


def _make_tile_blocked_solve_kernels(K: int, NB: int):
    """L⁻¹ and E⁻¹ in column blocks of width NB, one block per (world, column block).
    Each launch needs one K x K tile and one K x NB tile."""

    @wp.kernel(module="unique", enable_backward=False)
    def tile_lower_inverse(
        L: wp.array(dtype=wp.float32, ndim=3),
        I: wp.array(dtype=wp.float32, ndim=2),
        Linv: wp.array(dtype=wp.float32, ndim=3),
    ):
        w, blk = wp.tid()
        a = wp.tile_load(L[w], shape=(K, K), storage="shared")
        x = wp.tile_load(I, shape=(K, NB), offset=(0, blk * NB), storage="shared")
        wp.tile_lower_solve_inplace(a, x)
        wp.tile_store(Linv[w], x, offset=(0, blk * NB))

    @wp.kernel(module="unique", enable_backward=False)
    def tile_einv(
        L: wp.array(dtype=wp.float32, ndim=3),
        Linv: wp.array(dtype=wp.float32, ndim=3),
        Einv: wp.array(dtype=wp.float32, ndim=3),
    ):
        w, blk = wp.tid()
        a = wp.tile_load(L[w], shape=(K, K), storage="shared")
        x = wp.tile_load(Linv[w], shape=(K, NB), offset=(0, blk * NB), storage="shared")
        wp.tile_upper_solve_inplace(wp.tile_transpose(a), x)
        wp.tile_store(Einv[w], x, offset=(0, blk * NB))

    return tile_lower_inverse, tile_einv


def _make_global_blocked_kernels(B: int):
    """Blocked tile Cholesky and L⁻¹ for k too large for a k x k tile: E and L stay in global
    memory and are processed in B x B tiles, one block per world (Cholesky) or per (world,
    column block) (L⁻¹). The block count nb = k / B is a runtime argument: with a constant
    trip count <= 16 Warp unrolls the nested block loops, and NVRTC then takes tens of
    minutes to compile the kernel. Only the lower block triangle of L and L⁻¹ is written."""

    @wp.kernel(module="unique", enable_backward=False)
    def blocked_cholesky(E: wp.array(dtype=wp.float32, ndim=3), L: wp.array(dtype=wp.float32, ndim=3), nb: int):
        w = wp.tid()
        for kb in range(nb):
            k = kb * B
            a = wp.tile_load(E[w], shape=(B, B), offset=(k, k), storage="shared")
            for jb in range(kb):
                l = wp.tile_load(L[w], shape=(B, B), offset=(k, jb * B))
                wp.tile_matmul(l, wp.tile_transpose(l), a, alpha=-1.0)
            lkk = wp.tile_cholesky(a)
            wp.tile_store(L[w], lkk, offset=(k, k))
            for ib in range(kb + 1, nb):
                i = ib * B
                aik = wp.tile_load(E[w], shape=(B, B), offset=(i, k), storage="shared")
                for jb in range(kb):
                    l1 = wp.tile_load(L[w], shape=(B, B), offset=(i, jb * B))
                    l2 = wp.tile_load(L[w], shape=(B, B), offset=(k, jb * B))
                    wp.tile_matmul(l1, wp.tile_transpose(l2), aik, alpha=-1.0)
                t = wp.tile_transpose(aik)
                wp.tile_lower_solve_inplace(lkk, t)
                wp.tile_store(L[w], wp.tile_transpose(t), offset=(i, k))

    @wp.kernel(module="unique", enable_backward=False)
    def blocked_lower_inverse(
        L: wp.array(dtype=wp.float32, ndim=3),
        I: wp.array(dtype=wp.float32, ndim=2),
        Linv: wp.array(dtype=wp.float32, ndim=3),
        nb: int,
    ):
        w, cb = wp.tid()
        c = cb * B
        for ib in range(cb, nb):
            i = ib * B
            rhs = wp.tile_load(I, shape=(B, B), offset=(i, c), storage="shared")
            for jb in range(cb, ib):
                l = wp.tile_load(L[w], shape=(B, B), offset=(i, jb * B))
                x = wp.tile_load(Linv[w], shape=(B, B), offset=(jb * B, c))
                wp.tile_matmul(l, x, rhs, alpha=-1.0)
            lii = wp.tile_load(L[w], shape=(B, B), offset=(i, i), storage="shared")
            wp.tile_lower_solve_inplace(lii, rhs)
            wp.tile_store(Linv[w], rhs, offset=(i, c))

    @wp.kernel(module="unique", enable_backward=False)
    def blocked_triangular_solve(
        L: wp.array(dtype=wp.float32, ndim=3),
        t: wp.array(dtype=wp.float32, ndim=3),
        s: wp.array(dtype=wp.float32, ndim=3),
        nb: int,
    ):
        """s = L⁻ᵀ (L⁻¹ t) by forward and back substitution, one block per world. t and s have
        shape (N_w, k, 1). Reads only the lower triangle of L."""
        w = wp.tid()
        for ib in range(nb):                       # L z = t
            i = ib * B
            x = wp.tile_load(t[w], shape=(B, 1), offset=(i, 0), storage="shared")
            for jb in range(ib):
                l = wp.tile_load(L[w], shape=(B, B), offset=(i, jb * B))
                zj = wp.tile_load(s[w], shape=(B, 1), offset=(jb * B, 0))
                wp.tile_matmul(l, zj, x, alpha=-1.0)
            lii = wp.tile_load(L[w], shape=(B, B), offset=(i, i), storage="shared")
            wp.tile_lower_solve_inplace(lii, x)
            wp.tile_store(s[w], x, offset=(i, 0))
        for kk in range(nb):                       # Lᵀ s = z
            ib = nb - 1 - kk
            i = ib * B
            x = wp.tile_load(s[w], shape=(B, 1), offset=(i, 0), storage="shared")
            for jb in range(ib + 1, nb):
                l = wp.tile_load(L[w], shape=(B, B), offset=(jb * B, i))
                xj = wp.tile_load(s[w], shape=(B, 1), offset=(jb * B, 0))
                wp.tile_matmul(wp.tile_transpose(l), xj, x, alpha=-1.0)
            lii = wp.tile_load(L[w], shape=(B, B), offset=(i, i), storage="shared")
            wp.tile_upper_solve_inplace(wp.tile_transpose(lii), x)
            wp.tile_store(s[w], x, offset=(i, 0))

    return blocked_cholesky, blocked_lower_inverse, blocked_triangular_solve


def _mathdx_enabled() -> bool:
    try:
        return bool(wp._src.context.runtime.core.wp_is_mathdx_enabled())
    except AttributeError:
        return False


@wp.kernel
def _einv_apply_kernel(
    Einv: wp.array(dtype=wp.float32, ndim=3),
    t: wp.array(dtype=wp.float32, ndim=2),
    s: wp.array(dtype=wp.float32, ndim=2),
):
    """s = E⁻¹ t."""
    world_idx, a = wp.tid()
    v = float(0.0)
    for b in range(t.shape[1]):
        v += Einv[world_idx, a, b] * t[world_idx, b]
    s[world_idx, a] = v


@wp.kernel
def _gather_rows_kernel(
    rows: wp.array(dtype=wp.int32, ndim=2),
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
    v: wp.array(dtype=wp.float32, ndim=2),
    t: wp.array(dtype=wp.float32, ndim=2),
):
    """t = v_S (Zᵀ v)."""
    world_idx, a = wp.tid()
    value = float(0.0)
    if _row_used(world_idx, a, rows, constraint_active_mask):
        value = v[world_idx, rows[world_idx, a]]
    t[world_idx, a] = value


@wp.kernel
def _residual_rows_kernel(
    tb: wp.array(dtype=wp.float32, ndim=2),
    AZt: wp.array(dtype=wp.float32, ndim=3),
    x: wp.array(dtype=wp.float32, ndim=2),
    t: wp.array(dtype=wp.float32, ndim=2),
):
    """t = Zᵀ b − (AZ)ᵀ x."""
    world_idx, a = wp.tid()
    value = tb[world_idx, a]
    for i in range(x.shape[1]):
        value -= AZt[world_idx, a, i] * x[world_idx, i]
    t[world_idx, a] = value


@wp.kernel
def _project_kernel(
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
    AZt: wp.array(dtype=wp.float32, ndim=3),
    s: wp.array(dtype=wp.float32, ndim=2),
    v: wp.array(dtype=wp.float32, ndim=2),
    vec_y: wp.array(dtype=wp.float32, ndim=2),
    alpha: float,
    beta: float,
    out_vec_z: wp.array(dtype=wp.float32, ndim=2),
):
    """z = beta*y + alpha*(v − AZ s)."""
    world_idx, i = wp.tid()
    value = float(0.0)
    if constraint_active_mask[world_idx, i] > 0.0:
        value = v[world_idx, i]
        for a in range(s.shape[1]):
            value -= AZt[world_idx, a, i] * s[world_idx, a]
    res = alpha * value
    if beta != 0.0:
        res += beta * vec_y[world_idx, i]
    out_vec_z[world_idx, i] = res


@wp.kernel
def _scatter_add_rows_kernel(
    rows: wp.array(dtype=wp.int32, ndim=2),
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
    s: wp.array(dtype=wp.float32, ndim=2),
    x: wp.array(dtype=wp.float32, ndim=2),
):
    """x += Z s."""
    world_idx, a = wp.tid()
    if _row_used(world_idx, a, rows, constraint_active_mask):
        x[world_idx, rows[world_idx, a]] += s[world_idx, a]


@wp.kernel
def _linv_az_kernel(
    in_S: wp.array(dtype=wp.int32, ndim=2),
    Linv: wp.array(dtype=wp.float32, ndim=3),
    AZt: wp.array(dtype=wp.float32, ndim=3),
    Y: wp.array(dtype=wp.float32, ndim=3),
):
    """Y[c, i] = (L⁻¹ A[S, i])_c for the rows i outside S."""
    world_idx, c, i = wp.tid()
    v = float(0.0)
    if in_S[world_idx, i] == 0:
        for p in range(c + 1):
            v += Linv[world_idx, c, p] * AZt[world_idx, p, i]
    Y[world_idx, c, i] = v


@wp.kernel
def _schur_inv_diag_kernel(
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
    in_S: wp.array(dtype=wp.int32, ndim=2),
    diag: wp.array(dtype=wp.float32, ndim=2),
    Y: wp.array(dtype=wp.float32, ndim=3),
    P_inv_diag: wp.array(dtype=wp.float32, ndim=2),
):
    """1 / diag(A_F)_i with diag(A_F)_i = A_ii − ‖L⁻¹ A[S, i]‖²; rows in S keep diag(A)."""
    world_idx, i = wp.tid()
    if constraint_active_mask[world_idx, i] == 0.0:
        return
    d = diag[world_idx, i]
    if in_S[world_idx, i] == 0:
        sq = float(0.0)
        for c in range(Y.shape[1]):
            sq += Y[world_idx, c, i] * Y[world_idx, c, i]
        # Rounding can push the Schur diagonal below zero for nearly dependent rows.
        d = wp.max(d - sq, 1.0e-6 * d)
    P_inv_diag[world_idx, i] = 1.0 / (d + 1.0e-6)


@wp.kernel
def _schur_diag_kernel(
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
    in_S: wp.array(dtype=wp.int32, ndim=2),
    diag: wp.array(dtype=wp.float32, ndim=2),
    Y: wp.array(dtype=wp.float32, ndim=3),
    d: wp.array(dtype=wp.float32, ndim=2),
):
    """d_i = diag(A_F)_i = A_ii − ‖L⁻¹ A[S, i]‖² on active rows outside S, 0 elsewhere."""
    world_idx, i = wp.tid()
    v = float(0.0)
    if constraint_active_mask[world_idx, i] > 0.0 and in_S[world_idx, i] == 0:
        v = diag[world_idx, i]
        for c in range(Y.shape[1]):
            v -= Y[world_idx, c, i] * Y[world_idx, c, i]
    d[world_idx, i] = v


@wp.func
def _pivot_rho(
    world_idx: int,
    i: int,
    first_candidate: int,
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
    in_S: wp.array(dtype=wp.int32, ndim=2),
    C_values: wp.array(dtype=wp.float32, ndim=2),
    regularization: float,
    d: wp.array(dtype=wp.float32, ndim=2),
) -> float:
    """Schur-updated stiffness ratio (d_i − c_i) / c_i, c = C + regularization, of a
    candidate row (active contact row outside S); −1 for every other row."""
    if i < first_candidate or constraint_active_mask[world_idx, i] == 0.0 or in_S[world_idx, i] != 0:
        return -1.0
    c = C_values[world_idx, i] + regularization
    return (d[world_idx, i] - c) / c


@wp.kernel
def _pivot_max_kernel(
    m: int,
    first_candidate: int,
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
    in_S: wp.array(dtype=wp.int32, ndim=2),
    C_values: wp.array(dtype=wp.float32, ndim=2),
    regularization: float,
    d: wp.array(dtype=wp.float32, ndim=2),
    best_rho: wp.array(dtype=wp.float32, ndim=2),
):
    """best_rho[m] = max(tau, max_i rho_i); best_rho starts at tau."""
    world_idx, i = wp.tid()
    rho = _pivot_rho(world_idx, i, first_candidate, constraint_active_mask, in_S, C_values, regularization, d)
    if rho > best_rho[world_idx, m]:
        wp.atomic_max(best_rho, world_idx, m, rho)


@wp.kernel
def _pivot_argmax_kernel(
    m: int,
    first_candidate: int,
    tau: float,
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
    in_S: wp.array(dtype=wp.int32, ndim=2),
    C_values: wp.array(dtype=wp.float32, ndim=2),
    regularization: float,
    d: wp.array(dtype=wp.float32, ndim=2),
    best_rho: wp.array(dtype=wp.float32, ndim=2),
    best_idx: wp.array(dtype=wp.int32, ndim=2),
):
    """best_idx[m] = the smallest row with rho_i = best_rho[m] >= tau; stays N_c if none."""
    world_idx, i = wp.tid()
    rho = _pivot_rho(world_idx, i, first_candidate, constraint_active_mask, in_S, C_values, regularization, d)
    if rho >= tau and rho == best_rho[world_idx, m]:
        wp.atomic_min(best_idx, world_idx, m, i)


@wp.kernel
def _pivot_column_kernel(
    m: int,
    slot: int,
    best_idx: wp.array(dtype=wp.int32, ndim=2),
    J_values: wp.array(dtype=wp.spatial_vector, ndim=3),
    constraint_body_idx: wp.array(dtype=wp.int32, ndim=3),
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
    C_values: wp.array(dtype=wp.float32, ndim=2),
    body_inv_mass: wp.array(dtype=wp.float32, ndim=2),
    world_inv_inertia: wp.array(dtype=wp.mat33, ndim=2),
    regularization: float,
    rows: wp.array(dtype=wp.int32, ndim=2),
    in_S: wp.array(dtype=wp.int32, ndim=2),
    d: wp.array(dtype=wp.float32, ndim=2),
    AZt: wp.array(dtype=wp.float32, ndim=3),
    Y: wp.array(dtype=wp.float32, ndim=3),
    L: wp.array(dtype=wp.float32, ndim=3),
):
    """One step of the pivoted Cholesky: adds the pivot p = best_idx[m] to S at `slot`.

    AZt[slot] = A[:, p];  l_i = (A_ip − Σ_{c<slot} Y[c, i] Y[c, p]) / sqrt(d_p) on the rows
    outside S, stored as Y[slot] = (L⁻¹ A[S, :])_slot;  d_i −= l_i²;  row `slot` of L =
    (Y[0:slot, p], sqrt(d_p)), which extends the factor of A_SS. Without a pivot the slot
    keeps row −1, the zero AZt column and the identity row of L from the joint/control factor.
    """
    world_idx, i = wp.tid()
    p = best_idx[world_idx, m]
    if p >= d.shape[1]:
        return
    dp = wp.sqrt(d[world_idx, p])  # not written by this launch: thread p leaves d_p as is
    a = float(0.0)
    if constraint_active_mask[world_idx, i] > 0.0:
        a = _row_coupling(world_idx, i, p, J_values, constraint_body_idx, body_inv_mass, world_inv_inertia)
        if i == p:
            a += C_values[world_idx, p] + regularization
    AZt[world_idx, slot, i] = a
    l = float(0.0)
    if i == p:
        rows[world_idx, slot] = p
        in_S[world_idx, p] = 1
        for c in range(slot):
            L[world_idx, slot, c] = Y[world_idx, c, p]
        L[world_idx, slot, slot] = dp
    elif constraint_active_mask[world_idx, i] > 0.0 and in_S[world_idx, i] == 0:
        v = a
        for c in range(slot):
            v -= Y[world_idx, c, i] * Y[world_idx, c, p]
        l = v / dp
        d[world_idx, i] = d[world_idx, i] - l * l
    Y[world_idx, slot, i] = l


@wp.kernel(enable_backward=False)
def _active_contact_rows_kernel(
    first_candidate: int,
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
    n_active: wp.array(dtype=wp.int32),
    active_rows: wp.array(dtype=wp.int32, ndim=2),
):
    """active_rows[0:n_active] = the active contact rows in ascending order."""
    world_idx, a = wp.tid()
    i = first_candidate + a
    if constraint_active_mask[world_idx, i] == 0.0:
        return
    rank = int(0)
    for j in range(first_candidate, i):
        if constraint_active_mask[world_idx, j] > 0.0:
            rank += 1
    active_rows[world_idx, rank] = i
    wp.atomic_max(n_active, world_idx, rank + 1)


# Threads per row of G in _schur_block_kernel; each handles every SCHUR_BLOCK_THREADS-th column.
# One thread per allocated pair would be 38M threads at 64 worlds, nearly all of them idle.
SCHUR_BLOCK_THREADS = 16


@wp.kernel(enable_backward=False)
def _schur_block_kernel(
    n_fixed: int,
    n_active: wp.array(dtype=wp.int32),
    active_rows: wp.array(dtype=wp.int32, ndim=2),
    J_values: wp.array(dtype=wp.spatial_vector, ndim=3),
    constraint_body_idx: wp.array(dtype=wp.int32, ndim=3),
    body_inv_mass: wp.array(dtype=wp.float32, ndim=2),
    world_inv_inertia: wp.array(dtype=wp.mat33, ndim=2),
    Y: wp.array(dtype=wp.float32, ndim=3),
    G: wp.array(dtype=wp.float32, ndim=3),
):
    """G[a, b] = (A_F)[active_rows[a], active_rows[b]] for a != b, with the joint/control rows
    eliminated: A_ij − Σ_c Y[c, i] Y[c, j]. The diagonal is not written (see schur_d)."""
    world_idx, a, offset = wp.tid()
    if a >= n_active[world_idx]:
        return
    i = active_rows[world_idx, a]
    for b in range(offset, a, SCHUR_BLOCK_THREADS):
        j = active_rows[world_idx, b]
        v = _row_coupling(world_idx, i, j, J_values, constraint_body_idx, body_inv_mass, world_inv_inertia)
        for c in range(n_fixed):
            v -= Y[world_idx, c, i] * Y[world_idx, c, j]
        G[world_idx, a, b] = v
        G[world_idx, b, a] = v


# Greedy Kaporin search of one world by one thread block (CUDA only). Row a of G belongs to
# thread a % T, which reads and writes only G[:, a]; G[b, a] of all threads are contiguous.
# d[a] = current Schur diagonal, -1 once a is picked; col = pivot column l of the last pick.
# G[p, a] is not changed any more after the round that picks p (col[p] = 0 from then on), so
# the entries of L between two picks are read back from G.
_KAPORIN_SEARCH_SNIPPET = """
    __shared__ float d[@CAP@], c[@CAP@], col[@CAP@];
    __shared__ unsigned long long best;
    const int N = n_active.data[w];
    const int T = blockDim.x;
    float* g = wp::address(G, w, 0, 0);
    const int* row = wp::address(active_rows, w, 0);

    for (int a = t; a < N; a += T) {
        c[a] = *wp::address(C_values, w, row[a]) + regularization;
        d[a] = fmaxf(*wp::address(schur_d, w, row[a]), c[a]);
    }
    int p = -1;
    for (int m = 0; m < max_rows; ++m) {
        if (t == 0) best = 0ull;
        __syncthreads();
        for (int a = t; a < N; a += T) {
            if (d[a] < 0.f) continue;
            // gain = -sum_b log(1 - s_ab^2); the log is taken of 4 factors at a time
            float gain = 0.f, prod = 1.f;
            int count = 0;
            for (int b = 0; b < N; ++b) {
                float v = g[b * @CAP@ + a];
                if (p >= 0) {
                    v -= col[a] * col[b];
                    g[b * @CAP@ + a] = v;
                }
                if (b == a || d[b] < 0.f) continue;
                prod *= 1.f - fminf(v / d[a] * (v / d[b]), 0.9999999f);
                if (++count == 4) { gain -= logf(prod); prod = 1.f; count = 0; }
            }
            gain -= logf(prod);
            if (gain > 0.f && d[a] >= (1.f + min_rho) * c[a])
                atomicMax(&best, ((unsigned long long)__float_as_uint(gain) << 32) | (unsigned)(N - a));
        }
        __syncthreads();
        if (best == 0ull) break;
        p = N - (int)(best & 0xffffffffull);
        const float l_pp = sqrtf(d[p]);
        __syncthreads();
        if (t == p % T) {
            const int slot = n_fixed + m;
            for (int k = 0; k < n_fixed; ++k) *wp::address(L, w, slot, k) = *wp::address(Y, w, k, row[p]);
            for (int k = 0; k < m; ++k)
                *wp::address(L, w, slot, n_fixed + k) =
                    g[picked.data[w * max_rows + k] * @CAP@ + p] / *wp::address(L, w, n_fixed + k, n_fixed + k);
            *wp::address(L, w, slot, slot) = l_pp;
            *wp::address(rows, w, slot) = row[p];
            picked.data[w * max_rows + m] = p;
        }
        for (int a = t; a < N; a += T) {
            col[a] = (d[a] < 0.f || a == p) ? 0.f : g[p * @CAP@ + a] / l_pp;
        }
        __syncthreads();
        for (int a = t; a < N; a += T) {
            if (a == p) d[a] = -1.f;
            else if (d[a] >= 0.f) d[a] = fmaxf(d[a] - col[a] * col[a], c[a]);
        }
        __syncthreads();
    }
"""

# A row is picked only while its Schur diagonal d >= (1 + KAPORIN_MIN_RHO) c. A row with d = c
# is coupled to nothing that is left, and the bound keeps every pivot positive.
KAPORIN_MIN_RHO = 1.0e-3
# Threads per world of the search.
KAPORIN_BLOCK_DIM = 256


def _make_kaporin_search_kernel(cap: int):
    """Kernel of the greedy Kaporin search for up to `cap` candidate rows; see
    RowDeflation._select_kaporin_rows."""

    @wp.func_native(_KAPORIN_SEARCH_SNIPPET.replace("@CAP@", str(cap)))
    def kaporin_search_native(
        w: int,
        t: int,
        n_fixed: int,
        max_rows: int,
        min_rho: float,
        regularization: float,
        n_active: wp.array(dtype=wp.int32),
        active_rows: wp.array(dtype=wp.int32, ndim=2),
        C_values: wp.array(dtype=wp.float32, ndim=2),
        schur_d: wp.array(dtype=wp.float32, ndim=2),
        Y: wp.array(dtype=wp.float32, ndim=3),
        G: wp.array(dtype=wp.float32, ndim=3),
        picked: wp.array(dtype=wp.int32, ndim=2),
        rows: wp.array(dtype=wp.int32, ndim=2),
        L: wp.array(dtype=wp.float32, ndim=3),
    ): ...

    @wp.kernel(module="unique", enable_backward=False)
    def kaporin_search(
        n_fixed: int,
        max_rows: int,
        min_rho: float,
        regularization: float,
        n_active: wp.array(dtype=wp.int32),
        active_rows: wp.array(dtype=wp.int32, ndim=2),
        C_values: wp.array(dtype=wp.float32, ndim=2),
        schur_d: wp.array(dtype=wp.float32, ndim=2),
        Y: wp.array(dtype=wp.float32, ndim=3),
        G: wp.array(dtype=wp.float32, ndim=3),
        picked: wp.array(dtype=wp.int32, ndim=2),
        rows: wp.array(dtype=wp.int32, ndim=2),
        L: wp.array(dtype=wp.float32, ndim=3),
    ):
        w, t = wp.tid()
        kaporin_search_native(w, t, n_fixed, max_rows, min_rho, regularization, n_active, active_rows, C_values,
                              schur_d, Y, G, picked, rows, L)

    return kaporin_search


class RowDeflation:
    """Shared state of unit-vector deflation on the row set S.

    S = the first `num_fixed_rows` rows (joint + control) followed by either the
    `strength_rows` contact rows with the highest `row_score` ("strength": strength
    of connection, "rho": raw stiffness ratio) or chosen one by one by the greedy Kaporin
    search ("kaporin", CUDA only), or up to
    `max_pivots` contact rows chosen by the rho-pivoted Cholesky (DPCR with
    rho-pivoted Cholesky), and by the padding slots of `padded_size`, which are never
    used. A slot of S that is unused (padding, no candidate left, or an inactive row)
    gets an identity column in E and a zero column in AZ, so E stays SPD and the slot
    has no effect.
    """

    def __init__(self, engine, num_fixed_rows: int, strength_rows: int, regularization: float,
                 einv_mode: str = "auto", max_pivots: int = 0, rho_tau: float = 1e2,
                 row_score: str = "strength"):
        self.engine = engine
        self.num_fixed_rows = num_fixed_rows
        self.strength_rows = strength_rows
        self.row_score = row_score
        self.max_pivots = max_pivots
        self.rho_tau = rho_tau
        self.regularization = regularization

        self.kaporin = row_score == "kaporin" and strength_rows > 0
        if self.kaporin and not engine.device.is_cuda:
            raise ValueError(f"linear.deflation_row_score='kaporin' needs a CUDA device, got {engine.device}")

        dims = engine.dims
        self.rows = engine.data.deflation_rows
        self.L = engine.data.deflation_L
        self.k = self.rows.shape[1]
        assert strength_rows == 0 or max_pivots == 0
        assert self.k >= num_fixed_rows + strength_rows + max_pivots and self.k > 0

        shape_k = (dims.N_w, self.k)
        with wp.ScopedDevice(engine.device):
            self.AZt = wp.zeros((dims.N_w, self.k, dims.N_c), dtype=wp.float32)
            self.Y = wp.zeros((dims.N_w, self.k, dims.N_c), dtype=wp.float32)
            self.Linv = wp.zeros((dims.N_w, self.k, self.k), dtype=wp.float32)
            self.Einv = wp.zeros((dims.N_w, self.k, self.k), dtype=wp.float32)
            self.diag = wp.zeros((dims.N_w, dims.N_c), dtype=wp.float32)
            self.score = wp.zeros((dims.N_w, dims.N_c), dtype=wp.float32)
            self.in_S = wp.zeros((dims.N_w, dims.N_c), dtype=wp.int32)
            self.tb = wp.zeros(shape_k, dtype=wp.float32)
            self.t = wp.zeros(shape_k, dtype=wp.float32)
            self.s = wp.zeros(shape_k, dtype=wp.float32)
            self.factor_failure = wp.zeros((dims.N_w,), dtype=wp.int32)
            self.any_failure = wp.zeros((1,), dtype=wp.int32)
            # 1 for a world whose strength rows were dropped in the last refactor (see update)
            self.strength_dropped = wp.zeros((dims.N_w,), dtype=wp.int32)
            if max_pivots > 0 or self.kaporin:
                self.schur_d = wp.zeros((dims.N_w, dims.N_c), dtype=wp.float32)
            if self.kaporin:
                cap = dims.N_c - num_fixed_rows
                self.n_active = wp.zeros((dims.N_w,), dtype=wp.int32)
                self.active_rows = wp.zeros((dims.N_w, cap), dtype=wp.int32)
                self.G = wp.zeros((dims.N_w, cap, cap), dtype=wp.float32)
                self.picked = wp.zeros((dims.N_w, strength_rows), dtype=wp.int32)
                self._kaporin_search = _make_kaporin_search_kernel(cap)
            if max_pivots > 0:
                self.best_rho = wp.zeros((dims.N_w, max_pivots), dtype=wp.float32)
                self.best_idx = wp.zeros((dims.N_w, max_pivots), dtype=wp.int32)
        self._init_factorization(engine.device)
        if einv_mode == "triangular" and self._tile_solve is None and self._blocked_solve is None:
            raise ValueError(f"deflation einv_mode 'triangular' is not available for k = {self.k} on "
                             f"{engine.device} (needs CUDA, libmathdx, and a k x k + k tile in shared memory "
                             f"or a k that divides into blocks)")
        if einv_mode != "auto":
            self.einv_mode = einv_mode

    # Bytes of shared memory kept free for what Warp and libmathdx need besides the tiles.
    # Without it k = 128 on a 64 KB device configures the kernel at the limit, fails, and
    # silently returns a wrong factor.
    _SMEM_MARGIN = 1024

    @classmethod
    def padded_size(cls, k: int, device) -> int:
        """Number of slots to allocate for k rows in S: k rounded up to a multiple of 8 where
        the tile kernels are used. libmathdx can be very slow for other sizes: on an RTX 3090
        the k = 105 triangular inverse takes 1.68 ms (128 threads), k = 104 takes 0.05 ms.
        k is kept if only the padding would push the triangular solve out of shared memory
        (k = 153 ... 157 on the 3090)."""
        if not (device.is_cuda and _mathdx_enabled()):
            return k
        K = -(-k // 8) * 8
        limit = device.max_shared_memory_per_block - cls._SMEM_MARGIN
        if 4 * (k * k + k) <= limit < 4 * (K * K + K):
            return k
        return K

    def _init_factorization(self, device):
        """Chooses how E is factored and inverted, from the shared memory of the device:

            "tile"            one tile kernel per world: E -> L, L⁻¹, E⁻¹ (two k x k tiles)
            "tile_blocked"    tile Cholesky, then L⁻¹ and E⁻¹ in column blocks of width NB
            "global_blocked"  no k x k tile fits: E, L, L⁻¹ in global memory, factored and
                              inverted in B x B tiles (B = the largest divisor of k up to 64);
                              E⁻¹ = L⁻ᵀ L⁻¹ by the dense kernel. On an RTX 3090 the MARV
                              (k = 312) factor takes 0.5 ms instead of 6.2 ms with "loop".
            "loop"            one launch per column of L and per row of L⁻¹ (any k)

        `factor_mode` may be set to "loop" afterwards (e.g. for A/B timing).

        And how E⁻¹ is applied (`einv_mode`, may also be changed afterwards):

            "triangular"    s = L⁻ᵀ (L⁻¹ t), one tile kernel per world (a k x k and a k tile);
                            works with the L of every factor_mode; E⁻¹ is not built. With
                            "global_blocked" the same substitution runs in B x B tiles from
                            global memory; only used when einv_mode asks for "triangular"
            "explicit"      s = E⁻¹ t with the dense E⁻¹ = L⁻ᵀ L⁻¹ built by `_factor`

        Default "triangular" wherever its kernel fits: forward/back substitution is backward
        stable, while the explicit float32 E⁻¹ leaves a residual of up to cond(E)·ε. On the
        12-link chain (cond(E) ≈ 2.4e5) the median relative residual of s is 3e-7 instead of
        5e-5. Without the tile kernel (CPU, no libmathdx, k x k + k too large; this includes
        every "global_blocked" and "loop" case on a CUDA device) E⁻¹ stays explicit: a blocked
        triangular solve from global memory took 180 us per application at k = 312 (RTX
        3090), the explicit product 25 us, and PCR applies E⁻¹ once per iteration.
        """
        k, f = self.k, 4  # float32
        self.factor_mode, self._nb = "loop", 0
        self.einv_mode, self._tile_solve, self._blocked_solve = "explicit", None, None
        limit = device.max_shared_memory_per_block - self._SMEM_MARGIN if device.is_cuda else 0
        if device.is_cuda and _mathdx_enabled():
            if 2 * f * k * k <= limit:
                self.factor_mode = "tile"
            elif f * k * k <= limit:
                nb = next((nb for nb in range(k, 0, -1) if k % nb == 0 and f * (k * k + k * nb) <= limit), 0)
                if nb > 0:
                    self.factor_mode, self._nb = "tile_blocked", nb
            else:
                # Block size: the largest proper divisor of k up to 64. Measured at W = 1 on an
                # RTX 3090: k = 312 Cholesky + L⁻¹ 0.52 ms with B = 52 (B = 24: 0.70, 26: 1.4),
                # k = 320 0.50 ms with B = 64 (B = 40: 0.46, 32: 0.75); 128 threads beat 256.
                B = next((b for b in range(min(64, k - 1), 7, -1) if k % b == 0), 0)
                if B > 0 and 3 * f * B * B <= limit:
                    self.factor_mode, self._block = "global_blocked", B
            if f * (k * k + k) <= limit:
                self.einv_mode = "triangular"
                self._tile_solve = _make_tile_triangular_solve_kernel(k)
                # Measured on an RTX 3090 (W = 1, k = 16 ... 140): with 32 threads the solve takes
                # 1.5-2x less than with 64-256 for 32 < k <= 88 (k = 72: 8.3 vs 18 us) and for
                # larger k divisible by 8 (k = 120: 16 vs 31 us); for other k > 88 it is up to 2x
                # slower than 256 (k = 127: 66 vs 34 us). For k <= 32 all are within 1 us.
                self._block_dim_solve = 32 if k > 32 and (k <= 88 or k % 8 == 0) else 256
        if self.factor_mode == "loop":
            return

        # Threads per block, measured on a GTX 1650 (k = 18 ... 120). libmathdx is very
        # sensitive to it: the k = 120 Cholesky takes 32 us with 256 threads and 810 us
        # with 128; the solves are fastest with 128 (64 for k <= 32).
        self._block_dim = 64 if k <= 32 else 128
        self._block_dim_cholesky = 256
        with wp.ScopedDevice(device):
            self.E = wp.zeros((self.engine.dims.N_w, k, k), dtype=wp.float32)
            self.I = wp.array(np.eye(k, dtype=np.float32), dtype=wp.float32)
        if self.factor_mode == "tile":
            # keyed by "build E⁻¹ too" (einv_mode "explicit")
            self._tile_factor = {e: _make_tile_factor_kernel(k, e) for e in (True, False)}
            self._tile_inverse = {e: _make_tile_inverse_kernel(k, e) for e in (True, False)}
        elif self.factor_mode == "global_blocked":
            self._block_dim = 128
            self._blocked_cholesky, self._blocked_lower_inverse, self._blocked_solve = (
                _make_global_blocked_kernels(self._block))
        else:
            self._tile_cholesky = _make_tile_cholesky_kernel(k)
            self._tile_lower_inverse, self._tile_einv = _make_tile_blocked_solve_kernels(k, self._nb)

    def _system_inputs(self):
        data, model = self.engine.data, self.engine.ostrich_model
        return [
            data.J_values.full,
            data.constr_body_idx.full,
            data.constr_active_mask.full,
            data.C_values.full,
            model.body_inv_mass,
            data.world_inv_inertia,
        ]

    def update(self, refactor: bool = True):
        """Rebuild S, AZ, the factor of A_SS (and E⁻¹) for the current linear system.

        refactor=False keeps S and the factor currently in EngineData (e.g. loaded
        from the TrajectoryBuffer) and only rebuilds AZ, L⁻¹ (and E⁻¹) from that factor.
        With max_pivots > 0 or the Kaporin search the joint/control rows are factored first
        and the pivots extend that factor row by row (`_select_pivots`, `_select_kaporin_rows`).
        The factor, L⁻¹ and E⁻¹ come from `_factor` (see `_init_factorization`);
        E⁻¹ is built and applied as a dense product only with einv_mode "explicit".
        """
        dims, dev = self.engine.dims, self.engine.device
        J, bidx, mask, C, minv, Iinv = self._system_inputs()

        wp.launch(
            _diag_kernel, dim=(dims.N_w, dims.N_c),
            inputs=[J, bidx, mask, C, minv, Iinv, self.regularization],
            outputs=[self.diag], device=dev,
        )
        if refactor:
            wp.launch(_init_rows_kernel, dim=(dims.N_w, self.k), inputs=[self.num_fixed_rows], outputs=[self.rows],
                      device=dev)
            if self.strength_rows > 0 and self.row_score == "rho":
                wp.launch(_rho_score_kernel, dim=(dims.N_w, dims.N_c),
                          inputs=[self.num_fixed_rows, mask, C, self.regularization, self.diag],
                          outputs=[self.score], device=dev)
            elif self.strength_rows > 0 and self.row_score == "strength":
                wp.launch(_init_selection_kernel, dim=(dims.N_w, dims.N_c), inputs=[self.num_fixed_rows, mask],
                          outputs=[self.score], device=dev)
                wp.launch(
                    _strength_pair_kernel, dim=(dims.N_w, dims.N_c, dims.N_c),
                    inputs=[self.num_fixed_rows, J, bidx, mask, minv, Iinv, self.diag],
                    outputs=[self.score], device=dev,
                )
            if self.strength_rows > 0 and not self.kaporin:
                wp.launch(_select_rows_kernel, dim=(dims.N_w, dims.N_c),
                          inputs=[self.num_fixed_rows, self.strength_rows, self.score],
                          outputs=[self.rows], device=dev)

        self._build_az()
        self._factor(refactor)
        if refactor and self.max_pivots > 0:
            self._select_pivots()
            self._factor(False)  # L⁻¹ (and E⁻¹) of the extended factor
        if refactor and self.kaporin:
            self._select_kaporin_rows()
            self._factor(False)
        elif refactor and self.strength_rows > 0:
            # Hotfix (2026-12-01, docs/deflation-study/to_do.md item 4): strength rows can make
            # A_SS singular in float32 although each is fine alone (e.g. more than 6 contact rows
            # on a robot that the joint/control rows make one rigid body). A world whose factor
            # fails drops its strength rows and is refactored with the joint/control rows only.
            self.any_failure.zero_()
            wp.launch(_any_failure_kernel, dim=dims.N_w, inputs=[self.factor_failure], outputs=[self.any_failure],
                      device=dev)
            wp.capture_if(self.any_failure, on_true=self._drop_strength_rows_and_refactor)

    def _select_pivots(self):
        """DPCR with rho-pivoted Cholesky: greedy pivoted Cholesky on top of the
        joint/control factor in L / L⁻¹. Each round adds the candidate contact row with
        the largest Schur-updated ratio rho_i = (d_i − c_i) / c_i, if it is >= rho_tau,
        and updates the Schur diagonal d. Every pivot has d_p >= (1 + rho_tau) c_p > 0,
        so the extended factor cannot break down. The number of launches is fixed
        (3 per round), so this is CUDA-graph capturable; rounds without a candidate do
        nothing. Leaves rows, in_S, AZt and L for the extended S; L⁻¹ is stale."""
        dims, dev = self.engine.dims, self.engine.device
        J, bidx, mask, C, minv, Iinv = self._system_inputs()
        nf = self.num_fixed_rows
        wp.launch(_linv_az_kernel, dim=(dims.N_w, self.k, dims.N_c), inputs=[self.in_S, self.Linv, self.AZt],
                  outputs=[self.Y], device=dev)
        wp.launch(_schur_diag_kernel, dim=(dims.N_w, dims.N_c), inputs=[mask, self.in_S, self.diag, self.Y],
                  outputs=[self.schur_d], device=dev)
        self.best_rho.fill_(self.rho_tau)
        self.best_idx.fill_(dims.N_c)
        for m in range(self.max_pivots):
            wp.launch(_pivot_max_kernel, dim=(dims.N_w, dims.N_c),
                      inputs=[m, nf, mask, self.in_S, C, self.regularization, self.schur_d],
                      outputs=[self.best_rho], device=dev)
            wp.launch(_pivot_argmax_kernel, dim=(dims.N_w, dims.N_c),
                      inputs=[m, nf, self.rho_tau, mask, self.in_S, C, self.regularization, self.schur_d,
                              self.best_rho],
                      outputs=[self.best_idx], device=dev)
            wp.launch(_pivot_column_kernel, dim=(dims.N_w, dims.N_c),
                      inputs=[m, nf + m, self.best_idx, J, bidx, mask, C, minv, Iinv, self.regularization],
                      outputs=[self.rows, self.in_S, self.schur_d, self.AZt, self.Y, self.L], device=dev)

    def _select_kaporin_rows(self):
        """Greedy Kaporin row search on top of the joint/control factor in L / L⁻¹.

        Of the Jacobi-scaled Schur complement B of the contact rows that are left (unit
        diagonal), log K(B) = −log det B = Σ (λ − 1 − log λ) penalises stiff and soft modes
        alike. Eliminating row r and rescaling lowers it by exactly
        −Σ_b log(1 − s_rb²), s_rb = G_rb / sqrt(d_r d_b). Each round picks the active contact
        row with the largest gain and updates G and d, until strength_rows rows are picked or
        no row with d >= (1 + KAPORIN_MIN_RHO) c has a gain.

        The search is a pivoted Cholesky, so it writes the rows of L of its picks; they need
        no factorization, which could break down in float32. Costs n² work per pick and
        4 (N_c − n_fixed)² bytes per world for G. Leaves rows, in_S, AZt and L for the
        extended S; L⁻¹ is stale."""
        dims, dev = self.engine.dims, self.engine.device
        J, bidx, mask, C, minv, Iinv = self._system_inputs()
        nf, cap = self.num_fixed_rows, self.active_rows.shape[1]
        wp.launch(_linv_az_kernel, dim=(dims.N_w, self.k, dims.N_c), inputs=[self.in_S, self.Linv, self.AZt],
                  outputs=[self.Y], device=dev)
        wp.launch(_schur_diag_kernel, dim=(dims.N_w, dims.N_c), inputs=[mask, self.in_S, self.diag, self.Y],
                  outputs=[self.schur_d], device=dev)
        self.n_active.zero_()
        wp.launch(_active_contact_rows_kernel, dim=(dims.N_w, cap), inputs=[nf, mask],
                  outputs=[self.n_active, self.active_rows], device=dev)
        wp.launch(_schur_block_kernel, dim=(dims.N_w, cap, SCHUR_BLOCK_THREADS),
                  inputs=[nf, self.n_active, self.active_rows, J, bidx, minv, Iinv, self.Y],
                  outputs=[self.G], device=dev)
        wp.launch_tiled(self._kaporin_search, dim=[dims.N_w],
                        inputs=[nf, self.strength_rows, KAPORIN_MIN_RHO, self.regularization, self.n_active,
                                self.active_rows, C, self.schur_d, self.Y, self.G],
                        outputs=[self.picked, self.rows, self.L], block_dim=KAPORIN_BLOCK_DIM, device=dev)
        self._build_az()

    def _build_az(self):
        dims, dev = self.engine.dims, self.engine.device
        J, bidx, mask, C, minv, Iinv = self._system_inputs()
        self.in_S.zero_()
        wp.launch(_mark_rows_kernel, dim=(dims.N_w, self.k), inputs=[self.rows], outputs=[self.in_S], device=dev)
        wp.launch(
            _az_kernel, dim=(dims.N_w, self.k, dims.N_c),
            inputs=[self.rows, J, bidx, mask, C, minv, Iinv, self.regularization],
            outputs=[self.AZt], device=dev,
        )

    def _drop_strength_rows_and_refactor(self):
        dims, dev = self.engine.dims, self.engine.device
        wp.copy(self.strength_dropped, self.factor_failure)
        wp.launch(_drop_strength_rows_kernel, dim=(dims.N_w, self.k), inputs=[self.num_fixed_rows, self.factor_failure],
                  outputs=[self.rows], device=dev)
        self._build_az()
        self._factor(True)

    def _factor(self, refactor: bool):
        """L (if refactor), L⁻¹, and E⁻¹ if einv_mode is "explicit", for the current S and AZ."""
        dims, dev = self.engine.dims, self.engine.device
        mask = self.engine.data.constr_active_mask.full
        explicit = self.einv_mode == "explicit"
        if self.factor_mode == "loop":
            if refactor:
                self.factor_failure.zero_()
                for j in range(self.k):
                    wp.launch(
                        _cholesky_column_kernel, dim=(dims.N_w, self.k),
                        inputs=[j, self.rows, mask, self.AZt], outputs=[self.L, self.factor_failure], device=dev,
                    )
            for i in range(self.k):
                wp.launch(_lower_inverse_row_kernel, dim=(dims.N_w, self.k), inputs=[i, self.L], outputs=[self.Linv],
                          device=dev)
            if explicit:
                wp.launch(_einv_kernel, dim=(dims.N_w, self.k, self.k), inputs=[self.Linv], outputs=[self.Einv],
                          device=dev)
            return

        bd = self._block_dim
        if refactor:
            wp.launch(_assemble_E_kernel, dim=(dims.N_w, self.k, self.k), inputs=[self.rows, mask, self.AZt],
                      outputs=[self.E], device=dev)
        if self.factor_mode == "tile":
            if refactor:
                wp.launch_tiled(self._tile_factor[explicit], dim=[dims.N_w], inputs=[self.E, self.I],
                                outputs=[self.L, self.Linv, self.Einv], block_dim=bd, device=dev)
            else:
                wp.launch_tiled(self._tile_inverse[explicit], dim=[dims.N_w], inputs=[self.L, self.I],
                                outputs=[self.Linv, self.Einv], block_dim=bd, device=dev)
        elif self.factor_mode == "global_blocked":
            nb = self.k // self._block
            if refactor:
                wp.launch_tiled(self._blocked_cholesky, dim=[dims.N_w], inputs=[self.E, self.L, nb],
                                block_dim=bd, device=dev)
            wp.launch_tiled(self._blocked_lower_inverse, dim=[dims.N_w, nb], inputs=[self.L, self.I, self.Linv, nb],
                            block_dim=bd, device=dev)
            if explicit:
                wp.launch(_einv_kernel, dim=(dims.N_w, self.k, self.k), inputs=[self.Linv], outputs=[self.Einv],
                          device=dev)
        else:
            if refactor:
                wp.launch_tiled(self._tile_cholesky, dim=[dims.N_w], inputs=[self.E], outputs=[self.L],
                                block_dim=self._block_dim_cholesky, device=dev)
            blocks = [dims.N_w, self.k // self._nb]
            wp.launch_tiled(self._tile_lower_inverse, dim=blocks, inputs=[self.L, self.I], outputs=[self.Linv],
                            block_dim=bd, device=dev)
            if explicit:
                wp.launch_tiled(self._tile_einv, dim=blocks, inputs=[self.L, self.Linv], outputs=[self.Einv],
                                block_dim=bd, device=dev)
        if refactor:
            self.factor_failure.zero_()
            wp.launch(_check_factor_kernel, dim=(dims.N_w, self.k), inputs=[self.L], outputs=[self.factor_failure],
                      device=dev)

    def schur_inv_diag(self, P_inv_diag: wp.array):
        """Write 1/diag(A_F) (diag(A) on the rows of S) into P_inv_diag."""
        dims, dev = self.engine.dims, self.engine.device
        wp.launch(_linv_az_kernel, dim=(dims.N_w, self.k, dims.N_c), inputs=[self.in_S, self.Linv, self.AZt],
                  outputs=[self.Y], device=dev)
        wp.launch(
            _schur_inv_diag_kernel, dim=(dims.N_w, dims.N_c),
            inputs=[self.engine.data.constr_active_mask.full, self.in_S, self.diag, self.Y],
            outputs=[P_inv_diag], device=dev,
        )

    def _solve_rows(self, t: wp.array) -> wp.array:
        """Returns s = E⁻¹ t, by triangular solves with L or with the explicit E⁻¹ (einv_mode)."""
        if self.einv_mode == "triangular":
            if self._tile_solve is not None:
                wp.launch_tiled(self._tile_solve, dim=[self.engine.dims.N_w], inputs=[self.L, t], outputs=[self.s],
                                block_dim=self._block_dim_solve, device=self.engine.device)
            elif self._blocked_solve is not None:
                shape = (self.engine.dims.N_w, self.k, 1)
                wp.launch_tiled(self._blocked_solve, dim=[self.engine.dims.N_w],
                                inputs=[self.L, t.reshape(shape), self.s.reshape(shape), self.k // self._block],
                                block_dim=self._block_dim, device=self.engine.device)
            else:
                raise ValueError("einv_mode='triangular' needs a tile solve kernel, unavailable on this device/k")
        else:
            wp.launch(_einv_apply_kernel, dim=(self.engine.dims.N_w, self.k), inputs=[self.Einv, t],
                      outputs=[self.s], device=self.engine.device)
        return self.s

    def project(self, v: wp.array, y: wp.array, z: wp.array, alpha: float, beta: float):
        """z = beta*y + alpha*P v with P v = v − AZ E⁻¹ v_S."""
        dims, dev = self.engine.dims, self.engine.device
        mask = self.engine.data.constr_active_mask.full
        wp.launch(_gather_rows_kernel, dim=(dims.N_w, self.k), inputs=[self.rows, mask, v], outputs=[self.t], device=dev)
        s = self._solve_rows(self.t)
        wp.launch(
            _project_kernel, dim=(dims.N_w, dims.N_c),
            inputs=[mask, self.AZt, s, v, y, alpha, beta], outputs=[z], device=dev,
        )

    def project_rhs(self, b: wp.array, Pb: wp.array):
        """Pb = P b; keeps Zᵀ b for `recover`."""
        dims = self.engine.dims
        mask = self.engine.data.constr_active_mask.full
        wp.launch(_gather_rows_kernel, dim=(dims.N_w, self.k), inputs=[self.rows, mask, b], outputs=[self.tb],
                  device=self.engine.device)
        self.project(b, b, Pb, 1.0, 0.0)

    def recover(self, x: wp.array):
        """x ← Q b + Pᵀ x = x + Z E⁻¹ (Zᵀ b − (AZ)ᵀ x), in place."""
        dims, dev = self.engine.dims, self.engine.device
        wp.launch(_residual_rows_kernel, dim=(dims.N_w, self.k), inputs=[self.tb, self.AZt, x], outputs=[self.t],
                  device=dev)
        s = self._solve_rows(self.t)
        wp.launch(
            _scatter_add_rows_kernel, dim=(dims.N_w, self.k),
            inputs=[self.rows, self.engine.data.constr_active_mask.full, s], outputs=[x], device=dev,
        )


class DeflatedSystemOperator(SystemOperator):
    """P A = A − AZ E⁻¹ (AZ)ᵀ, applied as A x followed by the projection."""

    def __init__(self, base: SystemOperator, deflation: RowDeflation):
        super().__init__(data=base.data, device=base.device, regularization=base.regularization)
        self.deflation = deflation
        self._Ax = wp.zeros((base.data.N_w, base.data.N_c), dtype=wp.float32, device=base.device)

    def matvec(self, x, y, z, alpha, beta):
        super().matvec(x, x, self._Ax, 1.0, 0.0)
        self.deflation.project(self._Ax, y, z, alpha, beta)


class DeflationPreconditioner(JacobiPreconditioner):
    """Updates the deflation for the current system, then the Jacobi diagonal:
    diag(A_F) of the Schur complement (schur=True) or diag(A)."""

    def __init__(self, engine, regularization, deflation: RowDeflation, schur: bool):
        super().__init__(engine, regularization)
        self.deflation = deflation
        self.schur = schur

    def update(self, refactor: bool = True):
        self.deflation.update(refactor=refactor)
        if self.schur:
            self.deflation.schur_inv_diag(self._P_inv_diag)
        else:
            super().update()


class DeflatedPCRSolver(PCRSolver):
    """PCR on P A x̃ = P b, then x = Q b + Pᵀ x̃.

    Same call signature as PCRSolver.solve. The engine passes its plain
    SystemOperator; the deflated operator built on it is used for the
    iterations. The stopping test stays relative to ‖b‖, not ‖P b‖; PCR's own
    residual equals the true residual b − A x because P A = A Pᵀ.
    """

    def __init__(self, base_op: SystemOperator, deflation: RowDeflation, max_iters, batch_dim, vec_dim, device):
        super().__init__(max_iters=max_iters, batch_dim=batch_dim, vec_dim=vec_dim, device=device)
        self.base_op = base_op
        self.deflation = deflation
        self.op = DeflatedSystemOperator(base_op, deflation)
        with wp.ScopedDevice(device):
            self.Pb = wp.zeros((batch_dim, vec_dim), dtype=wp.float32)
            self.b_ref_sq = wp.zeros((batch_dim,), dtype=wp.float32)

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
        assert A is self.base_op, "DeflatedPCRSolver deflates the operator it was built on"
        self.tiled_dot.compute(b, b, self.b_ref_sq)
        self.deflation.project_rhs(b, self.Pb)
        super().solve(self.op, self.Pb, x, preconditioner, iters, tol, atol, log, b_ref_sq=self.b_ref_sq)
        self.deflation.recover(x)
