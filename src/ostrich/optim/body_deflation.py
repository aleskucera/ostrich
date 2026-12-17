"""
Stiffness-from-bodies: deflated PCR with Z = [Z₁ | Z₂].

    Z₁   unit vectors of the joint + control rows S (RowDeflation, no contact rows)
    Z₂   MOTIONS columns per body that can touch something. A column belongs to one motion
         (twist) of one body and combines all contact rows of that body.

Why: eliminating S leaves A_F on the contact rows, with diagonal D. A stiff mode (large
eigenvalue of D^-1/2 A_F D^-1/2) is many contact rows pushing the same body the same way, so
it has the form D⁻¹ J_b t, with J_b the contact Jacobian columns of body b and t a twist.
A body has only six independent twists; the MOTIONS stiffest ones are the top eigenvectors of

    L_bᵀ (J_bᵀ D⁻¹ J_b) L_b,    M_b⁻¹ = L_b L_bᵀ,

and with T_b = those twists, scaled so that T_bᵀ J_bᵀ D⁻¹ J_b T_b = I,

    Z₂ = [D⁻¹ J_b T_b]_b.

Z₂ is not made of unit vectors: no contact row leaves the PCR iteration, only these
combinations of rows do.

A Z₂ never needs A. With the 6 x 6 sums over the contact rows r

    S_cb = Σ_r J_rcᵀ d_r⁻¹ J_rb,    Q_cb = Σ_r J_rcᵀ c_r d_r⁻² J_rb

(b ≠ c only for contacts between two moving bodies), and U_cb = M_c⁻¹ S_cb T_b:

    (A Z₂)[r, b]     = Σ_c J_rc U_cb + c_r Z₂[r, b]
    (Z₂ᵀ A Z₂)[a, b] = Σ_c (S_ca T_a)ᵀ U_cb + T_aᵀ Q_ab T_b.

Both stages are applied in turn, P = P₂ P₁: P₁ eliminates S, and P₂ deflates A_F with Z₂ and
the Cholesky factor of E₂ = Z₂ᵀ A_F Z₂ = Z₂ᵀ A Z₂ − WᵀW, W = L₁₁⁻¹ (A Z₂)_S.
"""
import newton
import numpy as np
import warp as wp
from ostrich.mechanics import compute_spatial_momentum

from .deflation import RowDeflation
from .deflation import _make_tile_cholesky_kernel
from .deflation import _make_tile_triangular_solve_kernel
from .deflation import _mathdx_enabled
from .deflation import _project_kernel
from .deflation import _residual_rows_kernel

# Body motions per body in Z₂.
MOTIONS = 3
# Added to the diagonal of E₂ (Z₂ is orthonormal in the D product, so this is relative to the
# scaled A_F). It keeps the float32 Cholesky alive when Z₂ contains very soft directions. The
# solution stays exact: P A = A Pᵀ and the recovery hold for any symmetric approximation of E₂⁻¹.
E_SHIFT = 1.0e-5
# Motions weaker than this fraction of the body's total stiffness are left out (e.g. a body with
# a single contact row has only one).
MOTION_RANK_TOL = 1.0e-5
# Subspace iteration steps for the stiffest motions (see _body_motions_kernel).
SUBSPACE_STEPS = 2

mat63 = wp.types.matrix(shape=(6, MOTIONS), dtype=wp.float32)
motion_vec = wp.types.vector(length=MOTIONS, dtype=wp.float32)


@wp.kernel(enable_backward=False)
def _body_sums_kernel(
    first_row: int,
    J_values: wp.array(dtype=wp.spatial_vector, ndim=3),
    constraint_body_idx: wp.array(dtype=wp.int32, ndim=3),
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
    C_values: wp.array(dtype=wp.float32, ndim=2),
    regularization: float,
    inv_d: wp.array(dtype=wp.float32, ndim=2),
    body_slot: wp.array(dtype=wp.int32),
    S: wp.array(dtype=wp.spatial_matrix, ndim=3),
    Q: wp.array(dtype=wp.spatial_matrix, ndim=3),
):
    """S_cb and Q_cb, one thread per contact row."""
    world_idx, i = wp.tid()
    r = first_row + i
    if constraint_active_mask[world_idx, r] == 0.0:
        return
    w = inv_d[world_idx, r]
    cw = (C_values[world_idx, r] + regularization) * w
    for s in range(2):
        c = constraint_body_idx[world_idx, r, s]
        if c >= 0:
            for t in range(2):
                b = constraint_body_idx[world_idx, r, t]
                if b >= 0:
                    JJ = w * wp.outer(J_values[world_idx, r, s], J_values[world_idx, r, t])
                    wp.atomic_add(S, world_idx, body_slot[c], body_slot[b], JJ)
                    wp.atomic_add(Q, world_idx, body_slot[c], body_slot[b], cw * JJ)


@wp.func
def _inv_mass_factor(inv_mass: float, inv_inertia: wp.mat33) -> wp.spatial_matrix:
    """Lower triangular L with L Lᵀ = M⁻¹ = diag(inv_mass I, inv_inertia)."""
    L = wp.spatial_matrix()
    m = wp.sqrt(inv_mass)
    for i in range(3):
        L[i, i] = m
    for j in range(3):
        d = inv_inertia[j, j]
        for p in range(j):
            d -= L[3 + j, 3 + p] * L[3 + j, 3 + p]
        if d > 0.0:
            d = wp.sqrt(d)
            L[3 + j, 3 + j] = d
            for i in range(j + 1, 3):
                v = inv_inertia[i, j]
                for p in range(j):
                    v -= L[3 + i, 3 + p] * L[3 + j, 3 + p]
                L[3 + i, 3 + j] = v / d
    return L


@wp.func
def _orthonormalise(Y: mat63, eps: float) -> mat63:
    """Gram-Schmidt on the columns of Y; a column with a remainder below eps becomes zero."""
    X = mat63()
    for m in range(MOTIONS):
        y = wp.spatial_vector(Y[0, m], Y[1, m], Y[2, m], Y[3, m], Y[4, m], Y[5, m])
        for rep in range(2):
            y = y - X * (wp.transpose(X) * y)
        n = wp.length(y)
        if n > eps:
            for i in range(6):
                X[i, m] = y[i] / n
    return X


@wp.kernel(enable_backward=False)
def _body_motions_kernel(
    slot_body: wp.array(dtype=wp.int32),
    body_inv_mass: wp.array(dtype=wp.float32, ndim=2),
    world_inv_inertia: wp.array(dtype=wp.mat33, ndim=2),
    S: wp.array(dtype=wp.spatial_matrix, ndim=3),
    T: wp.array(dtype=mat63, ndim=2),
):
    """T_b: the stiffest motions of body b, i.e. a basis of the dominant eigenspace of
    G = L_bᵀ S_bb L_b, with T_bᵀ S_bb T_b = I. Deflation depends only on the span, so no single
    eigenvector is computed: subspace iteration, started from the columns a pivoted Cholesky
    of G picks. A motion that does not exist (untouched body, too few contacts) is a zero
    column."""
    world_idx, b = wp.tid()
    body = slot_body[b]
    L = _inv_mass_factor(body_inv_mass[world_idx, body], world_inv_inertia[world_idx, body])
    G = wp.transpose(L) * S[world_idx, b, b] * L
    eps = MOTION_RANK_TOL * wp.trace(G)

    X = mat63()
    R = G  # Schur complement of the pivoted Cholesky
    for m in range(MOTIONS):
        p = int(0)
        for i in range(1, 6):
            if R[i, i] > R[p, p]:
                p = i
        if R[p, p] > eps:
            col = R[p]
            for i in range(6):
                X[i, m] = col[i]
            R = R - wp.outer(col, col) / R[p, p]
    X = _orthonormalise(X, 0.1 * eps)
    for it in range(SUBSPACE_STEPS):
        X = _orthonormalise(G * X, eps)

    # T = L X C⁻ᵀ with C Cᵀ = Xᵀ G X
    H = wp.transpose(X) * G * X
    out = L * X
    for m in range(MOTIONS):
        d = H[m, m]
        if d > eps:
            for n in range(m + 1, MOTIONS):
                f = H[m, n] / d
                for i in range(6):
                    out[i, n] = out[i, n] - f * out[i, m]
                for j in range(m + 1, MOTIONS):
                    H[n, j] = H[n, j] - f * H[m, j]
            for i in range(6):
                out[i, m] = out[i, m] / wp.sqrt(d)
        else:
            for i in range(6):
                out[i, m] = 0.0
            for n in range(m + 1, MOTIONS):
                H[m, n] = 0.0
    T[world_idx, b] = out


@wp.kernel(enable_backward=False)
def _body_products_kernel(
    slot_body: wp.array(dtype=wp.int32),
    body_inv_mass: wp.array(dtype=wp.float32, ndim=2),
    world_inv_inertia: wp.array(dtype=wp.mat33, ndim=2),
    S: wp.array(dtype=wp.spatial_matrix, ndim=3),
    T: wp.array(dtype=mat63, ndim=2),
    ST: wp.array(dtype=mat63, ndim=3),
    U: wp.array(dtype=mat63, ndim=3),
):
    """ST_cb = S_cb T_b and U_cb = M_c⁻¹ S_cb T_b."""
    world_idx, c, b = wp.tid()
    body = slot_body[c]
    st = S[world_idx, c, b] * T[world_idx, b]
    u = mat63()
    for m in range(MOTIONS):
        v = compute_spatial_momentum(
            body_inv_mass[world_idx, body],
            world_inv_inertia[world_idx, body],
            wp.spatial_vector(st[0, m], st[1, m], st[2, m], st[3, m], st[4, m], st[5, m]),
        )
        for i in range(6):
            u[i, m] = v[i]
    ST[world_idx, c, b] = st
    U[world_idx, c, b] = u


@wp.kernel(enable_backward=False)
def _az_kernel(
    first_row: int,
    J_values: wp.array(dtype=wp.spatial_vector, ndim=3),
    constraint_body_idx: wp.array(dtype=wp.int32, ndim=3),
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
    C_values: wp.array(dtype=wp.float32, ndim=2),
    regularization: float,
    inv_d: wp.array(dtype=wp.float32, ndim=2),
    body_slot: wp.array(dtype=wp.int32),
    T: wp.array(dtype=mat63, ndim=2),
    U: wp.array(dtype=mat63, ndim=3),
    AZt: wp.array(dtype=wp.float32, ndim=3),
):
    """AZt[b, r] = (A Z₂)[r, b] on all rows, joint/control rows included."""
    world_idx, b, r = wp.tid()
    v = motion_vec()
    if constraint_active_mask[world_idx, r] > 0.0:
        for s in range(2):
            body = constraint_body_idx[world_idx, r, s]
            if body >= 0 and body_slot[body] >= 0:
                c = body_slot[body]
                J = J_values[world_idx, r, s]
                v += wp.transpose(U[world_idx, c, b]) * J
                if c == b and r >= first_row:
                    cw = (C_values[world_idx, r] + regularization) * inv_d[world_idx, r]
                    v += cw * (wp.transpose(T[world_idx, b]) * J)
    for m in range(MOTIONS):
        AZt[world_idx, MOTIONS * b + m, r] = v[m]


@wp.kernel(enable_backward=False)
def _w_kernel(
    Linv: wp.array(dtype=wp.float32, ndim=3),
    AZt: wp.array(dtype=wp.float32, ndim=3),
    Wt: wp.array(dtype=wp.float32, ndim=3),
):
    """Wt[a, c] = (L₁₁⁻¹ (A Z₂)_S)[c, a]; S = the first rows, in order."""
    world_idx, a, c = wp.tid()
    v = float(0.0)
    for p in range(c + 1):
        v += Linv[world_idx, c, p] * AZt[world_idx, a, p]
    Wt[world_idx, a, c] = v


@wp.kernel(enable_backward=False)
def _assemble_E_kernel(
    Q: wp.array(dtype=wp.spatial_matrix, ndim=3),
    T: wp.array(dtype=mat63, ndim=2),
    ST: wp.array(dtype=mat63, ndim=3),
    U: wp.array(dtype=mat63, ndim=3),
    Wt: wp.array(dtype=wp.float32, ndim=3),
    E: wp.array(dtype=wp.float32, ndim=3),
):
    """E₂ = Z₂ᵀ A_F Z₂ + E_SHIFT I, with an identity row/column for a motion that does not exist."""
    world_idx, a, b = wp.tid()
    e = wp.transpose(T[world_idx, a]) * Q[world_idx, a, b] * T[world_idx, b]
    for c in range(U.shape[1]):
        e += wp.transpose(ST[world_idx, c, a]) * U[world_idx, c, b]
    ww = e - e
    for p in range(Wt.shape[2]):
        wa, wb = motion_vec(), motion_vec()
        for i in range(MOTIONS):
            wa[i] = Wt[world_idx, MOTIONS * a + i, p]
            wb[i] = Wt[world_idx, MOTIONS * b + i, p]
        ww += wp.outer(wa, wb)
    for i in range(MOTIONS):
        for j in range(MOTIONS):
            row, col = MOTIONS * a + i, MOTIONS * b + j
            v = e[i, j] - ww[i, j]
            if row == col:
                # e[i, i] ≥ 0 is zero only for a zero column of T
                if e[i, i] == 0.0:
                    v = 1.0
                v += E_SHIFT
            E[world_idx, row, col] = v


@wp.kernel(enable_backward=False)
def _drop_failed_kernel(
    L: wp.array(dtype=wp.float32, ndim=3),
    T: wp.array(dtype=mat63, ndim=2),
    factor_failure: wp.array(dtype=wp.int32),
):
    """A world whose E₂ has a non-positive or non-finite pivot goes without Z₂: L = I, T = 0
    (and A_F Z₂ = 0, _schur_az_kernel)."""
    world_idx = wp.tid()
    k = L.shape[1]
    failed = int(0)
    for i in range(k):
        d = L[world_idx, i, i]
        if not (d > 0.0) or not wp.isfinite(d):
            failed = 1
    factor_failure[world_idx] = failed
    if failed == 1:
        for i in range(k):
            for j in range(k):
                L[world_idx, i, j] = wp.where(i == j, 1.0, 0.0)
        for b in range(T.shape[1]):
            T[world_idx, b] = mat63()


@wp.kernel(enable_backward=False)
def _schur_az_kernel(
    in_S: wp.array(dtype=wp.int32, ndim=2),
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
    Y: wp.array(dtype=wp.float32, ndim=3),
    Wt: wp.array(dtype=wp.float32, ndim=3),
    factor_failure: wp.array(dtype=wp.int32),
    AZt: wp.array(dtype=wp.float32, ndim=3),
):
    """A Z₂ → A_F Z₂ = (A Z₂)_F − (L₁₁⁻¹ A_SF)ᵀ W in place; zero on the rows of S."""
    world_idx, a, r = wp.tid()
    v = float(0.0)
    if in_S[world_idx, r] == 0 and constraint_active_mask[world_idx, r] > 0.0 and factor_failure[world_idx] == 0:
        v = AZt[world_idx, a, r]
        for p in range(Wt.shape[2]):
            v -= Wt[world_idx, a, p] * Y[world_idx, p, r]
    AZt[world_idx, a, r] = v


@wp.kernel(enable_backward=False)
def _body_wrench_kernel(
    first_row: int,
    J_values: wp.array(dtype=wp.spatial_vector, ndim=3),
    constraint_body_idx: wp.array(dtype=wp.int32, ndim=3),
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
    inv_d: wp.array(dtype=wp.float32, ndim=2),
    body_slot: wp.array(dtype=wp.int32),
    v: wp.array(dtype=wp.float32, ndim=2),
    h: wp.array(dtype=wp.spatial_vector, ndim=2),
):
    """h_b = J_bᵀ D⁻¹ v over the contact rows."""
    world_idx, i = wp.tid()
    r = first_row + i
    if constraint_active_mask[world_idx, r] == 0.0:
        return
    f = inv_d[world_idx, r] * v[world_idx, r]
    for s in range(2):
        body = constraint_body_idx[world_idx, r, s]
        if body >= 0:
            wp.atomic_add(h, world_idx, body_slot[body], f * J_values[world_idx, r, s])


@wp.kernel(enable_backward=False)
def _motion_coords_kernel(
    T: wp.array(dtype=mat63, ndim=2),
    h: wp.array(dtype=wp.spatial_vector, ndim=2),
    t: wp.array(dtype=wp.float32, ndim=2),
):
    """t_b = T_bᵀ h_b."""
    world_idx, b = wp.tid()
    v = wp.transpose(T[world_idx, b]) * h[world_idx, b]
    for m in range(MOTIONS):
        t[world_idx, MOTIONS * b + m] = v[m]


@wp.kernel(enable_backward=False)
def _add_z_kernel(
    first_row: int,
    J_values: wp.array(dtype=wp.spatial_vector, ndim=3),
    constraint_body_idx: wp.array(dtype=wp.int32, ndim=3),
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
    inv_d: wp.array(dtype=wp.float32, ndim=2),
    body_slot: wp.array(dtype=wp.int32),
    T: wp.array(dtype=mat63, ndim=2),
    s: wp.array(dtype=wp.float32, ndim=2),
    x: wp.array(dtype=wp.float32, ndim=2),
):
    """x += Z₂ s."""
    world_idx, i = wp.tid()
    r = first_row + i
    if constraint_active_mask[world_idx, r] == 0.0:
        return
    for side in range(2):
        body = constraint_body_idx[world_idx, r, side]
        if body >= 0:
            b = body_slot[body]
            v = wp.transpose(T[world_idx, b]) * J_values[world_idx, r, side]
            for m in range(MOTIONS):
                x[world_idx, r] += inv_d[world_idx, r] * v[m] * s[world_idx, MOTIONS * b + m]


class BodyDeflation:
    """Stiffness-from-bodies (see the module docstring). Same interface as RowDeflation
    towards DeflationPreconditioner and DeflatedPCRSolver.

    The factor of A_SS lives in EngineData as for RowDeflation; Z₂ is rebuilt for every system
    and is not stored per step, so adjoint.reuse_deflation_factor is not supported.
    """

    # No contact rows are solved directly (read by the recorders of test_scripts/deflation).
    strength_rows = 0

    def __init__(self, engine, num_fixed_rows: int, regularization: float, einv_mode: str = "auto"):
        self.engine = engine
        self.num_fixed_rows = num_fixed_rows
        self.regularization = regularization
        self.joints = RowDeflation(engine, num_fixed_rows=num_fixed_rows, strength_rows=0,
                                   regularization=regularization, einv_mode=einv_mode)

        dims, dev = engine.dims, engine.device
        bodies = self._collidable_bodies()
        self.B = len(bodies)
        self.k2 = MOTIONS * self.B
        self.k = num_fixed_rows + self.k2  # directions solved directly
        self._check_tiles_fit()

        slot = np.full(dims.N_b, -1, dtype=np.int32)
        slot[bodies] = np.arange(self.B)
        with wp.ScopedDevice(dev):
            self.slot_body = wp.array(bodies, dtype=wp.int32)
            self.body_slot = wp.array(slot, dtype=wp.int32)
            self.inv_d = wp.zeros((dims.N_w, dims.N_c), dtype=wp.float32)
            self.S = wp.zeros((dims.N_w, self.B, self.B), dtype=wp.spatial_matrix)
            self.Q = wp.zeros((dims.N_w, self.B, self.B), dtype=wp.spatial_matrix)
            self.T = wp.zeros((dims.N_w, self.B), dtype=mat63)
            self.ST = wp.zeros((dims.N_w, self.B, self.B), dtype=mat63)
            self.U = wp.zeros((dims.N_w, self.B, self.B), dtype=mat63)
            self.AZt = wp.zeros((dims.N_w, self.k2, dims.N_c), dtype=wp.float32)
            self.Wt = wp.zeros((dims.N_w, self.k2, num_fixed_rows), dtype=wp.float32)
            self.E = wp.zeros((dims.N_w, self.k2, self.k2), dtype=wp.float32)
            self.L = wp.zeros((dims.N_w, self.k2, self.k2), dtype=wp.float32)
            self.h = wp.zeros((dims.N_w, self.B), dtype=wp.spatial_vector)
            self.tb = wp.zeros((dims.N_w, self.k2), dtype=wp.float32)
            self.t = wp.zeros((dims.N_w, self.k2), dtype=wp.float32)
            self.s = wp.zeros((dims.N_w, self.k2), dtype=wp.float32)
            self.P1v = wp.zeros((dims.N_w, dims.N_c), dtype=wp.float32)
            self.factor_failure = wp.zeros((dims.N_w,), dtype=wp.int32)
        self._tile_cholesky = _make_tile_cholesky_kernel(self.k2)
        self._tile_solve = _make_tile_triangular_solve_kernel(self.k2)

    def _collidable_bodies(self) -> np.ndarray:
        """World-local indices of the bodies with a colliding shape: only these get contact rows."""
        model, om = self.engine.model, self.engine.ostrich_model
        body = model.shape_body.numpy()
        collides = (model.shape_flags.numpy() & int(newton.ShapeFlags.COLLIDE_SHAPES)) != 0
        body = body[collides & (body >= 0)]
        bodies = np.unique((body - om.num_global_bodies) % om.body_count).astype(np.int32)
        if len(bodies) == 0:
            raise ValueError("linear.deflation='stiffness_from_bodies' needs a body with a colliding shape; "
                             "use 'joint_control' for a model without contacts")
        return bodies

    def _check_tiles_fit(self):
        dev = self.engine.device
        if not dev.is_cuda:
            return
        if not _mathdx_enabled():
            raise ValueError("linear.deflation='stiffness_from_bodies' needs Warp with libmathdx on CUDA devices")
        limit = dev.max_shared_memory_per_block - RowDeflation._SMEM_MARGIN
        if 4 * (self.k2 * self.k2 + self.k2) > limit:
            raise ValueError(f"linear.deflation='stiffness_from_bodies': the {self.k2} body motions of {self.B} "
                             f"bodies do not fit into the {limit} bytes of shared memory of {dev}")

    def update(self, refactor: bool = True):
        """Rebuild both stages for the current linear system."""
        assert refactor, "stiffness-from-bodies does not store Z₂ per step (adjoint.reuse_deflation_factor)"
        dims, dev = self.engine.dims, self.engine.device
        W, N_c, nf, B, k2 = dims.N_w, dims.N_c, self.num_fixed_rows, self.B, self.k2

        # Stage 1: factor of A_SS, L₁₁⁻¹ A_SF (joints.Y), and D = diag(A_F)
        self.joints.update()
        self.joints.schur_inv_diag(self.inv_d)
        J, bidx, mask, C, minv, Iinv = self.joints._system_inputs()

        # Stage 2
        self.S.zero_()
        self.Q.zero_()
        wp.launch(_body_sums_kernel, dim=(W, N_c - nf),
                  inputs=[nf, J, bidx, mask, C, self.regularization, self.inv_d, self.body_slot],
                  outputs=[self.S, self.Q], device=dev)
        wp.launch(_body_motions_kernel, dim=(W, B), inputs=[self.slot_body, minv, Iinv, self.S], outputs=[self.T],
                  device=dev)
        wp.launch(_body_products_kernel, dim=(W, B, B), inputs=[self.slot_body, minv, Iinv, self.S, self.T],
                  outputs=[self.ST, self.U], device=dev)
        wp.launch(_az_kernel, dim=(W, B, N_c),
                  inputs=[nf, J, bidx, mask, C, self.regularization, self.inv_d, self.body_slot, self.T, self.U],
                  outputs=[self.AZt], device=dev)
        wp.launch(_w_kernel, dim=(W, k2, nf), inputs=[self.joints.Linv, self.AZt], outputs=[self.Wt], device=dev)
        wp.launch(_assemble_E_kernel, dim=(W, B, B), inputs=[self.Q, self.T, self.ST, self.U, self.Wt],
                  outputs=[self.E], device=dev)
        wp.launch_tiled(self._tile_cholesky, dim=[W], inputs=[self.E], outputs=[self.L], block_dim=64, device=dev)
        wp.launch(_drop_failed_kernel, dim=W, inputs=[self.L, self.T], outputs=[self.factor_failure], device=dev)
        wp.launch(_schur_az_kernel, dim=(W, k2, N_c),
                  inputs=[self.joints.in_S, mask, self.joints.Y, self.Wt, self.factor_failure],
                  outputs=[self.AZt], device=dev)

    def schur_inv_diag(self, P_inv_diag: wp.array):
        """Write 1/diag(A_F) (diag(A) on the rows of S) into P_inv_diag."""
        wp.copy(P_inv_diag, self.inv_d)

    def _z_transpose(self, v: wp.array, t: wp.array):
        """t = Z₂ᵀ v."""
        dims, dev = self.engine.dims, self.engine.device
        J, bidx, mask = self.joints._system_inputs()[:3]
        self.h.zero_()
        wp.launch(_body_wrench_kernel, dim=(dims.N_w, dims.N_c - self.num_fixed_rows),
                  inputs=[self.num_fixed_rows, J, bidx, mask, self.inv_d, self.body_slot, v], outputs=[self.h],
                  device=dev)
        wp.launch(_motion_coords_kernel, dim=(dims.N_w, self.B), inputs=[self.T, self.h], outputs=[t], device=dev)

    def _solve_E(self, t: wp.array) -> wp.array:
        """Returns s = E₂⁻¹ t."""
        wp.launch_tiled(self._tile_solve, dim=[self.engine.dims.N_w], inputs=[self.L, t], outputs=[self.s],
                        block_dim=64, device=self.engine.device)
        return self.s

    def _project_bodies(self, t: wp.array, y: wp.array, z: wp.array, alpha: float, beta: float):
        """z = beta*y + alpha*(P₁v − A_F Z₂ E₂⁻¹ t), with P₁v in self.P1v and t = Z₂ᵀ P₁v."""
        dims = self.engine.dims
        mask = self.engine.data.constr_active_mask.full
        s = self._solve_E(t)
        wp.launch(_project_kernel, dim=(dims.N_w, dims.N_c), inputs=[mask, self.AZt, s, self.P1v, y, alpha, beta],
                  outputs=[z], device=self.engine.device)

    def project(self, v: wp.array, y: wp.array, z: wp.array, alpha: float, beta: float):
        """z = beta*y + alpha*P₂ P₁ v."""
        self.joints.project(v, v, self.P1v, 1.0, 0.0)
        self._z_transpose(self.P1v, self.t)
        self._project_bodies(self.t, y, z, alpha, beta)

    def project_rhs(self, b: wp.array, Pb: wp.array):
        """Pb = P₂ P₁ b; keeps b_S and Z₂ᵀ P₁ b for `recover`."""
        self.joints.project_rhs(b, self.P1v)
        self._z_transpose(self.P1v, self.tb)
        self._project_bodies(self.tb, b, Pb, 1.0, 0.0)

    def recover(self, x: wp.array):
        """Undo the two stages in reverse: x += Z₂ E₂⁻¹ (Z₂ᵀ P₁ b − (A_F Z₂)ᵀ x), then the
        joint/control rows from the contact rows. In place."""
        dims, dev = self.engine.dims, self.engine.device
        J, bidx, mask = self.joints._system_inputs()[:3]
        wp.launch(_residual_rows_kernel, dim=(dims.N_w, self.k2), inputs=[self.tb, self.AZt, x], outputs=[self.t],
                  device=dev)
        s = self._solve_E(self.t)
        wp.launch(_add_z_kernel, dim=(dims.N_w, dims.N_c - self.num_fixed_rows),
                  inputs=[self.num_fixed_rows, J, bidx, mask, self.inv_d, self.body_slot, self.T, s], outputs=[x],
                  device=dev)
        self.joints.recover(x)
