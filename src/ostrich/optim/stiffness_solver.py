"""Newton stiffness formulation (Macklin et al. 2019, Eq. 64).

The Newton system the engine linearises each iteration is

    M Δu - dt Jᵀ Δλ = -res_d
    J Δu + dt C̃ Δλ  = -res_c          (C̃ = C + regularization, diagonal)

The default (compliance) path eliminates Δu and solves for Δλ:
    (J M⁻¹ Jᵀ + C̃) Δλ = (J M⁻¹ res_d - res_c) / dt.

This module eliminates Δλ instead and solves for Δu:
    (M + Jᵀ C̃⁻¹ J) Δu = -res_d - Jᵀ C̃⁻¹ res_c,
    Δλ = -(res_c + J Δu) / (dt C̃).

With exact linear solves both give the same Newton step. They differ in
system size (6·N_b vs N_c), conditioning (C̃⁻¹ is large for stiff rows) and
how a truncated PCR solve errs. Δu lives in a flat float array
(N_w, 6·N_b): entry 6·b + k is component k of body b's spatial velocity.

Bodies with zero inverse mass get identity rows and a zero right-hand side,
so their Δu is zero, matching the compliance path (Δu = M⁻¹(...) = 0).
"""

import warp as wp
from ostrich.mechanics import compute_spatial_momentum
from ostrich.mechanics import compute_world_inertia
from warp.optim.linear import LinearOperator

from .pcr_solver import PCRSolver

mat66 = wp.types.matrix(shape=(6, 6), dtype=wp.float32)


@wp.func
def _get6(x: wp.array(dtype=wp.float32, ndim=2), w: int, b: int):
    o = 6 * b
    return wp.spatial_vector(x[w, o], x[w, o + 1], x[w, o + 2], x[w, o + 3], x[w, o + 4], x[w, o + 5])


@wp.func
def _row_body_mask(body: int, body_inv_mass: wp.array(dtype=wp.float32, ndim=2), w: int):
    # True if this constraint side couples to a dynamic body.
    if body < 0:
        return False
    return body_inv_mass[w, body] > 0.0


@wp.kernel
def _mass_matvec_kernel(
    x: wp.array(dtype=wp.float32, ndim=2),
    body_pose: wp.array(dtype=wp.transform, ndim=2),
    body_mass: wp.array(dtype=wp.float32, ndim=2),
    body_inertia: wp.array(dtype=wp.mat33, ndim=2),
    body_inv_mass: wp.array(dtype=wp.float32, ndim=2),
    out: wp.array(dtype=wp.spatial_vector, ndim=2),
):
    w, b = wp.tid()
    xb = _get6(x, w, b)
    if body_inv_mass[w, b] == 0.0:
        out[w, b] = xb
        return
    I_w = compute_world_inertia(body_pose[w, b], body_inertia[w, b])
    out[w, b] = compute_spatial_momentum(body_mass[w, b], I_w, xb)


@wp.kernel
def _constraint_matvec_kernel(
    x: wp.array(dtype=wp.float32, ndim=2),
    J_values: wp.array(dtype=wp.spatial_vector, ndim=3),
    C_values: wp.array(dtype=wp.float32, ndim=2),
    constraint_body_idx: wp.array(dtype=wp.int32, ndim=3),
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
    body_inv_mass: wp.array(dtype=wp.float32, ndim=2),
    regularization: float,
    out: wp.array(dtype=wp.spatial_vector, ndim=2),
):
    # out += Jᵀ C̃⁻¹ J x
    w, c = wp.tid()
    if constraint_active_mask[w, c] == 0.0:
        return
    b1 = constraint_body_idx[w, c, 0]
    b2 = constraint_body_idx[w, c, 1]
    J1 = J_values[w, c, 0]
    J2 = J_values[w, c, 1]
    use1 = _row_body_mask(b1, body_inv_mass, w)
    use2 = _row_body_mask(b2, body_inv_mass, w)

    jx = float(0.0)
    if use1:
        jx += wp.dot(J1, _get6(x, w, b1))
    if use2:
        jx += wp.dot(J2, _get6(x, w, b2))
    s = jx / (C_values[w, c] + regularization)
    if use1:
        wp.atomic_add(out, w, b1, s * J1)
    if use2:
        wp.atomic_add(out, w, b2, s * J2)


@wp.kernel
def _finalize_kernel(
    tmp: wp.array(dtype=wp.spatial_vector, ndim=2),
    y: wp.array(dtype=wp.float32, ndim=2),
    alpha: float,
    beta: float,
    z: wp.array(dtype=wp.float32, ndim=2),
):
    # z = alpha * tmp + beta * y, over the flat (N_w, 6·N_b) layout
    w, i = wp.tid()
    v = tmp[w, i / 6]
    r = alpha * v[i % 6]
    if beta != 0.0:
        r += beta * y[w, i]
    z[w, i] = r


class StiffnessOperator(LinearOperator):
    """y ← alpha (M + Jᵀ C̃⁻¹ J) x + beta y on the flat Δu layout."""

    def __init__(self, engine, regularization: float):
        dims = engine.dims
        super().__init__(
            shape=(dims.N_w, 6 * dims.N_b, 6 * dims.N_b),
            dtype=wp.float32,
            device=engine.device,
            matvec=None,
        )
        self.engine = engine
        self.regularization = regularization
        self._tmp = wp.zeros((dims.N_w, dims.N_b), dtype=wp.spatial_vector, device=engine.device)

    def matvec(self, x, y, z, alpha, beta):
        e = self.engine
        d = e.dims
        wp.launch(
            _mass_matvec_kernel,
            dim=(d.N_w, d.N_b),
            inputs=[
                x,
                e.data.body_pose,
                e.ostrich_model.body_mass,
                e.ostrich_model.body_inertia,
                e.ostrich_model.body_inv_mass,
            ],
            outputs=[self._tmp],
            device=self.device,
        )
        wp.launch(
            _constraint_matvec_kernel,
            dim=(d.N_w, d.N_c),
            inputs=[
                x,
                e.data.J_values.full,
                e.data.C_values.full,
                e.data.constr_body_idx.full,
                e.data.constr_active_mask.full,
                e.ostrich_model.body_inv_mass,
                self.regularization,
            ],
            outputs=[self._tmp],
            device=self.device,
        )
        wp.launch(
            _finalize_kernel,
            dim=(d.N_w, 6 * d.N_b),
            inputs=[self._tmp, y, alpha, beta],
            outputs=[z],
            device=self.device,
        )


# -----------------------------------------------------------------------------
# Block-Jacobi preconditioner: exact inverse of each body's 6x6 diagonal block
# -----------------------------------------------------------------------------


@wp.kernel
def _block_mass_kernel(
    body_pose: wp.array(dtype=wp.transform, ndim=2),
    body_mass: wp.array(dtype=wp.float32, ndim=2),
    body_inertia: wp.array(dtype=wp.mat33, ndim=2),
    body_inv_mass: wp.array(dtype=wp.float32, ndim=2),
    blocks: wp.array(dtype=mat66, ndim=2),
):
    w, b = wp.tid()
    B = mat66()
    if body_inv_mass[w, b] == 0.0:
        for k in range(6):
            B[k, k] = 1.0
    else:
        m = body_mass[w, b]
        I_w = compute_world_inertia(body_pose[w, b], body_inertia[w, b])
        for k in range(3):
            B[k, k] = m
        for i in range(3):
            for j in range(3):
                B[3 + i, 3 + j] = I_w[i, j]
    blocks[w, b] = B


@wp.kernel
def _block_constraint_kernel(
    J_values: wp.array(dtype=wp.spatial_vector, ndim=3),
    C_values: wp.array(dtype=wp.float32, ndim=2),
    constraint_body_idx: wp.array(dtype=wp.int32, ndim=3),
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
    body_inv_mass: wp.array(dtype=wp.float32, ndim=2),
    regularization: float,
    blocks: wp.array(dtype=mat66, ndim=2),
):
    w, c = wp.tid()
    if constraint_active_mask[w, c] == 0.0:
        return
    inv_c = 1.0 / (C_values[w, c] + regularization)
    b1 = constraint_body_idx[w, c, 0]
    b2 = constraint_body_idx[w, c, 1]
    if _row_body_mask(b1, body_inv_mass, w):
        J1 = J_values[w, c, 0]
        wp.atomic_add(blocks, w, b1, inv_c * wp.outer(J1, J1))
    if _row_body_mask(b2, body_inv_mass, w):
        J2 = J_values[w, c, 1]
        wp.atomic_add(blocks, w, b2, inv_c * wp.outer(J2, J2))


@wp.kernel
def _block_invert_kernel(
    blocks: wp.array(dtype=mat66, ndim=2),
    inv_blocks: wp.array(dtype=mat66, ndim=2),
):
    # Cholesky B = L Lᵀ, then B⁻¹ column by column. B is SPD (mass + PSD term).
    w, b = wp.tid()
    B = blocks[w, b]
    L = mat66()
    for j in range(6):
        s = B[j, j]
        for k in range(j):
            s -= L[j, k] * L[j, k]
        ljj = wp.sqrt(wp.max(s, 1.0e-12))
        L[j, j] = ljj
        for i in range(j + 1, 6):
            t = B[i, j]
            for k in range(j):
                t -= L[i, k] * L[j, k]
            L[i, j] = t / ljj
    Binv = mat66()
    for col in range(6):
        y = wp.spatial_vector()
        for i in range(6):
            t = float(0.0)
            if i == col:
                t = 1.0
            for k in range(i):
                t -= L[i, k] * y[k]
            y[i] = t / L[i, i]
        xs = wp.spatial_vector()
        for ii in range(6):
            i = 5 - ii
            t = y[i]
            for k in range(i + 1, 6):
                t -= L[k, i] * xs[k]
            xs[i] = t / L[i, i]
        for i in range(6):
            Binv[i, col] = xs[i]
    inv_blocks[w, b] = Binv


@wp.kernel
def _block_apply_kernel(
    inv_blocks: wp.array(dtype=mat66, ndim=2),
    x: wp.array(dtype=wp.float32, ndim=2),
    y: wp.array(dtype=wp.float32, ndim=2),
    alpha: float,
    beta: float,
    z: wp.array(dtype=wp.float32, ndim=2),
):
    w, b = wp.tid()
    v = inv_blocks[w, b] * _get6(x, w, b)
    o = 6 * b
    for k in range(6):
        r = alpha * v[k]
        if beta != 0.0:
            r += beta * y[w, o + k]
        z[w, o + k] = r


class BlockJacobiPreconditioner(LinearOperator):
    def __init__(self, engine, regularization: float):
        dims = engine.dims
        super().__init__(
            shape=(dims.N_w, 6 * dims.N_b, 6 * dims.N_b),
            dtype=wp.float32,
            device=engine.device,
            matvec=None,
        )
        self.engine = engine
        self.regularization = regularization
        self._blocks = wp.zeros((dims.N_w, dims.N_b), dtype=mat66, device=engine.device)
        self._inv_blocks = wp.zeros((dims.N_w, dims.N_b), dtype=mat66, device=engine.device)

    def update(self):
        e = self.engine
        d = e.dims
        wp.launch(
            _block_mass_kernel,
            dim=(d.N_w, d.N_b),
            inputs=[
                e.data.body_pose,
                e.ostrich_model.body_mass,
                e.ostrich_model.body_inertia,
                e.ostrich_model.body_inv_mass,
            ],
            outputs=[self._blocks],
            device=self.device,
        )
        wp.launch(
            _block_constraint_kernel,
            dim=(d.N_w, d.N_c),
            inputs=[
                e.data.J_values.full,
                e.data.C_values.full,
                e.data.constr_body_idx.full,
                e.data.constr_active_mask.full,
                e.ostrich_model.body_inv_mass,
                self.regularization,
            ],
            outputs=[self._blocks],
            device=self.device,
        )
        wp.launch(
            _block_invert_kernel,
            dim=(d.N_w, d.N_b),
            inputs=[self._blocks],
            outputs=[self._inv_blocks],
            device=self.device,
        )

    def matvec(self, x, y, z, alpha, beta):
        d = self.engine.dims
        wp.launch(
            _block_apply_kernel,
            dim=(d.N_w, d.N_b),
            inputs=[self._inv_blocks, x, y, alpha, beta],
            outputs=[z],
            device=self.device,
        )


# -----------------------------------------------------------------------------
# Right-hand side and Δλ recovery
# -----------------------------------------------------------------------------


@wp.kernel
def _rhs_body_kernel(
    res_d: wp.array(dtype=wp.spatial_vector, ndim=2),
    body_inv_mass: wp.array(dtype=wp.float32, ndim=2),
    out: wp.array(dtype=wp.spatial_vector, ndim=2),
):
    w, b = wp.tid()
    if body_inv_mass[w, b] == 0.0:
        out[w, b] = wp.spatial_vector()
    else:
        out[w, b] = -res_d[w, b]


@wp.kernel
def _rhs_constraint_kernel(
    res_c: wp.array(dtype=wp.float32, ndim=2),
    J_values: wp.array(dtype=wp.spatial_vector, ndim=3),
    C_values: wp.array(dtype=wp.float32, ndim=2),
    constraint_body_idx: wp.array(dtype=wp.int32, ndim=3),
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
    body_inv_mass: wp.array(dtype=wp.float32, ndim=2),
    regularization: float,
    out: wp.array(dtype=wp.spatial_vector, ndim=2),
):
    # out -= Jᵀ C̃⁻¹ res_c
    w, c = wp.tid()
    if constraint_active_mask[w, c] == 0.0:
        return
    s = -res_c[w, c] / (C_values[w, c] + regularization)
    b1 = constraint_body_idx[w, c, 0]
    b2 = constraint_body_idx[w, c, 1]
    if _row_body_mask(b1, body_inv_mass, w):
        wp.atomic_add(out, w, b1, s * J_values[w, c, 0])
    if _row_body_mask(b2, body_inv_mass, w):
        wp.atomic_add(out, w, b2, s * J_values[w, c, 1])


@wp.kernel
def _flatten_kernel(
    src: wp.array(dtype=wp.spatial_vector, ndim=2),
    dst: wp.array(dtype=wp.float32, ndim=2),
):
    w, i = wp.tid()
    v = src[w, i / 6]
    dst[w, i] = v[i % 6]


@wp.kernel
def _unflatten_kernel(
    src: wp.array(dtype=wp.float32, ndim=2),
    dst: wp.array(dtype=wp.spatial_vector, ndim=2),
):
    w, b = wp.tid()
    dst[w, b] = _get6(src, w, b)


@wp.kernel
def _recover_dlambda_kernel(
    du: wp.array(dtype=wp.float32, ndim=2),
    res_c: wp.array(dtype=wp.float32, ndim=2),
    J_values: wp.array(dtype=wp.spatial_vector, ndim=3),
    C_values: wp.array(dtype=wp.float32, ndim=2),
    constraint_body_idx: wp.array(dtype=wp.int32, ndim=3),
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
    body_inv_mass: wp.array(dtype=wp.float32, ndim=2),
    regularization: float,
    dt: float,
    dlambda: wp.array(dtype=wp.float32, ndim=2),
):
    # Δλ = -(res_c + J Δu) / (dt C̃)
    w, c = wp.tid()
    if constraint_active_mask[w, c] == 0.0:
        dlambda[w, c] = 0.0
        return
    b1 = constraint_body_idx[w, c, 0]
    b2 = constraint_body_idx[w, c, 1]
    jdu = float(0.0)
    if _row_body_mask(b1, body_inv_mass, w):
        jdu += wp.dot(J_values[w, c, 0], _get6(du, w, b1))
    if _row_body_mask(b2, body_inv_mass, w):
        jdu += wp.dot(J_values[w, c, 1], _get6(du, w, b2))
    dlambda[w, c] = -(res_c[w, c] + jdu) / (dt * (C_values[w, c] + regularization))


class StiffnessSolver:
    """Solves one Newton step in the stiffness form.

    Reads the J, C and residuals that ``compute_linear_system`` assembled and
    writes ``data.dbody_vel`` and ``data.dconstr_force`` -- the same outputs as
    the compliance path's PCR solve + ``compute_dbody_qd_from_dbody_lambda``.
    """

    def __init__(self, engine, regularization: float):
        self.engine = engine
        self.regularization = regularization
        d = engine.dims
        dev = engine.device
        self.A = StiffnessOperator(engine, regularization)
        self.P = BlockJacobiPreconditioner(engine, regularization)
        self.pcr = PCRSolver(
            max_iters=engine.config.linear.max_iters,
            batch_dim=d.N_w,
            vec_dim=6 * d.N_b,
            device=dev,
        )
        self._rhs_sv = wp.zeros((d.N_w, d.N_b), dtype=wp.spatial_vector, device=dev)
        self.rhs = wp.zeros((d.N_w, 6 * d.N_b), dtype=wp.float32, device=dev)
        self.du = wp.zeros((d.N_w, 6 * d.N_b), dtype=wp.float32, device=dev)

    def solve(self, log: bool = False):
        e = self.engine
        d = e.dims
        data = e.data
        cfg = e.config.linear
        inv_mass = e.ostrich_model.body_inv_mass

        self.P.update()

        wp.launch(
            _rhs_body_kernel,
            dim=(d.N_w, d.N_b),
            inputs=[data.res.d_spatial, inv_mass],
            outputs=[self._rhs_sv],
            device=e.device,
        )
        wp.launch(
            _rhs_constraint_kernel,
            dim=(d.N_w, d.N_c),
            inputs=[
                data.res.c.full,
                data.J_values.full,
                data.C_values.full,
                data.constr_body_idx.full,
                data.constr_active_mask.full,
                inv_mass,
                self.regularization,
            ],
            outputs=[self._rhs_sv],
            device=e.device,
        )
        wp.launch(
            _flatten_kernel,
            dim=(d.N_w, 6 * d.N_b),
            inputs=[self._rhs_sv],
            outputs=[self.rhs],
            device=e.device,
        )

        self.du.zero_()
        self.pcr.solve(
            A=self.A,
            b=self.rhs,
            x=self.du,
            preconditioner=self.P,
            iters=cfg.max_iters,
            tol=cfg.tol,
            atol=cfg.atol,
            log=log,
        )

        wp.launch(
            _unflatten_kernel,
            dim=(d.N_w, d.N_b),
            inputs=[self.du],
            outputs=[data.dbody_vel],
            device=e.device,
        )
        wp.launch(
            _recover_dlambda_kernel,
            dim=(d.N_w, d.N_c),
            inputs=[
                self.du,
                data.res.c.full,
                data.J_values.full,
                data.C_values.full,
                data.constr_body_idx.full,
                data.constr_active_mask.full,
                inv_mass,
                self.regularization,
                data.dt,
            ],
            outputs=[data.dconstr_force.full],
            device=e.device,
        )
