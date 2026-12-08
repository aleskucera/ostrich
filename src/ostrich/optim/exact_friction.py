"""Non-symmetric Newton solve for nr.friction_linearization="exact".

Same compliance-form Schur complement as SystemOperator,
    (J M⁻¹ Jᵀ + C) Δλ = (J M⁻¹ res_d − res_c) / dt,
except the two friction rows of each contact, which become
    G (J_t M⁻¹ Jᵀ Δλ) + (E Δλ_f + h Δλ_n) / dt = (G J_t M⁻¹ res_d − res_f) / dt
with G, E, h from friction_exact_blocks_kernel. The matrix is no longer
symmetric, so it is solved with Warp's GMRES (right Jacobi preconditioning).

Warp's GMRES works on 1-D arrays, so this solver supports num_worlds == 1.
"""

import warp as wp
from ostrich.constraints.friction_exact import friction_exact_blocks_kernel
from ostrich.mechanics import compute_spatial_momentum
from ostrich.optim.system_operator import kernel_invM_Jt_matvec_direct
from warp.optim.linear import LinearOperator
from warp.optim.linear import gmres


@wp.kernel
def _exact_finalize_kernel(
    dyn_vec: wp.array(dtype=wp.spatial_vector, ndim=2),
    J_values: wp.array(dtype=wp.spatial_vector, ndim=3),
    constraint_body_idx: wp.array(dtype=wp.int32, ndim=3),
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
    C_values: wp.array(dtype=wp.float32, ndim=2),
    G: wp.array(dtype=wp.mat22, ndim=2),
    E: wp.array(dtype=wp.mat22, ndim=2),
    h: wp.array(dtype=wp.vec2, ndim=2),
    offset_n: int,
    offset_f: int,
    dt: float,
    regularization: float,
    vec_x: wp.array(dtype=wp.float32, ndim=2),
    vec_y: wp.array(dtype=wp.float32, ndim=2),
    alpha: float,
    beta: float,
    out_vec_z: wp.array(dtype=wp.float32, ndim=2),
):
    w, c = wp.tid()
    Ax = float(0.0)
    if constraint_active_mask[w, c] > 0.0:
        if c >= offset_f:
            k = (c - offset_f) / 2
            comp = (c - offset_f) % 2
            sib = offset_f + 2 * k + (1 - comp)
            jv_c = float(0.0)
            jv_s = float(0.0)
            b1 = constraint_body_idx[w, c, 0]
            b2 = constraint_body_idx[w, c, 1]
            if b1 >= 0:
                jv_c += wp.dot(J_values[w, c, 0], dyn_vec[w, b1])
                jv_s += wp.dot(J_values[w, sib, 0], dyn_vec[w, b1])
            if b2 >= 0:
                jv_c += wp.dot(J_values[w, c, 1], dyn_vec[w, b2])
                jv_s += wp.dot(J_values[w, sib, 1], dyn_vec[w, b2])
            Gk = G[w, k]
            Ek = E[w, k]
            hk = h[w, k]
            Ax = Gk[comp, comp] * jv_c + Gk[comp, 1 - comp] * jv_s
            Ax += (Ek[comp, comp] * vec_x[w, c] + Ek[comp, 1 - comp] * vec_x[w, sib]
                   + hk[comp] * vec_x[w, offset_n + k]) / dt
            Ax += regularization * vec_x[w, c]
        else:
            b1 = constraint_body_idx[w, c, 0]
            b2 = constraint_body_idx[w, c, 1]
            jv = float(0.0)
            if b1 >= 0:
                jv += wp.dot(J_values[w, c, 0], dyn_vec[w, b1])
            if b2 >= 0:
                jv += wp.dot(J_values[w, c, 1], dyn_vec[w, b2])
            Ax = jv + (C_values[w, c] + regularization) * vec_x[w, c]
    r = alpha * Ax
    if beta != 0.0:
        r += beta * vec_y[w, c]
    out_vec_z[w, c] = r


@wp.kernel
def _exact_rhs_fixup_kernel(
    res_c: wp.array(dtype=wp.float32, ndim=2),
    G: wp.array(dtype=wp.mat22, ndim=2),
    mask: wp.array(dtype=wp.float32, ndim=2),
    offset_f: int,
    dt: float,
    rhs: wp.array(dtype=wp.float32, ndim=2),
):
    # rhs_i = (J_i M⁻¹ res_d − res_i)/dt  ->  ((G J_t M⁻¹ res_d)_i − res_i)/dt
    w, k = wp.tid()
    i0 = offset_f + 2 * k
    i1 = i0 + 1
    if mask[w, i0] == 0.0:
        return
    a0 = dt * rhs[w, i0] + res_c[w, i0]  # J_0 M⁻¹ res_d
    a1 = dt * rhs[w, i1] + res_c[w, i1]
    Gk = G[w, k]
    rhs[w, i0] = (Gk[0, 0] * a0 + Gk[0, 1] * a1 - res_c[w, i0]) / dt
    rhs[w, i1] = (Gk[1, 0] * a0 + Gk[1, 1] * a1 - res_c[w, i1]) / dt


@wp.kernel
def _exact_jacobi_kernel(
    body_inv_mass: wp.array(dtype=wp.float32, ndim=2),
    world_inv_inertia: wp.array(dtype=wp.mat33, ndim=2),
    J_values: wp.array(dtype=wp.spatial_vector, ndim=3),
    C_values: wp.array(dtype=wp.float32, ndim=2),
    constraint_body_idx: wp.array(dtype=wp.int32, ndim=3),
    constraint_active_mask: wp.array(dtype=wp.float32, ndim=2),
    G: wp.array(dtype=wp.mat22, ndim=2),
    E: wp.array(dtype=wp.mat22, ndim=2),
    offset_f: int,
    dt: float,
    regularization: float,
    P_inv: wp.array(dtype=wp.float32, ndim=2),
):
    w, c = wp.tid()
    P_inv[w, c] = 0.0
    if constraint_active_mask[w, c] == 0.0:
        return
    a = float(0.0)
    for s in range(2):
        b = constraint_body_idx[w, c, s]
        if b >= 0:
            J = J_values[w, c, s]
            a += wp.dot(J, compute_spatial_momentum(body_inv_mass[w, b], world_inv_inertia[w, b], J))
    diag = a + C_values[w, c]
    if c >= offset_f:
        k = (c - offset_f) / 2
        comp = (c - offset_f) % 2
        d_exact = G[w, k][comp, comp] * a + E[w, k][comp, comp] / dt
        if d_exact > 1.0e-6 * diag:
            diag = d_exact
    P_inv[w, c] = 1.0 / (diag + regularization + 1.0e-6)


@wp.kernel
def _scale_kernel(P_inv: wp.array(dtype=wp.float32), x: wp.array(dtype=wp.float32),
                  y: wp.array(dtype=wp.float32), alpha: float, beta: float,
                  z: wp.array(dtype=wp.float32)):
    i = wp.tid()
    r = alpha * P_inv[i] * x[i]
    if beta != 0.0:
        r += beta * y[i]
    z[i] = r


class _FlatOperator(LinearOperator):
    """1-D view of a batched (1, N) operator for Warp's GMRES."""

    def __init__(self, n, device, matvec2d):
        super().__init__(shape=(n, n), dtype=wp.float32, device=device, matvec=None)
        self._n = n
        self._mv = matvec2d

    def matvec(self, x, y, z, alpha, beta):
        s = (1, self._n)
        self._mv(x.reshape(s), y.reshape(s), z.reshape(s), alpha, beta)


class ExactFrictionSolver:
    def __init__(self, engine):
        d = engine.dims
        if d.N_w != 1:
            raise NotImplementedError("friction_linearization='exact' supports num_worlds == 1")
        self.e = engine
        dev = engine.device
        self.G = wp.zeros((d.N_w, d.contact_count), dtype=wp.mat22, device=dev)
        self.E = wp.zeros((d.N_w, d.contact_count), dtype=wp.mat22, device=dev)
        self.h = wp.zeros((d.N_w, d.contact_count), dtype=wp.vec2, device=dev)
        self._P_inv = wp.zeros((d.N_w, d.N_c), dtype=wp.float32, device=dev)
        self._dyn = wp.zeros((d.N_w, d.N_b), dtype=wp.spatial_vector, device=dev)
        n = d.N_c
        self.A = _FlatOperator(n, dev, self._matvec)
        self.M = _FlatOperator(n, dev, self._precond)

    def _matvec(self, x, y, z, alpha, beta):
        e, d = self.e, self.e.dims
        self._dyn.zero_()
        wp.launch(kernel_invM_Jt_matvec_direct, dim=(d.N_w, d.N_c),
                  inputs=[x, e.data.J_values.full, e.data.constr_body_idx.full,
                          e.data.constr_active_mask.full, e.ostrich_model.body_inv_mass,
                          e.data.world_inv_inertia],
                  outputs=[self._dyn], device=e.device)
        wp.launch(_exact_finalize_kernel, dim=(d.N_w, d.N_c),
                  inputs=[self._dyn, e.data.J_values.full, e.data.constr_body_idx.full,
                          e.data.constr_active_mask.full, e.data.C_values.full,
                          self.G, self.E, self.h, d.offset_n, d.offset_f, e.data.dt,
                          e.config.linear.regularization, x, y, alpha, beta],
                  outputs=[z], device=e.device)

    def _precond(self, x, y, z, alpha, beta):
        d = self.e.dims
        wp.launch(_scale_kernel, dim=d.N_c,
                  inputs=[self._P_inv.reshape((d.N_c,)), x.reshape((d.N_c,)),
                          y.reshape((d.N_c,)), alpha, beta],
                  outputs=[z.reshape((d.N_c,))], device=self.e.device)

    def assemble(self, use_exact: bool, friction_mode: int):
        """Fill G, E, h: exact derivatives, or the frozen blocks (G=I, E=dt C_f, h=0)."""
        e, d = self.e, self.e.dims
        m, c, data = e.ostrich_model, e.ostrich_contacts, e.data
        wp.launch(friction_exact_blocks_kernel, dim=(d.N_w, d.contact_count),
                  inputs=[data.body_vel, data.body_pose_prev, data.constr_force.f,
                          data.constr_force.n, m.body_inv_mass, m.body_inv_inertia,
                          m.shape_body, m.shape_material_mu, m.shape_friction_axis_local,
                          m.shape_mu_perp, m.shape_mu_stiction_scale, m.shape_v_stribeck,
                          c.contact_count, c.contact_shape0, c.contact_shape1, c.contact_normal,
                          data.J_values.f, data.C_values.f, data.constr_active_mask.f,
                          data.dt, friction_mode, int(use_exact)],
                  outputs=[self.G, self.E, self.h], device=e.device)

    def solve(self):
        """Uses data.rhs as assembled for the frozen system; writes data.dconstr_force."""
        e, d = self.e, self.e.dims
        data, cfg = e.data, e.config
        wp.launch(_exact_rhs_fixup_kernel, dim=(d.N_w, d.contact_count),
                  inputs=[data.res.c.full, self.G, data.constr_active_mask.full, d.offset_f, data.dt],
                  outputs=[data.rhs], device=e.device)
        wp.launch(_exact_jacobi_kernel, dim=(d.N_w, d.N_c),
                  inputs=[e.ostrich_model.body_inv_mass, data.world_inv_inertia,
                          data.J_values.full, data.C_values.full, data.constr_body_idx.full,
                          data.constr_active_mask.full, self.G, self.E, d.offset_f, data.dt,
                          cfg.linear.regularization],
                  outputs=[self._P_inv], device=e.device)
        data._dconstr_force.zero_()
        x = data.dconstr_force.full
        gmres(self.A, data.rhs.reshape((d.N_c,)), x.reshape((d.N_c,)),
              tol=cfg.linear.tol, atol=cfg.linear.atol, maxiter=cfg.linear.max_iters,
              restart=max(cfg.linear.max_iters, 1), M=self.M, use_cuda_graph=False)
