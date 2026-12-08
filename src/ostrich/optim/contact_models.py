"""Alternative friction models with exact Newton linearisation (nr.friction_model).

All residuals are in velocity units, so ||F|| is comparable across models.
Per contact k, with v_n = J_n u, v_t = J_t u (rows n, t1, t2), the Newton rows
are written as
    G_k (J_n Δu, J_t Δu) + E_k (Δλ_n, Δλ_f) = -res_k        (3x3 blocks)
and solved in compliance (Schur) form with GMRES (optim/capturable_gmres.py).

Models (isotropic cone without Stribeck; other contacts keep the default rows):

  "w_smooth"  (A) today's w model, res_f = v_t + w λ_f, with the cone clip
              min(|λ_f| dt, μ λ_n dt) replaced by a Huber-smoothed min of
              width κ μ λ_n dt (nr.friction_smoothing = κ). Normal row = FB.
  "ac"        (B) Alart-Curnier / natural map:
              res_f = (λ_f - proj_{|.|<=μλ_n}(λ_f - ρ v_t)) / ρ,  ρ = 1/(dt k_t).
              Normal row = FB.
  "fbsoc"     (C) Fischer-Burmeister for the second-order cone with De Saxcé's
              modified velocity, replacing the normal FB row too:
              x = (μ λ_n, λ_f),  y = ρ (s/dt + μ|v_t|, μ v_t),  ρ = 1/(dt k_n),
              Φ = x + y - sqrt(x² + y² + ε² e)   (Jordan algebra),  res = Φ/ρ.
              Normal force becomes J_n λ_n (the engine's is φ_c J_n λ_n; the
              momentum residual is corrected here).

k_n, k_t are the rows' inverse effective masses J M⁻¹ Jᵀ.
Supports num_worlds == 1 (the GMRES is 1-D).
"""

import warp as wp
from ostrich.constraints.contact_constraint import CONTACT_FB_ALPHA
from ostrich.constraints.contact_constraint import resolve_body_indices
from ostrich.constraints.friction_constraint import FRICTION_CONE
from ostrich.constraints.friction_constraint import resolve_friction_frame
from ostrich.constraints.friction_constraint import resolve_stribeck_params
from ostrich.constraints.utils import compute_effective_mass
from ostrich.mechanics import compute_spatial_momentum
from ostrich.optim.system_operator import kernel_invM_Jt_matvec_direct
from ostrich.optim.capturable_gmres import CapturableGMRES

MODEL_W_SMOOTH = wp.constant(1)
MODEL_AC = wp.constant(2)
MODEL_FBSOC = wp.constant(3)
MODELS = {"w_smooth": 1, "ac": 2, "fbsoc": 3}


# --------------------------------------------------------------------------
# A: smoothed w model
# --------------------------------------------------------------------------
@wp.func
def w_smooth_and_grad(mu: float, v: wp.vec2, f: wp.vec2, fn: float, dt: float, r: float, kappa: float):
    """compute_friction_model's isotropic w with a Huber-smoothed cone clip.

    c = ½(raw + L − h(raw − L)), h(x) = |x| for |x| ≥ δ, (x² + δ²)/(2δ) inside,
    δ = κ L. Exact min away from the kink (so c ≥ 0); C¹ across it.
    Returns (w, dw/dv, dw/dλ_f, dw/dλ_n).
    """
    eps = 1e-8
    denom_eps = 1e-6 * dt
    d = v * dt
    dn = wp.sqrt(wp.dot(d, d) + eps)
    ddn_dv = d * (dt / dn)

    imp = f * dt
    raw = wp.length(imp)
    draw_df = wp.vec2(0.0, 0.0)
    if raw > 0.0:
        draw_df = imp * (dt / raw)

    L = mu * fn * dt
    dL_dn = mu * dt
    delta = kappa * L
    x = raw - L
    hp = float(1.0)  # h'(x)
    dh_ddelta = float(0.0)
    if x < 0.0:
        hp = -1.0
    if delta > 0.0 and wp.abs(x) < delta:
        hp = x / delta
        dh_ddelta = 0.5 - x * x / (2.0 * delta * delta)
    hval = wp.abs(x)
    if delta > 0.0 and wp.abs(x) < delta:
        hval = (x * x + delta * delta) / (2.0 * delta)
    c = 0.5 * (raw + L - hval)
    dc_draw = 0.5 * (1.0 - hp)
    dc_dL = 0.5 * (1.0 + hp) - 0.5 * dh_ddelta * kappa
    dc_df = draw_df * dc_draw
    dc_dn = dc_dL * dL_dn

    gap = L - c
    dgap_df = -dc_df
    dgap_dn = dL_dn - dc_dn

    sb = r * gap
    norm = wp.sqrt(dn * dn + sb * sb)
    phi = dn + sb - norm
    dphi_da = 1.0 - dn / norm
    dphi_db = r * (1.0 - sb / norm)

    D = r * c + phi + denom_eps
    N = dn - phi
    w = r * N / D

    dphi_dv = ddn_dv * dphi_da
    dphi_df = dgap_df * dphi_db
    dphi_dn = dphi_db * dgap_dn
    dN_dv = ddn_dv - dphi_dv
    dN_df = -dphi_df
    dN_dn = -dphi_dn
    dD_dv = dphi_dv
    dD_df = dc_df * r + dphi_df
    dD_dn = r * dc_dn + dphi_dn

    s = r / (D * D)
    dw_dv = (dN_dv * D - dD_dv * N) * s
    dw_df = (dN_df * D - dD_df * N) * s
    dw_dn = (dN_dn * D - N * dD_dn) * s
    if w <= 0.0 or w >= 1.0e5:
        dw_dv = wp.vec2(0.0, 0.0)
        dw_df = wp.vec2(0.0, 0.0)
        dw_dn = 0.0
    return wp.clamp(w, 0.0, 1.0e5), dw_dv, dw_df, dw_dn


# --------------------------------------------------------------------------
# C: Fischer-Burmeister on the second-order cone (float64)
# --------------------------------------------------------------------------
@wp.func
def _arrow(z: wp.vec3d):
    o = wp.float64(0.0)
    return wp.mat33d(z[0], z[1], z[2], z[1], z[0], o, z[2], o, z[0])


@wp.func
def _jsq(z: wp.vec3d):
    two = wp.float64(2.0)
    return wp.vec3d(z[0] * z[0] + z[1] * z[1] + z[2] * z[2], two * z[0] * z[1], two * z[0] * z[2])


@wp.func
def _soc_sqrt(w: wp.vec3d):
    half = wp.float64(0.5)
    nb = wp.sqrt(w[1] * w[1] + w[2] * w[2])
    l1 = wp.max(w[0] - nb, wp.float64(0.0))
    l2 = w[0] + nb
    s1 = wp.sqrt(l1)
    s2 = wp.sqrt(l2)
    u1 = wp.float64(1.0)
    u2 = wp.float64(0.0)
    if nb > wp.float64(1.0e-200):
        u1 = w[1] / nb
        u2 = w[2] / nb
    k = half * (s2 - s1)
    return wp.vec3d(half * (s1 + s2), k * u1, k * u2)


@wp.func
def fbsoc_res_grad(mu: float, fn: float, f: wp.vec2, s: float, v: wp.vec2, dt: float, rho: float):
    """res (velocity units, rows n,t1,t2), G = ∂res/∂(v_n,v_t), E = ∂res/∂(λ_n,λ_f)."""
    m = wp.float64(mu)
    R = wp.float64(rho)
    ev = wp.float64(1.0e-6)
    vx = wp.float64(v[0])
    vy = wp.float64(v[1])
    vn = wp.sqrt(vx * vx + vy * vy + ev * ev)
    hx = vx / vn
    hy = vy / vn
    x = wp.vec3d(m * wp.float64(fn), wp.float64(f[0]), wp.float64(f[1]))
    y = R * wp.vec3d(wp.float64(s) / wp.float64(dt) + m * vn, m * vx, m * vy)
    eps = wp.float64(1.0e-6) * R
    w = _jsq(x) + _jsq(y) + wp.vec3d(eps * eps, wp.float64(0.0), wp.float64(0.0))
    sq = _soc_sqrt(w)
    phi = x + y - sq
    Li = wp.inverse(_arrow(sq))
    I3 = wp.identity(n=3, dtype=wp.float64)
    Dx = I3 - Li * _arrow(x)
    Dy = I3 - Li * _arrow(y)
    o = wp.float64(0.0)
    dy_dv = wp.mat33d(wp.float64(1.0), m * hx, m * hy, o, m, o, o, o, m)
    Gd = Dy * dy_dv
    Ed = Dx * wp.mat33d(m, o, o, o, wp.float64(1.0), o, o, o, wp.float64(1.0)) / R
    res = phi / R
    G = wp.mat33(
        float(Gd[0, 0]), float(Gd[0, 1]), float(Gd[0, 2]),
        float(Gd[1, 0]), float(Gd[1, 1]), float(Gd[1, 2]),
        float(Gd[2, 0]), float(Gd[2, 1]), float(Gd[2, 2]),
    )
    E = wp.mat33(
        float(Ed[0, 0]), float(Ed[0, 1]), float(Ed[0, 2]),
        float(Ed[1, 0]), float(Ed[1, 1]), float(Ed[1, 2]),
        float(Ed[2, 0]), float(Ed[2, 1]), float(Ed[2, 2]),
    )
    return wp.vec3(float(res[0]), float(res[1]), float(res[2])), G, E


# --------------------------------------------------------------------------
# Model kernel: residual rows + 3x3 blocks
# --------------------------------------------------------------------------
@wp.kernel
def contact_model_kernel(
    body_vel: wp.array(dtype=wp.spatial_vector, ndim=2),
    body_pose: wp.array(dtype=wp.transform, ndim=2),
    body_pose_prev: wp.array(dtype=wp.transform, ndim=2),
    body_com: wp.array(dtype=wp.vec3, ndim=2),
    body_m_inv: wp.array(dtype=wp.float32, ndim=2),
    body_I_inv: wp.array(dtype=wp.mat33, ndim=2),
    shape_body: wp.array(dtype=wp.int32, ndim=2),
    shape_material_mu: wp.array(dtype=wp.float32, ndim=2),
    shape_friction_axis_local: wp.array(dtype=wp.vec3, ndim=2),
    shape_mu_perp: wp.array(dtype=wp.float32, ndim=2),
    shape_mu_stiction_scale: wp.array(dtype=wp.float32, ndim=2),
    shape_v_stribeck: wp.array(dtype=wp.float32, ndim=2),
    contact_count: wp.array(dtype=wp.int32, ndim=1),
    contact_shape0: wp.array(dtype=wp.int32, ndim=2),
    contact_shape1: wp.array(dtype=wp.int32, ndim=2),
    contact_point0: wp.array(dtype=wp.vec3, ndim=2),
    contact_point1: wp.array(dtype=wp.vec3, ndim=2),
    contact_thickness0: wp.array(dtype=wp.float32, ndim=2),
    contact_thickness1: wp.array(dtype=wp.float32, ndim=2),
    contact_normal: wp.array(dtype=wp.vec3, ndim=2),
    force_n: wp.array(dtype=wp.float32, ndim=2),
    force_f: wp.array(dtype=wp.float32, ndim=2),
    J_f: wp.array(dtype=wp.spatial_vector, ndim=3),
    mask_f: wp.array(dtype=wp.float32, ndim=2),
    C_n: wp.array(dtype=wp.float32, ndim=2),
    C_f: wp.array(dtype=wp.float32, ndim=2),
    sigma: wp.array(dtype=wp.float32, ndim=2),
    dt: float,
    model: wp.int32,
    kappa: float,
    compliance_f: float,
    fb_eps_sq: float,
    friction_mode: wp.int32,
    linear: wp.int32,
    linear_gap: wp.int32,
    # Outputs
    G3: wp.array(dtype=wp.mat33, ndim=2),
    E3: wp.array(dtype=wp.mat33, ndim=2),
    res_n: wp.array(dtype=wp.float32, ndim=2),
    res_f: wp.array(dtype=wp.float32, ndim=2),
    res_d: wp.array(dtype=wp.spatial_vector, ndim=2),
    J_n: wp.array(dtype=wp.spatial_vector, ndim=3),
):
    w_idx, k = wp.tid()
    i0 = 2 * k
    i1 = 2 * k + 1
    if linear != 0:
        G3[w_idx, k] = wp.identity(n=3, dtype=wp.float32)
        E3[w_idx, k] = wp.mat33(dt * C_n[w_idx, k], 0.0, 0.0,
                                0.0, dt * C_f[w_idx, i0], 0.0,
                                0.0, 0.0, dt * C_f[w_idx, i1])
    if k >= contact_count[w_idx] or friction_mode != FRICTION_CONE:
        return
    shape0 = contact_shape0[w_idx, k]
    shape1 = contact_shape1[w_idx, k]
    if shape0 == shape1:
        return
    body0, body1 = resolve_body_indices(w_idx, shape0, shape1, shape_body)

    pose0 = wp.transform_identity()
    pose1 = wp.transform_identity()
    pose0_prev = wp.transform_identity()
    pose1_prev = wp.transform_identity()
    vel0 = wp.spatial_vector()
    vel1 = wp.spatial_vector()
    m_inv0 = float(0.0)
    m_inv1 = float(0.0)
    I_inv0 = wp.mat33(0.0)
    I_inv1 = wp.mat33(0.0)
    n = contact_normal[w_idx, k]
    th0 = contact_thickness0[w_idx, k]
    th1 = contact_thickness1[w_idx, k]
    p0l = contact_point0[w_idx, k]
    p1l = contact_point1[w_idx, k]
    Jn0 = wp.spatial_vector()
    Jn1 = wp.spatial_vector()
    if body0 >= 0:
        pose0 = body_pose[w_idx, body0]
        pose0_prev = body_pose_prev[w_idx, body0]
        vel0 = body_vel[w_idx, body0]
        m_inv0 = body_m_inv[w_idx, body0]
        I_inv0 = body_I_inv[w_idx, body0]
        lever0 = wp.transform_point(pose0_prev, p0l) - th0 * n - wp.transform_point(pose0_prev, body_com[w_idx, body0])
        Jn0 = wp.spatial_vector(n, wp.cross(lever0, n))
    if body1 >= 0:
        pose1 = body_pose[w_idx, body1]
        pose1_prev = body_pose_prev[w_idx, body1]
        vel1 = body_vel[w_idx, body1]
        m_inv1 = body_m_inv[w_idx, body1]
        I_inv1 = body_I_inv[w_idx, body1]
        lever1 = wp.transform_point(pose1_prev, p1l) + th1 * n - wp.transform_point(pose1_prev, body_com[w_idx, body1])
        Jn1 = wp.spatial_vector(-n, wp.cross(lever1, -n))

    t1, t2, mu_x, mu_y = resolve_friction_frame(
        n,
        shape_friction_axis_local[w_idx, shape0], pose0_prev, body0,
        shape_friction_axis_local[w_idx, shape1], pose1_prev, body1,
        shape_material_mu[w_idx, shape0], shape_mu_perp[w_idx, shape0],
        shape_material_mu[w_idx, shape1], shape_mu_perp[w_idx, shape1],
    )
    if mu_x != mu_y:
        return
    stiction, v_str = resolve_stribeck_params(
        shape_mu_stiction_scale[w_idx, shape0], shape_v_stribeck[w_idx, shape0],
        shape_mu_stiction_scale[w_idx, shape1], shape_v_stribeck[w_idx, shape1],
    )
    if stiction > 0.0 and v_str > 0.0:
        return

    fric = mask_f[w_idx, i0] > 0.0
    J1_0 = J_f[w_idx, i0, 0]
    J1_1 = J_f[w_idx, i0, 1]
    J2_0 = J_f[w_idx, i1, 0]
    J2_1 = J_f[w_idx, i1, 1]
    v = wp.vec2(wp.dot(J1_0, vel0) + wp.dot(J1_1, vel1), wp.dot(J2_0, vel0) + wp.dot(J2_1, vel1))
    lam = wp.vec2(force_f[w_idx, i0], force_f[w_idx, i1])
    fn = force_n[w_idx, k]
    if not fric:
        v = wp.vec2(0.0, 0.0)
        lam = wp.vec2(0.0, 0.0)

    if model == MODEL_FBSOC:
        kn = compute_effective_mass(pose0_prev, pose1_prev, Jn0, Jn1, m_inv0, I_inv0, m_inv1, I_inv1, body0, body1)
        p0 = wp.transform_point(pose0, p0l) - th0 * n
        p1 = wp.transform_point(pose1, p1l) + th1 * n
        sd = wp.dot(n, p0 - p1)
        if linear_gap != 0:
            p0p = wp.transform_point(pose0_prev, p0l) - th0 * n
            p1p = wp.transform_point(pose1_prev, p1l) + th1 * n
            sd = wp.dot(n, p0p - p1p) + dt * (wp.dot(Jn0, vel0) + wp.dot(Jn1, vel1))
        # Undo the engine's φ_c scaling of the normal force: F_d gets -dt J_n λ_n.
        A = CONTACT_FB_ALPHA * sd
        B = dt * dt * kn * fn
        phi_c = CONTACT_FB_ALPHA * (1.0 - A / wp.sqrt(A * A + B * B + fb_eps_sq))
        corr = -dt * (1.0 - phi_c) * fn
        if body0 >= 0:
            wp.atomic_add(res_d, w_idx, body0, corr * Jn0)
        if body1 >= 0:
            wp.atomic_add(res_d, w_idx, body1, corr * Jn1)
        rho = 1.0 / (dt * kn)
        res, G, E = fbsoc_res_grad(mu_x, fn, lam, sd, v, dt, rho)
        res_n[w_idx, k] = res[0]
        if fric:
            res_f[w_idx, i0] = res[1]
            res_f[w_idx, i1] = res[2]
        if linear != 0:
            J_n[w_idx, k, 0] = Jn0
            J_n[w_idx, k, 1] = Jn1
            G3[w_idx, k] = G
            E3[w_idx, k] = E
        return

    if not fric:
        return
    k1 = compute_effective_mass(pose0_prev, pose1_prev, J1_0, J1_1, m_inv0, I_inv0, m_inv1, I_inv1, body0, body1)
    k2 = compute_effective_mass(pose0_prev, pose1_prev, J2_0, J2_1, m_inv0, I_inv0, m_inv1, I_inv1, body0, body1)
    kt = 0.5 * (k1 + k2)
    sg = sigma[w_idx, k]
    I2 = wp.identity(n=2, dtype=wp.float32)
    Gf = I2
    Ef = wp.mat22(0.0, 0.0, 0.0, 0.0)
    hf = wp.vec2(0.0, 0.0)
    rf = v
    if model == MODEL_W_SMOOTH:
        w, dw_dv, dw_df, dw_dn = w_smooth_and_grad(mu_x, v, lam, fn, dt, kt, kappa)
        rf = v + w * lam
        Gf = I2 + wp.outer(lam, dw_dv)
        Ef = (w + dt * compliance_f) * I2 + wp.outer(lam, dw_df)
        hf = lam * dw_dn
    else:  # MODEL_AC
        rho = 1.0 / (dt * kt)
        R = mu_x * wp.max(fn, 0.0)
        dR_dn = float(0.0)
        if fn > 0.0:
            dR_dn = mu_x
        yv = lam - rho * v
        ny = wp.length(yv)
        if ny > R:
            yh = yv / ny
            K = (R / ny) * (I2 - wp.outer(yh, yh))
            rf = (lam - R * yh) / rho
            Gf = K
            Ef = (I2 - K) / rho
            hf = -dR_dn * yh / rho
    res_f[w_idx, i0] = rf[0]
    res_f[w_idx, i1] = rf[1]
    if linear != 0:
        # Normal row unchanged (FB, possibly σ-rescaled); friction columns for
        # λ_n act on the solved variable μ = σ Δλ_n.
        G3[w_idx, k] = wp.mat33(1.0, 0.0, 0.0,
                                0.0, Gf[0, 0], Gf[0, 1],
                                0.0, Gf[1, 0], Gf[1, 1])
        E3[w_idx, k] = wp.mat33(dt * C_n[w_idx, k], 0.0, 0.0,
                                hf[0] / sg, Ef[0, 0], Ef[0, 1],
                                hf[1] / sg, Ef[1, 0], Ef[1, 1])


# --------------------------------------------------------------------------
# Generalised Schur operator, rhs, Jacobi
# --------------------------------------------------------------------------
@wp.func
def _row_of(c: int, offset_n: int, offset_f: int, nk: int):
    """(contact k, local row 0=n/1=t1/2=t2), or k = -1 for a non-contact row."""
    k = int(-1)
    li = int(0)
    if c >= offset_f and c < offset_f + 2 * nk:
        k = (c - offset_f) / 2
        li = 1 + (c - offset_f) % 2
    elif c >= offset_n and c < offset_n + nk:
        k = c - offset_n
    return k, li


@wp.func
def _jdot(J_values: wp.array(dtype=wp.spatial_vector, ndim=3),
          body_idx: wp.array(dtype=wp.int32, ndim=3),
          vec: wp.array(dtype=wp.spatial_vector, ndim=2), w: int, c: int):
    r = float(0.0)
    b1 = body_idx[w, c, 0]
    b2 = body_idx[w, c, 1]
    if b1 >= 0:
        r += wp.dot(J_values[w, c, 0], vec[w, b1])
    if b2 >= 0:
        r += wp.dot(J_values[w, c, 1], vec[w, b2])
    return r


@wp.kernel
def _cm_matvec_kernel(
    dyn: wp.array(dtype=wp.spatial_vector, ndim=2),
    J_values: wp.array(dtype=wp.spatial_vector, ndim=3),
    body_idx: wp.array(dtype=wp.int32, ndim=3),
    mask: wp.array(dtype=wp.float32, ndim=2),
    C_values: wp.array(dtype=wp.float32, ndim=2),
    G3: wp.array(dtype=wp.mat33, ndim=2),
    E3: wp.array(dtype=wp.mat33, ndim=2),
    offset_n: int,
    offset_f: int,
    nk: int,
    dt: float,
    reg: float,
    x: wp.array(dtype=wp.float32, ndim=2),
    y: wp.array(dtype=wp.float32, ndim=2),
    alpha: float,
    beta: float,
    z: wp.array(dtype=wp.float32, ndim=2),
):
    w, c = wp.tid()
    Ax = float(0.0)
    if mask[w, c] > 0.0:
        k, li = _row_of(c, offset_n, offset_f, nk)
        if k >= 0:
            rows = wp.vec3i(offset_n + k, offset_f + 2 * k, offset_f + 2 * k + 1)
            G = G3[w, k]
            E = E3[w, k]
            for j in range(3):
                rj = rows[j]
                if mask[w, rj] > 0.0:
                    Ax += G[li, j] * _jdot(J_values, body_idx, dyn, w, rj) + E[li, j] * x[w, rj] / dt
            Ax += reg * x[w, c]
        else:
            Ax = _jdot(J_values, body_idx, dyn, w, c) + (C_values[w, c] + reg) * x[w, c]
    r = alpha * Ax
    if beta != 0.0:
        r += beta * y[w, c]
    z[w, c] = r


@wp.kernel
def _invM_kernel(m_inv: wp.array(dtype=wp.float32, ndim=2), I_inv: wp.array(dtype=wp.mat33, ndim=2),
                 v: wp.array(dtype=wp.spatial_vector, ndim=2), out: wp.array(dtype=wp.spatial_vector, ndim=2)):
    w, b = wp.tid()
    out[w, b] = compute_spatial_momentum(m_inv[w, b], I_inv[w, b], v[w, b])


@wp.kernel
def _cm_rhs_kernel(
    dyn_r: wp.array(dtype=wp.spatial_vector, ndim=2),
    J_values: wp.array(dtype=wp.spatial_vector, ndim=3),
    body_idx: wp.array(dtype=wp.int32, ndim=3),
    mask: wp.array(dtype=wp.float32, ndim=2),
    res_c: wp.array(dtype=wp.float32, ndim=2),
    G3: wp.array(dtype=wp.mat33, ndim=2),
    offset_n: int,
    offset_f: int,
    nk: int,
    dt: float,
    rhs: wp.array(dtype=wp.float32, ndim=2),
):
    w, c = wp.tid()
    rhs[w, c] = 0.0
    if mask[w, c] == 0.0:
        return
    k, li = _row_of(c, offset_n, offset_f, nk)
    a = float(0.0)
    if k >= 0:
        rows = wp.vec3i(offset_n + k, offset_f + 2 * k, offset_f + 2 * k + 1)
        G = G3[w, k]
        for j in range(3):
            rj = rows[j]
            if mask[w, rj] > 0.0:
                a += G[li, j] * _jdot(J_values, body_idx, dyn_r, w, rj)
    else:
        a = _jdot(J_values, body_idx, dyn_r, w, c)
    rhs[w, c] = (a - res_c[w, c]) / dt


@wp.kernel
def _cm_jacobi_kernel(
    m_inv: wp.array(dtype=wp.float32, ndim=2),
    I_inv: wp.array(dtype=wp.mat33, ndim=2),
    J_values: wp.array(dtype=wp.spatial_vector, ndim=3),
    body_idx: wp.array(dtype=wp.int32, ndim=3),
    mask: wp.array(dtype=wp.float32, ndim=2),
    C_values: wp.array(dtype=wp.float32, ndim=2),
    G3: wp.array(dtype=wp.mat33, ndim=2),
    E3: wp.array(dtype=wp.mat33, ndim=2),
    offset_n: int,
    offset_f: int,
    nk: int,
    dt: float,
    reg: float,
    P_inv: wp.array(dtype=wp.float32, ndim=2),
):
    w, c = wp.tid()
    P_inv[w, c] = 0.0
    if mask[w, c] == 0.0:
        return
    a = float(0.0)
    for s in range(2):
        b = body_idx[w, c, s]
        if b >= 0:
            J = J_values[w, c, s]
            a += wp.dot(J, compute_spatial_momentum(m_inv[w, b], I_inv[w, b], J))
    diag = a + C_values[w, c]
    k, li = _row_of(c, offset_n, offset_f, nk)
    if k >= 0:
        d = G3[w, k][li, li] * a + E3[w, k][li, li] / dt
        if d > 1.0e-6 * a:
            diag = d
    P_inv[w, c] = 1.0 / (diag + reg + 1.0e-6)


class ContactModelSolver:
    def __init__(self, engine, model: str):
        d = engine.dims
        if d.N_w != 1:
            raise NotImplementedError("nr.friction_model != 'w' supports num_worlds == 1")
        self.e = engine
        self.model = MODELS[model]
        dev = engine.device
        self.G3 = wp.zeros((d.N_w, d.contact_count), dtype=wp.mat33, device=dev)
        self.E3 = wp.zeros((d.N_w, d.contact_count), dtype=wp.mat33, device=dev)
        self._ones = wp.ones((d.N_w, d.contact_count), dtype=wp.float32, device=dev)
        self._P_inv = wp.zeros((d.N_w, d.N_c), dtype=wp.float32, device=dev)
        self._dyn = wp.zeros((d.N_w, d.N_b), dtype=wp.spatial_vector, device=dev)
        m = max(engine.config.linear.max_iters, 1)
        self.gmres = CapturableGMRES(d.N_c, m, dev)
        # linear.solver="gmres_fused": the whole GMRES solve in one launch
        # (optim/gmres_fused.py).
        self.gmres_fused = None
        if engine.config.linear.solver == "gmres_fused":
            from ostrich.optim.gmres_fused import FusedContactGMRES

            self.gmres_fused = FusedContactGMRES(d.N_w, d.N_c, d.N_b, m, dev)

    def _common(self):
        d = self.e.dims
        return [d.offset_n, d.offset_f, d.contact_count, self.e.data.dt]

    def apply(self, linear: bool):
        """Overwrite the contact rows of data.res (and, for fbsoc, the normal
        force in res_d and J_n); with linear=True also fill G3, E3."""
        e, d = self.e, self.e.dims
        m, c, data, cfg = e.ostrich_model, e.ostrich_contacts, e.data, e.config
        sigma = e._contact_sigma if e._contact_sigma is not None else self._ones
        wp.launch(
            contact_model_kernel, dim=(d.N_w, d.contact_count),
            inputs=[data.body_vel, data.body_pose, data.body_pose_prev, m.body_com, m.body_inv_mass,
                    m.body_inv_inertia, m.shape_body, m.shape_material_mu, m.shape_friction_axis_local,
                    m.shape_mu_perp, m.shape_mu_stiction_scale, m.shape_v_stribeck,
                    c.contact_count, c.contact_shape0, c.contact_shape1, c.contact_point0, c.contact_point1,
                    c.contact_thickness0, c.contact_thickness1, c.contact_normal,
                    data.constr_force.n, data.constr_force.f, data.J_values.f, data.constr_active_mask.f,
                    data.C_values.n, data.C_values.f, sigma, data.dt, self.model,
                    cfg.nr.friction_smoothing, cfg.compliance.friction,
                    cfg.compliance.contact_fb_smooth_eps_sq, cfg.relaxation.friction_mode, int(linear),
                    int(cfg.nr.contact_gap == "linear")],
            outputs=[self.G3, self.E3, data.res.c.n, data.res.c.f, data.res.d_spatial, data.J_values.n],
            device=e.device,
        )
        data.res.sync_to_float()

    def _matvec(self, x, y, z, alpha, beta):
        e, d = self.e, self.e.dims
        self._dyn.zero_()
        wp.launch(kernel_invM_Jt_matvec_direct, dim=(d.N_w, d.N_c),
                  inputs=[x, e.data.J_values.full, e.data.constr_body_idx.full,
                          e.data.constr_active_mask.full, e.ostrich_model.body_inv_mass,
                          e.data.world_inv_inertia],
                  outputs=[self._dyn], device=e.device)
        wp.launch(_cm_matvec_kernel, dim=(d.N_w, d.N_c),
                  inputs=[self._dyn, e.data.J_values.full, e.data.constr_body_idx.full,
                          e.data.constr_active_mask.full, e.data.C_values.full, self.G3, self.E3,
                          *self._common(), e.config.linear.regularization, x, y, alpha, beta],
                  outputs=[z], device=e.device)

    def solve(self):
        """Builds the rhs from data.res; writes data.dconstr_force."""
        e, d = self.e, self.e.dims
        data, cfg = e.data, e.config
        wp.launch(_invM_kernel, dim=(d.N_w, d.N_b),
                  inputs=[e.ostrich_model.body_inv_mass, data.world_inv_inertia, data.res.d_spatial],
                  outputs=[self._dyn], device=e.device)
        wp.launch(_cm_rhs_kernel, dim=(d.N_w, d.N_c),
                  inputs=[self._dyn, data.J_values.full, data.constr_body_idx.full,
                          data.constr_active_mask.full, data.res.c.full, self.G3, *self._common()],
                  outputs=[data.rhs], device=e.device)
        wp.launch(_cm_jacobi_kernel, dim=(d.N_w, d.N_c),
                  inputs=[e.ostrich_model.body_inv_mass, data.world_inv_inertia, data.J_values.full,
                          data.constr_body_idx.full, data.constr_active_mask.full, data.C_values.full,
                          self.G3, self.E3, *self._common(), cfg.linear.regularization],
                  outputs=[self._P_inv], device=e.device)
        if self.gmres_fused is not None:
            self.gmres_fused.solve(self, data.rhs, data.dconstr_force.full, self._P_inv,
                                   cfg.linear.tol, cfg.linear.atol)
            return
        n = d.N_c
        self.gmres.solve(self._matvec, self._P_inv.reshape((n,)), data.rhs.reshape((n,)),
                         data.dconstr_force.full.reshape((n,)), cfg.linear.tol, cfg.linear.atol)
