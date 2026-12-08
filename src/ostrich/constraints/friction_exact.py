"""Exact Newton linearisation of the friction rows (nr.friction_linearization="exact").

The friction residual per contact is res_f = v_t + w(v_t, λ_f, λ_n) λ_f, with
the scalar weight w from `compute_friction_model` (isotropic cone branch).
The default Newton matrix freezes w; its rows are
    J_t Δu + (w + dt·compliance) Δλ_f = -res_f.
The exact rows are
    G J_t Δu + E Δλ_f + h Δλ_n = -res_f,
    G = I + λ_f ⊗ ∂w/∂v_t,  E = (w + dt·compliance) I + λ_f ⊗ ∂w/∂λ_f,
    h = λ_f ∂w/∂λ_n,
which is not symmetric. This kernel writes G, E, h per contact after
`compute_linear_system`, reading the J_t, C_f and active mask it assembled.

Requires w evaluated at the current iterate (prev_iter == current and
w_relaxation == 1), which the engine arranges in exact mode.

Covered: isotropic Coulomb cone without Stribeck. Other contacts (elliptical
cone, Stribeck, bilateral rungs) get the frozen blocks G = I, E = dt·C_f I,
h = 0, i.e. today's linearisation.
"""

import warp as wp

from .contact_constraint import resolve_body_indices
from .friction_constraint import FRICTION_CONE
from .friction_constraint import resolve_friction_frame
from .friction_constraint import resolve_stribeck_params
from .utils import compute_effective_mass


@wp.func
def friction_w_and_grad_iso(
    mu: float,
    v: wp.vec2,
    f: wp.vec2,
    fn: float,
    dt: float,
    r: float,
):
    """w of the isotropic branch of compute_friction_model and its gradient.

    Mirrors that code line by line: d = v dt, |d|_eps, impulse norm clamped to
    the cone limit mu fn dt, FB(|d|, gap) with beta = r, w = r (|d| - φ) / D.
    Returns (w, dw/dv, dw/dλ_f, dw/dλ_n); zero gradient where w is clamped.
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

    limit = mu * fn * dt
    c = raw
    dc_df = draw_df
    dc_dn = float(0.0)
    if raw >= limit:
        c = limit
        dc_df = wp.vec2(0.0, 0.0)
        dc_dn = mu * dt

    gap = limit - c
    dgap_df = -dc_df
    dgap_dn = mu * dt - dc_dn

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


@wp.kernel
def friction_exact_blocks_kernel(
    body_vel: wp.array(dtype=wp.spatial_vector, ndim=2),
    body_pose_prev: wp.array(dtype=wp.transform, ndim=2),
    force_f: wp.array(dtype=wp.float32, ndim=2),
    force_n: wp.array(dtype=wp.float32, ndim=2),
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
    contact_normal: wp.array(dtype=wp.vec3, ndim=2),
    J_f: wp.array(dtype=wp.spatial_vector, ndim=3),
    C_f: wp.array(dtype=wp.float32, ndim=2),
    mask_f: wp.array(dtype=wp.float32, ndim=2),
    dt: float,
    friction_mode: wp.int32,
    use_exact: wp.int32,
    # Outputs
    G_out: wp.array(dtype=wp.mat22, ndim=2),
    E_out: wp.array(dtype=wp.mat22, ndim=2),
    h_out: wp.array(dtype=wp.vec2, ndim=2),
):
    w_idx, k = wp.tid()
    i0 = 2 * k
    i1 = 2 * k + 1

    G_out[w_idx, k] = wp.identity(n=2, dtype=wp.float32)
    E_out[w_idx, k] = wp.mat22(dt * C_f[w_idx, i0], 0.0, 0.0, dt * C_f[w_idx, i1])
    h_out[w_idx, k] = wp.vec2(0.0, 0.0)

    if use_exact == 0 or k >= contact_count[w_idx] or mask_f[w_idx, i0] == 0.0:
        return
    if friction_mode != FRICTION_CONE:
        return

    shape0 = contact_shape0[w_idx, k]
    shape1 = contact_shape1[w_idx, k]
    body0, body1 = resolve_body_indices(w_idx, shape0, shape1, shape_body)

    pose0_prev = wp.transform_identity()
    pose1_prev = wp.transform_identity()
    vel0 = wp.spatial_vector()
    vel1 = wp.spatial_vector()
    m_inv0 = float(0.0)
    m_inv1 = float(0.0)
    I_inv0 = wp.mat33(0.0)
    I_inv1 = wp.mat33(0.0)
    if body0 >= 0:
        pose0_prev = body_pose_prev[w_idx, body0]
        vel0 = body_vel[w_idx, body0]
        m_inv0 = body_m_inv[w_idx, body0]
        I_inv0 = body_I_inv[w_idx, body0]
    if body1 >= 0:
        pose1_prev = body_pose_prev[w_idx, body1]
        vel1 = body_vel[w_idx, body1]
        m_inv1 = body_m_inv[w_idx, body1]
        I_inv1 = body_I_inv[w_idx, body1]

    n = contact_normal[w_idx, k]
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

    J1_0 = J_f[w_idx, i0, 0]
    J1_1 = J_f[w_idx, i0, 1]
    J2_0 = J_f[w_idx, i1, 0]
    J2_1 = J_f[w_idx, i1, 1]
    v = wp.vec2(
        wp.dot(J1_0, vel0) + wp.dot(J1_1, vel1),
        wp.dot(J2_0, vel0) + wp.dot(J2_1, vel1),
    )
    r1 = compute_effective_mass(pose0_prev, pose1_prev, J1_0, J1_1, m_inv0, I_inv0, m_inv1, I_inv1, body0, body1)
    r2 = compute_effective_mass(pose0_prev, pose1_prev, J2_0, J2_1, m_inv0, I_inv0, m_inv1, I_inv1, body0, body1)
    r = 0.5 * (r1 + r2)

    lam = wp.vec2(force_f[w_idx, i0], force_f[w_idx, i1])
    w, dw_dv, dw_df, dw_dn = friction_w_and_grad_iso(mu_x, v, lam, force_n[w_idx, k], dt, r)

    G_out[w_idx, k] = wp.identity(n=2, dtype=wp.float32) + wp.outer(lam, dw_dv)
    E_out[w_idx, k] = wp.mat22(dt * C_f[w_idx, i0], 0.0, 0.0, dt * C_f[w_idx, i1]) + wp.outer(lam, dw_df)
    h_out[w_idx, k] = lam * dw_dn
