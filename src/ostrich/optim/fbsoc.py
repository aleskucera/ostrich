"""Fischer-Burmeister second-order-cone contact (nr.friction_model="fbsoc").

Each contact's normal and friction rows are one 3-vector equation, solved by
Newton with its exact derivative (the default "w" model freezes its friction
weight instead). With the contact force and velocity

    x = (μ λ_n, λ_f)                        force, must lie in the cone |λ_f| <= μ λ_n
    y = ρ (s/dt + μ|v_t|, μ v_t)            velocity, De Saxcé's modified form

(s the gap at the end of the step, v_t the tangential slip, ρ = 1/(dt k_n),
k_n = J_n M⁻¹ J_nᵀ) the residual is

    res = (x + y - sqrt(x² + y² + ε² e)) / ρ        (square and root in the cone's
                                                    Jordan algebra, e = (1, 0, 0))

which is zero exactly when x is in the cone, y in its dual and x ⟂ y: no
contact, sticking and sliding in one equation. All rows are in velocity
units. The Newton rows per contact k are

    G_k (J_n Δu, J_t Δu) + E_k (Δλ_n, Δλ_f) = -res_k        (3x3 blocks G, E),

a non-symmetric system, solved in compliance (Schur) form by GMRES
(optim/capturable_gmres.py, or optim/gmres_fused.py in one launch).

On top of rigid contact:
  - compliance.fbsoc_normal / fbsoc_tangential: elastic give per unit force,
    in the residual (gap s + c_n λ_n, slip v_t + (c_t/dt) λ_f);
  - moving shapes (ShapeMotion): a shape's material moves relative to its body
    (tracks, conveyors), which shifts the slip and the predicted gap;
  - driven belts: the belt speed is the velocity of a slider body, solved with
    the rest (see ShapeMotion).

Isotropic Coulomb friction, friction mode "cone" and contact mode
"complementarity" only; no gradients.
"""

import numpy as np
import warp as wp
from ostrich.constraints.contact_constraint import contact_complementarity
from ostrich.constraints.contact_constraint import contact_jacobians_and_gap
from ostrich.constraints.contact_constraint import resolve_body_indices
from ostrich.constraints.friction_constraint import resolve_friction_frame
from ostrich.constraints.utils import compute_effective_mass
from ostrich.mechanics import compute_spatial_momentum
from ostrich.optim.system_operator import kernel_invM_Jt_matvec_direct

from .block_utils import jdot
from .capturable_gmres import CapturableGMRES

SLIP_EPS = wp.constant(wp.float64(1.0e-6))  # m/s, smooths |v_t| at zero slip
FB_EPS_REL = wp.constant(wp.float64(1.0e-6))  # ε / ρ of the FB root: keeps its derivative finite
JACOBI_MIN_REL = wp.constant(1.0e-6)  # Jacobi: below this times J M⁻¹ Jᵀ, use J M⁻¹ Jᵀ + C instead
JACOBI_FLOOR = wp.constant(1.0e-6)  # Jacobi: added to every diagonal entry


# --------------------------------------------------------------------------
# The cone function (float64: the root and the inverse lose too much in float32)
# --------------------------------------------------------------------------
@wp.func
def _arrow(z: wp.vec3d):
    """Arrow matrix of z: z ∘ a = arrow(z) a (Jordan product)."""
    o = wp.float64(0.0)
    return wp.mat33d(z[0], z[1], z[2], z[1], z[0], o, z[2], o, z[0])


@wp.func
def _jordan_square(z: wp.vec3d):
    two = wp.float64(2.0)
    return wp.vec3d(z[0] * z[0] + z[1] * z[1] + z[2] * z[2], two * z[0] * z[1], two * z[0] * z[2])


@wp.func
def _jordan_sqrt(w: wp.vec3d):
    """Square root in the cone's Jordan algebra, via the spectral decomposition
    w = l1 u1 + l2 u2 (eigenvalues w0 -/+ |w_t|, clamped at 0)."""
    half = wp.float64(0.5)
    nb = wp.sqrt(w[1] * w[1] + w[2] * w[2])
    l1 = wp.max(w[0] - nb, wp.float64(0.0))
    l2 = w[0] + nb
    s1 = wp.sqrt(l1)
    s2 = wp.sqrt(l2)
    u1 = wp.float64(1.0)
    u2 = wp.float64(0.0)
    if nb > wp.float64(0.0):
        u1 = w[1] / nb
        u2 = w[2] / nb
    k = half * (s2 - s1)
    return wp.vec3d(half * (s1 + s2), k * u1, k * u2)


@wp.func
def _to_f32(M: wp.mat33d):
    return wp.mat33(
        float(M[0, 0]), float(M[0, 1]), float(M[0, 2]),
        float(M[1, 0]), float(M[1, 1]), float(M[1, 2]),
        float(M[2, 0]), float(M[2, 1]), float(M[2, 2]),
    )


@wp.func
def fbsoc_residual(mu: float, fn: float, f: wp.vec2, s: float, v: wp.vec2, dt: float, rho: float,
                   c_n: float, c_t: float):
    """The contact's residual (rows n, t1, t2) and its derivatives
    G = ∂res/∂(v_n, v_t), E = ∂res/∂(λ_n, λ_f).

    s: predicted gap (m), v: tangential slip (m/s), fn, f: normal and friction
    force; c_n, c_t: normal and tangential compliance divided by dt."""
    m = wp.float64(mu)
    R = wp.float64(rho)
    o = wp.float64(0.0)
    one = wp.float64(1.0)
    cn = wp.float64(c_n)
    ct = wp.float64(c_t)
    # slip including the elastic part c_t λ_f
    vx = wp.float64(v[0]) + ct * wp.float64(f[0])
    vy = wp.float64(v[1]) + ct * wp.float64(f[1])
    vt = wp.sqrt(vx * vx + vy * vy + SLIP_EPS * SLIP_EPS)
    x = wp.vec3d(m * wp.float64(fn), wp.float64(f[0]), wp.float64(f[1]))
    y = R * wp.vec3d(wp.float64(s) / wp.float64(dt) + cn * wp.float64(fn) + m * vt, m * vx, m * vy)
    eps = FB_EPS_REL * R
    root = _jordan_sqrt(_jordan_square(x) + _jordan_square(y) + wp.vec3d(eps * eps, o, o))
    phi = x + y - root
    # dφ/dx and dφ/dy: I - arrow(root)⁻¹ arrow(x or y)
    L_inv = wp.inverse(_arrow(root))
    I3 = wp.identity(n=3, dtype=wp.float64)
    Dx = I3 - L_inv * _arrow(x)
    Dy = I3 - L_inv * _arrow(y)
    dy_dv = wp.mat33d(one, m * vx / vt, m * vy / vt, o, m, o, o, o, m)  # ∂(y/ρ)/∂(v_n, v_t)
    G = Dy * dy_dv
    E = Dx * wp.mat33d(m, o, o, o, one, o, o, o, one) / R
    E = E + Dy * wp.mat33d(cn, o, o, o, o, o, o, o, o)
    E = E + G * wp.mat33d(o, o, o, o, ct, o, o, o, ct)
    res = phi / R
    return wp.vec3(float(res[0]), float(res[1]), float(res[2])), _to_f32(G), _to_f32(E)


# --------------------------------------------------------------------------
# Moving shapes and driven belts
# --------------------------------------------------------------------------
@wp.struct
class ShapeMotion:
    """Per-shape motion relative to the shape's body, shape (N_w, n_shapes).

    Moving shapes: the material of the shape at body-frame point p moves with
        u = lin + ang x (p - org)        (body frame)
    relative to its body; all zero for ordinary shapes.

    Driven belts: belt_body[shape] = B >= 0 makes the material move at s * dir
    (body frame) where s is the world-x velocity of body B, a slider whose joint
    drive is the motor. Contacts of such a shape with a static shape take B into
    their free body slot, so s is an unknown of the solve and the contact force
    loads the belt. Against a dynamic body, `lin` (the caller's lagged s * dir)
    is used instead."""

    lin: wp.array(dtype=wp.vec3, ndim=2)
    ang: wp.array(dtype=wp.vec3, ndim=2)
    org: wp.array(dtype=wp.vec3, ndim=2)
    belt_body: wp.array(dtype=wp.int32, ndim=2)
    belt_dir: wp.array(dtype=wp.vec3, ndim=2)


@wp.func
def _surface_velocity(motion: ShapeMotion, w: int, shape: int, body: int, pose_prev: wp.transform,
                      p_local: wp.vec3):
    """World velocity of the material of `shape` at body-frame point p_local,
    relative to its body (0 for static and ordinary shapes)."""
    if body < 0 or shape < 0:
        return wp.vec3(0.0)
    u = motion.lin[w, shape] + wp.cross(motion.ang[w, shape], p_local - motion.org[w, shape])
    return wp.quat_rotate(wp.transform_get_rotation(pose_prev), u)


@wp.func
def _driven_belt(motion: ShapeMotion, w: int, shape0: int, shape1: int, body0: int, body1: int,
                 pose0_prev: wp.transform, pose1_prev: wp.transform):
    """(belt body B or -1, the slot B takes (the static shape's empty one),
    belt direction in world) for a contact of a belt shape with a static shape."""
    if body0 >= 0 and body1 < 0:
        b = motion.belt_body[w, shape0]
        if b >= 0:
            return b, 1, wp.quat_rotate(wp.transform_get_rotation(pose0_prev), motion.belt_dir[w, shape0])
    if body1 >= 0 and body0 < 0:
        b = motion.belt_body[w, shape1]
        if b >= 0:
            return b, 0, wp.quat_rotate(wp.transform_get_rotation(pose1_prev), motion.belt_dir[w, shape1])
    return -1, 0, wp.vec3(0.0)


@wp.func
def _x_column(c: float):
    """Jacobian block acting on a slider body's world-x velocity only."""
    return wp.spatial_vector(c, 0.0, 0.0, 0.0, 0.0, 0.0)


# --------------------------------------------------------------------------
# Residual rows and 3x3 blocks
# --------------------------------------------------------------------------
@wp.kernel
def fbsoc_kernel(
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
    motion: ShapeMotion,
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
    mask_f: wp.array(dtype=wp.float32, ndim=2),
    C_n: wp.array(dtype=wp.float32, ndim=2),
    C_f: wp.array(dtype=wp.float32, ndim=2),
    dt: float,
    compliance_n: float,
    compliance_t: float,
    fb_eps_sq: float,
    linear: wp.int32,
    linear_gap: wp.int32,
    # in/out: the engine's rows, overwritten for this contact
    J_f: wp.array(dtype=wp.spatial_vector, ndim=3),
    J_n: wp.array(dtype=wp.spatial_vector, ndim=3),
    body_idx_n: wp.array(dtype=wp.int32, ndim=3),
    body_idx_f: wp.array(dtype=wp.int32, ndim=3),
    res_n: wp.array(dtype=wp.float32, ndim=2),
    res_f: wp.array(dtype=wp.float32, ndim=2),
    res_d: wp.array(dtype=wp.spatial_vector, ndim=2),
    # out (linear != 0)
    G3: wp.array(dtype=wp.mat33, ndim=2),
    E3: wp.array(dtype=wp.mat33, ndim=2),
):
    """Replaces contact k's normal and friction rows (residual; with linear,
    also J_n and the 3x3 blocks) by the fbsoc ones. Slots past the contact
    count keep the engine's rows, as diagonal blocks."""
    w, k = wp.tid()
    i0 = 2 * k
    i1 = 2 * k + 1
    if linear != 0:
        G3[w, k] = wp.identity(n=3, dtype=wp.float32)
        E3[w, k] = wp.mat33(dt * C_n[w, k], 0.0, 0.0,
                            0.0, dt * C_f[w, i0], 0.0,
                            0.0, 0.0, dt * C_f[w, i1])
    if k >= contact_count[w]:
        return
    shape0 = contact_shape0[w, k]
    shape1 = contact_shape1[w, k]
    if shape0 == shape1:
        return
    body0, body1 = resolve_body_indices(w, shape0, shape1, shape_body)

    pose0 = wp.transform_identity()
    pose1 = wp.transform_identity()
    pose0_prev = wp.transform_identity()
    pose1_prev = wp.transform_identity()
    com0 = wp.vec3()
    com1 = wp.vec3()
    vel0 = wp.spatial_vector()
    vel1 = wp.spatial_vector()
    m_inv0 = float(0.0)
    m_inv1 = float(0.0)
    I_inv0 = wp.mat33(0.0)
    I_inv1 = wp.mat33(0.0)
    if body0 >= 0:
        pose0 = body_pose[w, body0]
        pose0_prev = body_pose_prev[w, body0]
        com0 = body_com[w, body0]
        vel0 = body_vel[w, body0]
        m_inv0 = body_m_inv[w, body0]
        I_inv0 = body_I_inv[w, body0]
    if body1 >= 0:
        pose1 = body_pose[w, body1]
        pose1_prev = body_pose_prev[w, body1]
        com1 = body_com[w, body1]
        vel1 = body_vel[w, body1]
        m_inv1 = body_m_inv[w, body1]
        I_inv1 = body_I_inv[w, body1]
    n = contact_normal[w, k]
    p0l = contact_point0[w, k]
    p1l = contact_point1[w, k]
    fn = force_n[w, k]

    # Normal row geometry, as the engine's.
    Jn0, Jn1, gap = contact_jacobians_and_gap(
        body0, body1, n, p0l, p1l, contact_thickness0[w, k], contact_thickness1[w, k],
        pose0, com0, pose1, com1, pose0_prev, pose1_prev, dt, vel0, vel1, linear_gap,
    )
    kn = compute_effective_mass(pose0_prev, pose1_prev, Jn0, Jn1, m_inv0, I_inv0, m_inv1, I_inv1, body0, body1)
    # The engine put -dt dφ/ds J_n λ_n into the momentum residual; fbsoc's normal
    # force is J_n λ_n, so add the difference.
    _phi, dphi_ds, _dphi_dl = contact_complementarity(gap, fn, dt, kn, fb_eps_sq, 0)
    corr = -dt * (1.0 - dphi_ds) * fn
    if body0 >= 0:
        wp.atomic_add(res_d, w, body0, corr * Jn0)
    if body1 >= 0:
        wp.atomic_add(res_d, w, body1, corr * Jn1)

    # Isotropic (FbsocSolver checks), so mu_x = mu_y and the frame is the engine's.
    _t1, _t2, mu, _mu_y = resolve_friction_frame(
        n,
        shape_friction_axis_local[w, shape0], pose0_prev, body0,
        shape_friction_axis_local[w, shape1], pose1_prev, body1,
        shape_material_mu[w, shape0], shape_mu_perp[w, shape0],
        shape_material_mu[w, shape1], shape_mu_perp[w, shape1],
    )

    # Relative velocity: bodies, moving surfaces, driven belt.
    fric = mask_f[w, i0] > 0.0
    J1_0 = J_f[w, i0, 0]
    J1_1 = J_f[w, i0, 1]
    J2_0 = J_f[w, i1, 0]
    J2_1 = J_f[w, i1, 1]
    u0 = _surface_velocity(motion, w, shape0, body0, pose0_prev, p0l)
    u1 = _surface_velocity(motion, w, shape1, body1, pose1_prev, p1l)
    belt, slot, belt_dir = _driven_belt(motion, w, shape0, shape1, body0, body1, pose0_prev, pose1_prev)
    c_belt = wp.vec3(0.0)  # columns (n, t1, t2) on the belt speed
    s_belt = float(0.0)
    if belt >= 0:
        tw = wp.spatial_vector(belt_dir, wp.vec3(0.0))
        if slot == 1:  # belt on shape0
            u0 = wp.vec3(0.0)
            c_belt = wp.vec3(wp.dot(Jn0, tw), wp.dot(J1_0, tw), wp.dot(J2_0, tw))
        else:
            u1 = wp.vec3(0.0)
            c_belt = wp.vec3(wp.dot(Jn1, tw), wp.dot(J1_1, tw), wp.dot(J2_1, tw))
        s_belt = body_vel[w, belt][0]
    tw0 = wp.spatial_vector(u0, wp.vec3(0.0))
    tw1 = wp.spatial_vector(u1, wp.vec3(0.0))
    v = wp.vec2(0.0, 0.0)
    lam = wp.vec2(0.0, 0.0)
    if fric:
        v = wp.vec2(wp.dot(J1_0, vel0 + tw0) + wp.dot(J1_1, vel1 + tw1) + c_belt[1] * s_belt,
                    wp.dot(J2_0, vel0 + tw0) + wp.dot(J2_1, vel1 + tw1) + c_belt[2] * s_belt)
        lam = wp.vec2(force_f[w, i0], force_f[w, i1])
    # A moving surface advances by u dt during the step.
    gap_m = gap + dt * (wp.dot(Jn0, tw0) + wp.dot(Jn1, tw1) + c_belt[0] * s_belt)

    rho = 1.0 / (dt * kn)
    res, G, E = fbsoc_residual(mu, fn, lam, gap_m, v, dt, rho, compliance_n / dt, compliance_t / dt)
    res_n[w, k] = res[0]
    if fric:
        res_f[w, i0] = res[1]
        res_f[w, i1] = res[2]

    if belt >= 0:
        eN = _x_column(c_belt[0])
        e1 = _x_column(c_belt[1])
        e2 = _x_column(c_belt[2])
        wp.atomic_add(res_d, w, belt, -dt * (fn * eN + lam[0] * e1 + lam[1] * e2))
        body_idx_n[w, k, slot] = belt
        body_idx_f[w, i0, slot] = belt
        body_idx_f[w, i1, slot] = belt
        if linear != 0 and fric:
            J_f[w, i0, slot] = e1
            J_f[w, i1, slot] = e2
    if linear != 0:
        J_n[w, k, 0] = Jn0
        J_n[w, k, 1] = Jn1
        if belt >= 0:
            J_n[w, k, slot] = _x_column(c_belt[0])
        G3[w, k] = G
        E3[w, k] = E


# --------------------------------------------------------------------------
# Compliance-form (Schur) operator, rhs and Jacobi preconditioner
# --------------------------------------------------------------------------
@wp.func
def contact_of_row(c: int, offset_n: int, offset_f: int, nk: int):
    """(contact k, local row 0 = n / 1 = t1 / 2 = t2), or k = -1 for a non-contact row."""
    k = int(-1)
    li = int(0)
    if c >= offset_f and c < offset_f + 2 * nk:
        k = (c - offset_f) / 2
        li = 1 + (c - offset_f) % 2
    elif c >= offset_n and c < offset_n + nk:
        k = c - offset_n
    return k, li


@wp.func
def schur_row(
    w: int,
    c: int,
    dyn: wp.array(dtype=wp.spatial_vector, ndim=2),
    x: wp.array(dtype=wp.float32, ndim=2),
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
):
    """Row c of A x, given dyn = M⁻¹ Jᵀ x: on a contact row, G (J dyn) + E x / dt
    over the contact's three rows; on other rows J dyn + C x (+ reg x on all)."""
    if mask[w, c] <= 0.0:
        return float(0.0)
    k, li = contact_of_row(c, offset_n, offset_f, nk)
    if k < 0:
        return jdot(J_values, body_idx, dyn, w, c) + (C_values[w, c] + reg) * x[w, c]
    rows = wp.vec3i(offset_n + k, offset_f + 2 * k, offset_f + 2 * k + 1)
    G = G3[w, k]
    E = E3[w, k]
    Ax = float(0.0)
    for j in range(3):
        rj = rows[j]
        if mask[w, rj] > 0.0:
            Ax += G[li, j] * jdot(J_values, body_idx, dyn, w, rj) + E[li, j] * x[w, rj] / dt
    return Ax + reg * x[w, c]


@wp.kernel
def _matvec_kernel(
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
    """z = alpha A x + beta y."""
    w, c = wp.tid()
    r = alpha * schur_row(w, c, dyn, x, J_values, body_idx, mask, C_values, G3, E3, offset_n, offset_f, nk, dt, reg)
    if beta != 0.0:
        r += beta * y[w, c]
    z[w, c] = r


@wp.kernel
def _inv_mass_kernel(m_inv: wp.array(dtype=wp.float32, ndim=2), I_inv: wp.array(dtype=wp.mat33, ndim=2),
                     v: wp.array(dtype=wp.spatial_vector, ndim=2), out: wp.array(dtype=wp.spatial_vector, ndim=2)):
    w, b = wp.tid()
    out[w, b] = compute_spatial_momentum(m_inv[w, b], I_inv[w, b], v[w, b])


@wp.kernel
def _rhs_kernel(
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
    """rhs = (G J dyn_r - res_c) / dt, dyn_r = M⁻¹ res_d (G = I on non-contact rows)."""
    w, c = wp.tid()
    rhs[w, c] = 0.0
    if mask[w, c] == 0.0:
        return
    k, li = contact_of_row(c, offset_n, offset_f, nk)
    a = float(0.0)
    if k >= 0:
        rows = wp.vec3i(offset_n + k, offset_f + 2 * k, offset_f + 2 * k + 1)
        G = G3[w, k]
        for j in range(3):
            rj = rows[j]
            if mask[w, rj] > 0.0:
                a += G[li, j] * jdot(J_values, body_idx, dyn_r, w, rj)
    else:
        a = jdot(J_values, body_idx, dyn_r, w, c)
    rhs[w, c] = (a - res_c[w, c]) / dt


@wp.kernel
def _jacobi_kernel(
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
    """P_inv = 1 / diag(A); on contact rows G_ii J M⁻¹ Jᵀ + E_ii / dt, unless
    that is tiny next to J M⁻¹ Jᵀ."""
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
    k, li = contact_of_row(c, offset_n, offset_f, nk)
    if k >= 0:
        d = G3[w, k][li, li] * a + E3[w, k][li, li] / dt
        if d > JACOBI_MIN_REL * a:
            diag = d
    P_inv[w, c] = 1.0 / (diag + reg + JACOBI_FLOOR)


def _check_supported(engine):
    """fbsoc handles isotropic Coulomb friction under the cone/complementarity
    rows; anything else would silently keep the default rows for some contacts."""
    cfg, m = engine.config, engine.ostrich_model
    if engine.dims.N_w != 1 and cfg.linear.solver != "gmres_fused":
        raise NotImplementedError("nr.friction_model='fbsoc' with linear.solver='gmres' supports num_worlds == 1")
    if cfg.relaxation.friction != "cone" or cfg.relaxation.contact != "complementarity":
        raise NotImplementedError(
            "nr.friction_model='fbsoc' needs relaxation.friction='cone' and relaxation.contact='complementarity'"
        )
    dynamic = m.shape_body.numpy() >= 0
    axis = np.linalg.norm(m.shape_friction_axis_local.numpy(), axis=-1) > 1e-3
    mu, mu_perp = m.shape_material_mu.numpy(), m.shape_mu_perp.numpy()
    if np.any(dynamic & axis & (mu_perp >= 0.0) & (mu_perp != mu)):
        raise NotImplementedError("nr.friction_model='fbsoc' supports isotropic friction only (shape mu_perp)")
    if np.any((m.shape_mu_stiction_scale.numpy() > 0.0) & (m.shape_v_stribeck.numpy() > 0.0)):
        raise NotImplementedError("nr.friction_model='fbsoc' does not support Stribeck friction")


class FbsocSolver:
    """The fbsoc rows (apply) and the Newton solve with them (solve) for an engine."""

    def __init__(self, engine):
        _check_supported(engine)
        d = engine.dims
        self.engine = engine
        dev = engine.device
        n_s = engine.ostrich_model.shape_material_mu.shape[1]
        self.G3 = wp.zeros((d.N_w, d.contact_count), dtype=wp.mat33, device=dev)
        self.E3 = wp.zeros((d.N_w, d.contact_count), dtype=wp.mat33, device=dev)
        self._P_inv = wp.zeros((d.N_w, d.N_c), dtype=wp.float32, device=dev)
        self._dyn = wp.zeros((d.N_w, d.N_b), dtype=wp.spatial_vector, device=dev)
        self.motion = ShapeMotion()
        self.motion.lin = wp.zeros((d.N_w, n_s), dtype=wp.vec3, device=dev)
        self.motion.ang = wp.zeros((d.N_w, n_s), dtype=wp.vec3, device=dev)
        self.motion.org = wp.zeros((d.N_w, n_s), dtype=wp.vec3, device=dev)
        self.motion.belt_body = wp.full((d.N_w, n_s), -1, dtype=wp.int32, device=dev)
        self.motion.belt_dir = wp.zeros((d.N_w, n_s), dtype=wp.vec3, device=dev)
        m = max(engine.config.linear.max_iters, 1)
        if engine.config.linear.solver == "gmres_fused":
            from ostrich.optim.gmres_fused import FusedFbsocGMRES

            self.gmres = FusedFbsocGMRES(d.N_w, d.N_c, d.N_b, m, dev)
        else:
            self.gmres = CapturableGMRES(d.N_c, m, dev)

    def _offsets(self):
        d = self.engine.dims
        return [d.offset_n, d.offset_f, d.contact_count, self.engine.data.dt]

    def apply(self, linear: bool):
        """Overwrite the contact rows of data.res (and the normal force in
        res_d); with linear=True also J_n, G3, E3 (and the belt columns)."""
        e, d = self.engine, self.engine.dims
        m, c, data, cfg = e.ostrich_model, e.ostrich_contacts, e.data, e.config
        wp.launch(
            fbsoc_kernel, dim=(d.N_w, d.contact_count),
            inputs=[data.body_vel, data.body_pose, data.body_pose_prev, m.body_com, m.body_inv_mass,
                    m.body_inv_inertia, m.shape_body, m.shape_material_mu, m.shape_friction_axis_local,
                    m.shape_mu_perp, self.motion,
                    c.contact_count, c.contact_shape0, c.contact_shape1, c.contact_point0, c.contact_point1,
                    c.contact_thickness0, c.contact_thickness1, c.contact_normal,
                    data.constr_force.n, data.constr_force.f, data.constr_active_mask.f,
                    data.C_values.n, data.C_values.f, data.dt,
                    cfg.compliance.fbsoc_normal, cfg.compliance.fbsoc_tangential,
                    cfg.compliance.contact_fb_smooth_eps_sq, int(linear), int(cfg.nr.contact_gap == "linear")],
            outputs=[data.J_values.f, data.J_values.n, data.constr_body_idx.n, data.constr_body_idx.f,
                     data.res.c.n, data.res.c.f, data.res.d_spatial, self.G3, self.E3],
            device=e.device,
        )
        data.res.sync_to_float()

    def _matvec(self, x, y, z, alpha, beta):
        e, d = self.engine, self.engine.dims
        self._dyn.zero_()
        wp.launch(kernel_invM_Jt_matvec_direct, dim=(d.N_w, d.N_c),
                  inputs=[x, e.data.J_values.full, e.data.constr_body_idx.full,
                          e.data.constr_active_mask.full, e.ostrich_model.body_inv_mass,
                          e.data.world_inv_inertia],
                  outputs=[self._dyn], device=e.device)
        wp.launch(_matvec_kernel, dim=(d.N_w, d.N_c),
                  inputs=[self._dyn, e.data.J_values.full, e.data.constr_body_idx.full,
                          e.data.constr_active_mask.full, e.data.C_values.full, self.G3, self.E3,
                          *self._offsets(), e.config.linear.regularization, x, y, alpha, beta],
                  outputs=[z], device=e.device)

    def solve(self):
        """Builds the rhs from data.res and solves; writes data.dconstr_force."""
        e, d = self.engine, self.engine.dims
        data, cfg = e.data, e.config
        wp.launch(_inv_mass_kernel, dim=(d.N_w, d.N_b),
                  inputs=[e.ostrich_model.body_inv_mass, data.world_inv_inertia, data.res.d_spatial],
                  outputs=[self._dyn], device=e.device)
        wp.launch(_rhs_kernel, dim=(d.N_w, d.N_c),
                  inputs=[self._dyn, data.J_values.full, data.constr_body_idx.full,
                          data.constr_active_mask.full, data.res.c.full, self.G3, *self._offsets()],
                  outputs=[data.rhs], device=e.device)
        wp.launch(_jacobi_kernel, dim=(d.N_w, d.N_c),
                  inputs=[e.ostrich_model.body_inv_mass, data.world_inv_inertia, data.J_values.full,
                          data.constr_body_idx.full, data.constr_active_mask.full, data.C_values.full,
                          self.G3, self.E3, *self._offsets(), cfg.linear.regularization],
                  outputs=[self._P_inv], device=e.device)
        if isinstance(self.gmres, CapturableGMRES):
            n = d.N_c
            self.gmres.solve(self._matvec, self._P_inv.reshape((n,)), data.rhs.reshape((n,)),
                             data.dconstr_force.full.reshape((n,)), cfg.linear.tol, cfg.linear.atol)
        else:
            self.gmres.solve(e, self.G3, self.E3, data.rhs, data.dconstr_force.full, self._P_inv,
                             cfg.linear.tol, cfg.linear.atol)
