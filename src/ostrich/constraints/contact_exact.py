"""Exact normal-contact linearisation (nr.contact_linearization="exact").

The contact force in the momentum residual is -dt φ_c(s, λ) J λ, with
φ_c = ∂φ/∂s of the scaled FB function φ(s, λ). Its true derivative in λ is
-dt (φ_c + λ ∂φ_c/∂λ) J = -dt σ φ_c J, but the Newton matrix uses -dt φ_c J
(the λ ∂φ_c/∂λ term is dropped). On heavy stacks that makes the Newton step
an ascent direction for ||F||.

The missing term is restored without breaking symmetry by a column rescale:
with μ = σ Δλ the exact rows read
    M Δu - dt φ_c Jᵀ μ = -res_d,   φ_c J Δu + dt (C/σ) μ = -res_n,
i.e. today's matrix with C_n replaced by C_n / σ. After the solve,
Δλ_n = μ / σ. Residual and right-hand side are unchanged.

With A = α s, B = β λ, R = sqrt(A² + B² + ε):
    σ = 1 + A B² / (R² (R - A)),   σ ∈ [3/4, 3].
(The geometric-stiffness term ∂res_d/∂u is still omitted.)
"""

import warp as wp

from .contact_constraint import CONTACT_EQUALITY
from .contact_constraint import CONTACT_FB_ALPHA
from .contact_constraint import resolve_body_indices
from .utils import compute_effective_mass


@wp.kernel
def contact_exact_scale_kernel(
    body_vel: wp.array(dtype=wp.spatial_vector, ndim=2),
    body_pose: wp.array(dtype=wp.transform, ndim=2),
    body_pose_prev: wp.array(dtype=wp.transform, ndim=2),
    force_n: wp.array(dtype=wp.float32, ndim=2),
    body_com: wp.array(dtype=wp.vec3, ndim=2),
    body_m_inv: wp.array(dtype=wp.float32, ndim=2),
    body_I_inv: wp.array(dtype=wp.mat33, ndim=2),
    shape_body: wp.array(dtype=wp.int32, ndim=2),
    contact_count: wp.array(dtype=wp.int32, ndim=1),
    contact_shape0: wp.array(dtype=wp.int32, ndim=2),
    contact_shape1: wp.array(dtype=wp.int32, ndim=2),
    contact_point0: wp.array(dtype=wp.vec3, ndim=2),
    contact_point1: wp.array(dtype=wp.vec3, ndim=2),
    contact_thickness0: wp.array(dtype=wp.float32, ndim=2),
    contact_thickness1: wp.array(dtype=wp.float32, ndim=2),
    contact_normal: wp.array(dtype=wp.vec3, ndim=2),
    dt: float,
    fb_eps_sq: float,
    contact_mode: wp.int32,
    linear_gap: wp.int32,
    # In/out
    C_n: wp.array(dtype=wp.float32, ndim=2),
    sigma: wp.array(dtype=wp.float32, ndim=2),
):
    w, k = wp.tid()
    sigma[w, k] = 1.0
    if k >= contact_count[w] or contact_mode == CONTACT_EQUALITY:
        return
    shape0 = contact_shape0[w, k]
    shape1 = contact_shape1[w, k]
    if shape0 == shape1:
        return
    body0, body1 = resolve_body_indices(w, shape0, shape1, shape_body)
    n = contact_normal[w, k]

    pose0 = wp.transform_identity()
    pose0_prev = wp.transform_identity()
    m_inv0 = float(0.0)
    I_inv0 = wp.mat33(0.0)
    J0 = wp.spatial_vector()
    pose1 = wp.transform_identity()
    pose1_prev = wp.transform_identity()
    m_inv1 = float(0.0)
    I_inv1 = wp.mat33(0.0)
    J1 = wp.spatial_vector()

    th0 = contact_thickness0[w, k]
    th1 = contact_thickness1[w, k]
    p0l = contact_point0[w, k]
    p1l = contact_point1[w, k]
    if body0 >= 0:
        pose0 = body_pose[w, body0]
        pose0_prev = body_pose_prev[w, body0]
        m_inv0 = body_m_inv[w, body0]
        I_inv0 = body_I_inv[w, body0]
        lever0 = wp.transform_point(pose0_prev, p0l) - th0 * n - wp.transform_point(pose0_prev, body_com[w, body0])
        J0 = wp.spatial_vector(n, wp.cross(lever0, n))
    if body1 >= 0:
        pose1 = body_pose[w, body1]
        pose1_prev = body_pose_prev[w, body1]
        m_inv1 = body_m_inv[w, body1]
        I_inv1 = body_I_inv[w, body1]
        lever1 = wp.transform_point(pose1_prev, p1l) + th1 * n - wp.transform_point(pose1_prev, body_com[w, body1])
        J1 = wp.spatial_vector(-n, wp.cross(lever1, -n))

    p0 = wp.transform_point(pose0, p0l) - th0 * n
    p1 = wp.transform_point(pose1, p1l) + th1 * n
    s = wp.dot(n, p0 - p1)
    if linear_gap != 0:
        v0 = wp.spatial_vector()
        v1 = wp.spatial_vector()
        if body0 >= 0:
            v0 = body_vel[w, body0]
        if body1 >= 0:
            v1 = body_vel[w, body1]
        p0p = wp.transform_point(pose0_prev, p0l) - th0 * n
        p1p = wp.transform_point(pose1_prev, p1l) + th1 * n
        s = wp.dot(n, p0p - p1p) + dt * (wp.dot(J0, v0) + wp.dot(J1, v1))
    eff = compute_effective_mass(pose0_prev, pose1_prev, J0, J1, m_inv0, I_inv0, m_inv1, I_inv1, body0, body1)
    beta = dt * dt * eff

    A = CONTACT_FB_ALPHA * s
    B = beta * force_n[w, k]
    B2 = B * B
    R = wp.sqrt(A * A + B2 + fb_eps_sq)
    # R - A without cancellation when A > 0.
    RmA = R - A
    if A > 0.0:
        RmA = (B2 + fb_eps_sq) / (R + A)
    sg = 1.0 + A * B2 / (R * R * RmA)
    sigma[w, k] = sg
    C_n[w, k] = C_n[w, k] / sg


@wp.kernel
def contact_unscale_kernel(
    sigma: wp.array(dtype=wp.float32, ndim=2),
    dlambda_n: wp.array(dtype=wp.float32, ndim=2),
):
    w, k = wp.tid()
    dlambda_n[w, k] = dlambda_n[w, k] / sigma[w, k]
