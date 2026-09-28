"""NeRD representation for the Helhest Junior, in torch.

Ported in structure from NVlabs/neural-robot-dynamics (Apache-2.0),
integrators/integrator_neural.py: generalized state, robot-centric frame
("states_frame=body", anchor every step), ground contacts, relative
prediction with a quaternion delta. Ostrich-specific parts:
  - The state is built from Ostrich's maximal-coordinate bodies.
  - The base linear velocity is the centre-of-mass velocity (Ostrich
    integrates about the COM), not warp.sim's spatial velocity at the
    world origin.
  - The control input is the wheel target velocities plus drive gains
    (the drive is an implicit constraint; there is no torque).

Layouts (quaternions are x, y, z, w; the world is z-up; the ground plane is z = 0):
  raw body_q  (..., 4, 7)  chassis, left, right, rear wheel
  raw body_qd (..., 4, 6)  [v_com (world), omega (world)]
  state       (..., 16) = q (10) [p (3), quat (4), wheel angles (3)] + qd (9)
                          [omega (3), v_com (3), wheel rates (3)]
                          (NeRD's warp.sim layout puts omega before the
                          linear velocity; kept)
  prediction  (..., 19) = [dp in B_t (3), dquat (4), dwheel angle (3),
                          d omega^B_t (3), d v^B_t (3), d wheel rate (3)]
"""
import math

import torch

Q_DIM, QD_DIM = 10, 9
STATE_DIM = Q_DIM + QD_DIM
PRED_DIM = 3 + 4 + 3 + 3 + 3 + 3
CONTACT_DEPTH_UPPER_RATIO = 4.0   # NeRD utils/commons.py
MIN_CONTACT_EVENT_THRESHOLD = 0.12


# ---------------- quaternion helpers (x, y, z, w) ----------------
def quat_mul(a, b):
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack([aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw,
                        aw * bw - ax * bx - ay * by - az * bz], -1)


def quat_inv(q):
    return torch.cat([-q[..., :3], q[..., 3:]], -1)


def quat_rotate(q, v):
    q, v = torch.broadcast_tensors(q, torch.cat([v, torch.zeros_like(v[..., :1])], -1))
    u, w, v = q[..., :3], q[..., 3:], v[..., :3]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def quat_rotate_inv(q, v):
    return quat_rotate(quat_inv(q), v)


def normalize(q, eps=1e-9):
    return q / q.norm(dim=-1, keepdim=True).clamp(min=eps)


def wrap_pi(a):
    return a - torch.floor((a + math.pi) / (2 * math.pi)) * (2 * math.pi)


# ---------------- raw bodies -> generalized state ----------------
def generalized_state(body_q, body_qd, wheel_axis):
    """body_q (..., 4, 7), body_qd (..., 4, 6) -> state (..., 16). wheel_axis (3,) in the chassis frame."""
    p, qc = body_q[..., 0, :3], body_q[..., 0, 3:]
    v, w = body_qd[..., 0, :3], body_qd[..., 0, 3:]
    q_rel = quat_mul(quat_inv(qc).unsqueeze(-2), body_q[..., 1:, 3:])          # (..., 3, 4) wheel in chassis frame
    # rotation about the wheel axis: angle = 2 atan2(<q_rel.xyz, axis>, q_rel.w)
    angle = wrap_pi(2.0 * torch.atan2((q_rel[..., :3] * wheel_axis).sum(-1), q_rel[..., 3]))
    w_rel = quat_rotate_inv(qc.unsqueeze(-2), body_qd[..., 1:, 3:] - w.unsqueeze(-2))
    rate = (w_rel * wheel_axis).sum(-1)
    return torch.cat([p, qc, angle, w, v, rate], -1)


# ---------------- contacts (NeRD slot rule) ----------------
def height_normal(terrain, x, y):
    """Height and unit normal of the heightfield facet under (x, y), with Newton's
    triangulation (see terrain.py); points outside the grid use the border cell's
    plane. terrain: dict H (nrow, ncol), origin (2,), cell. Returns z (...), normal (..., 3)."""
    H, cell = terrain["H"], terrain["cell"]
    nrow, ncol = H.shape
    gx, gy = (x - terrain["origin"][0]) / cell, (y - terrain["origin"][1]) / cell
    c = torch.clamp(torch.floor(torch.nan_to_num(gx)), 0, ncol - 2).long()   # non-finite (diverged) points: any valid cell
    r = torch.clamp(torch.floor(torch.nan_to_num(gy)), 0, nrow - 2).long()
    u, v = gx - c, gy - r
    h00, h10, h01, h11 = H[r, c], H[r, c + 1], H[r + 1, c], H[r + 1, c + 1]
    lower = u >= v                                     # tri 0 (p00, p10, p11), else tri 1 (p00, p11, p01)
    zu = torch.where(lower, h10 - h00, h11 - h01)
    zv = torch.where(lower, h11 - h10, h01 - h00)
    n = torch.stack([-zu / cell, -zv / cell, torch.ones_like(zu)], -1)
    return h00 + u * zu + v * zv, n / n.norm(dim=-1, keepdim=True)


def contact_features(body_q, slot_body, slot_point0, slot_thickness, terrain=None):
    """Per-slot ground contact quantities in WORLD frame (NeRD collision_detection_ground).

    Returns point1 (..., S, 3), normal (..., S, 3), depth (..., S), mask (..., S).
    Flat ground (terrain None): depth is the height of the body-fixed point above
    the plane (NeRD does not subtract the radius). On a heightfield, the plane is
    the facet under the point: depth is the signed distance to that facet's plane
    along its normal, point1 the projection. mask = depth < max(4 thickness, 0.12).
    """
    bq = body_q[..., slot_body, :]                                    # (..., S, 7)
    p_w = bq[..., :3] + quat_rotate(bq[..., 3:], slot_point0)
    if terrain is None:
        depth = p_w[..., 2]
        point1 = torch.cat([p_w[..., :2], torch.zeros_like(p_w[..., 2:])], -1)
        normal = torch.zeros_like(p_w)
        normal[..., 2] = 1.0
    else:
        z, normal = height_normal(terrain, p_w[..., 0], p_w[..., 1])
        depth = (p_w[..., 2] - z) * normal[..., 2]
        point1 = p_w - depth.unsqueeze(-1) * normal
    thresh = torch.clamp(CONTACT_DEPTH_UPPER_RATIO * slot_thickness, min=MIN_CONTACT_EVENT_THRESHOLD)
    return point1, normal, depth, depth < thresh


# ---------------- robot-centric frame and prediction ----------------
def to_base_frame(state, point1, normal):
    """NeRD convert_coordinate_frame (states_frame=body, anchor = current step).

    State: p -> 0, quat -> identity, omega and v rotated into the base frame,
    wheels unchanged. Contacts: point1 relative to the base, and normal,
    rotated in. Gravity (world -z) is rotated in.
    """
    p, qc = state[..., :3], state[..., 3:7]
    sb = state.clone()
    sb[..., :3] = 0.0
    sb[..., 3:6] = 0.0                               # identity quaternion (in place: CUDA-graph safe)
    sb[..., 6] = 1.0
    sb[..., 10:13] = quat_rotate_inv(qc, state[..., 10:13])
    sb[..., 13:16] = quat_rotate_inv(qc, state[..., 13:16])
    qs = qc.unsqueeze(-2)
    p1b = quat_rotate_inv(qs, point1 - p.unsqueeze(-2))
    nb = quat_rotate_inv(qs, normal)
    g = torch.zeros_like(p)
    g[..., 2] = -1.0
    return sb, p1b, nb, quat_rotate_inv(qc, g)


def state_to_prediction(s0, s1):
    """Relative target of s1 w.r.t. s0, expressed in the base frame of s0 (NeRD relative + quaternion)."""
    q0 = s0[..., 3:7]
    dp = quat_rotate_inv(q0, s1[..., :3] - s0[..., :3])
    dq = quat_mul(quat_inv(q0), s1[..., 3:7])            # = delta_quat_world(identity, R0^-1 R1) in the anchor frame
    dq = torch.where(dq[..., 3:] < 0, -dq, dq)           # one hemisphere
    da = wrap_pi(s1[..., 7:10] - s0[..., 7:10])
    dw = quat_rotate_inv(q0, s1[..., 10:13]) - quat_rotate_inv(q0, s0[..., 10:13])
    dv = quat_rotate_inv(q0, s1[..., 13:16]) - quat_rotate_inv(q0, s0[..., 13:16])
    dr = s1[..., 16:19] - s0[..., 16:19]
    return torch.cat([dp, dq, da, dw, dv, dr], -1)


def prediction_to_state(s0, pred):
    """Inverse of state_to_prediction (the learned simulator's state update)."""
    q0 = s0[..., 3:7]
    s1 = torch.empty_like(s0)
    s1[..., :3] = s0[..., :3] + quat_rotate(q0, pred[..., :3])
    s1[..., 3:7] = normalize(quat_mul(q0, normalize(pred[..., 3:7])))
    s1[..., 7:10] = wrap_pi(s0[..., 7:10] + pred[..., 7:10])
    s1[..., 10:13] = quat_rotate(q0, quat_rotate_inv(q0, s0[..., 10:13]) + pred[..., 10:13])
    s1[..., 13:16] = quat_rotate(q0, quat_rotate_inv(q0, s0[..., 13:16]) + pred[..., 13:16])
    s1[..., 16:19] = s0[..., 16:19] + pred[..., 16:19]
    return s1


def model_inputs(state, point1, normal, depth, mask, controls, gains):
    """NeRD low-dim inputs, in its cfg order: states, contact normals, contact
    points1, contact depths, controls (targets + gains, in place of joint_acts),
    gravity. Contact fields are zeroed where masked. Returns a dict of (..., dim)."""
    sb, p1b, nb, g = to_base_frame(state, point1, normal)
    m = mask.unsqueeze(-1).to(state.dtype)
    return {"states": sb,
            "contact_normals": (nb * m).flatten(-2),
            "contact_points_1": (p1b * m).flatten(-2),
            "contact_depths": depth * mask.to(state.dtype),
            "controls": torch.cat([controls, gains], -1),
            "gravity_dir": g}


# ---------------- generalized state -> raw bodies ----------------
def axis_angle_quat(axis, angle):
    """(3,) axis, (...) angle -> (..., 4)."""
    half = 0.5 * angle.unsqueeze(-1)
    return torch.cat([torch.sin(half) * axis, torch.cos(half)], -1)


def bodies_from_generalized(state, wheel_offsets, wheel_axis, chassis_com):
    """Inverse of generalized_state for a joint-consistent robot.

    wheel_offsets (3, 3): wheel joint positions in the chassis frame.
    chassis_com (3,): the chassis COM in its frame. Wheels have their COM at
    their origin. Wheel velocity = the chassis rigid-body field at the wheel,
    plus the spin about the axle.
    Returns body_q (..., 4, 7), body_qd (..., 4, 6).
    """
    p, qc = state[..., :3], state[..., 3:7]
    w, v_com = state[..., 10:13], state[..., 13:16]
    angle, rate = state[..., 7:10], state[..., 16:19]
    qs = qc.unsqueeze(-2)
    p_w = p.unsqueeze(-2) + quat_rotate(qs, wheel_offsets)                     # (..., 3, 3)
    q_w = quat_mul(qs.expand(*angle.shape, 4), axis_angle_quat(wheel_axis, angle))
    c = p + quat_rotate(qc, chassis_com)
    v_w = v_com.unsqueeze(-2) + torch.cross(w.unsqueeze(-2).expand_as(p_w), p_w - c.unsqueeze(-2), dim=-1)
    w_w = w.unsqueeze(-2) + quat_rotate(qs, wheel_axis * rate.unsqueeze(-1))
    body_q = torch.cat([torch.cat([p, qc], -1).unsqueeze(-2), torch.cat([p_w, q_w], -1)], -2)
    body_qd = torch.cat([torch.cat([v_com, w], -1).unsqueeze(-2), torch.cat([v_w, w_w], -1)], -2)
    return body_q, body_qd


def perturb_body_velocities(body_q, body_qd, d_omega, d_v, d_rate, wheel_axis, chassis_com):
    """Add a joint-consistent velocity perturbation to RAW body states.

    The chassis gets d_v (COM) and d_omega (world); every wheel gets the same
    rigid-body change at its own position, plus d_rate spin about its axle.
    With zero noise this returns body_qd unchanged, including any joint drift
    the simulator carries.
    body_q (..., 4, 7), body_qd (..., 4, 6); d_omega, d_v (..., 3); d_rate (..., 3).
    """
    qc = body_q[..., 0, 3:]
    c = body_q[..., 0, :3] + quat_rotate(qc, chassis_com)
    r = body_q[..., 1:, :3] - c.unsqueeze(-2)
    dv_w = d_v.unsqueeze(-2) + torch.cross(d_omega.unsqueeze(-2).expand_as(r), r, dim=-1)
    dw_w = d_omega.unsqueeze(-2) + quat_rotate(qc.unsqueeze(-2), wheel_axis * d_rate.unsqueeze(-1))
    out = body_qd.clone()
    out[..., 0, :3] += d_v
    out[..., 0, 3:] += d_omega
    out[..., 1:, :3] += dv_w
    out[..., 1:, 3:] += dw_w
    return out
