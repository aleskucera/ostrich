"""MARV with moving-shape tracks: the 12 capsules of each track are collision
shapes of the flipper body (not bodies on FIXED joints). Each step their
shape transforms are moved along the track path and their velocity relative
to the flipper goes to the C contact rows (optim/contact_models.py:
shape_vel_lin/ang/org), so the capsules still push through friction and,
as stoppers, through normal force.

Driven belts (driven=True): each track's speed s is the x velocity of a slider
body (prismatic joint to the world, no shapes). Its joint drive is the motor
(TARGET_VELOCITY, force capped at the joint's effort limit) and the C contact
rows put the slider into the contact (contact_models.py: belt_body/belt_dir),
so s is solved together with the robot and the ground pushes back on the belt.

build_scene() -> (model, info); box scene as marv_conveyor.add_box_scene.
"""
import newton
import numpy as np
import warp as wp

import marv_conveyor as V
from marv_conveyor import C  # examples/marv_tracked/common.py
from ostrich import JointMode
from ostrich.core.model_builder import OstrichModelBuilder

CODES = ("FL", "FR", "RL", "RR")

# Driven-belt placeholders (not measured on MARV):
BELT_MASS = 3.0  # kg, belt + sprocket + motor rotor reflected to the belt
SPROCKET_TORQUE = 40.0  # N m motor torque limit at the sprocket
BELT_FORCE_CAP = SPROCKET_TORQUE / C.MarvConfig.TRACK_R_REAR  # N at the belt (333 N)
BELT_KV = 4000.0  # N per m/s of speed error (velocity servo gain, like the flippers)


@wp.kernel
def _track_shapes_kernel(
    shape: wp.array(dtype=int), track: wp.array(dtype=int), u_off: wp.array(dtype=wp.float32),
    track_u: wp.array(dtype=wp.float32), speed: wp.array(dtype=wp.float32), dt: float, spin: float, write_vel: int,
    r1: float, r2: float, p1_top: wp.vec2, p2_top: wp.vec2, p1_bot: wp.vec2, p2_bot: wp.vec2,
    c1: wp.vec2, c2: wp.vec2, L1: float, L2: float, L3: float, total: float, ang_f: float, ang_r: float,
    shape_transform: wp.array(dtype=wp.transform),
    vel_lin: wp.array(dtype=wp.vec3, ndim=2), vel_ang: wp.array(dtype=wp.vec3, ndim=2),
    vel_org: wp.array(dtype=wp.vec3, ndim=2), belt_dir: wp.array(dtype=wp.vec3, ndim=2),
):
    """Pose of each capsule on its track path at the track's current u (flipper
    frame, track plane XY, binormal Z) and its velocity relative to the flipper
    for belt speed s: s t, plus (spin = 1) the rotation -s/r about Z on the arcs,
    which makes a capsule's outer surface outrun the belt there by (r + r_el)/r.
    spin = 0: every capsule's material moves at the belt velocity s t."""
    i = wp.tid()
    tr = track[i]
    s = speed[tr]
    u = wp.mod(track_u[tr] + u_off[i], total)
    if u < 0.0:
        u = u + total
    pos = wp.vec2(0.0, 0.0)
    tan = wp.vec2(0.0, 0.0)
    om = float(0.0)
    if u < L1:
        t = u / L1
        pos = (1.0 - t) * p1_top + t * p2_top
        tan = wp.normalize(p2_top - p1_top)
    elif u < L2:
        a = ang_f - (u - L1) / r2
        pos = c2 + r2 * wp.vec2(wp.cos(a), wp.sin(a))
        tan = wp.vec2(wp.sin(a), -wp.cos(a))
        om = -s / r2
    elif u < L3:
        t = (u - L2) / (L3 - L2)
        pos = (1.0 - t) * p2_bot + t * p1_bot
        tan = wp.normalize(p1_bot - p2_bot)
    else:
        a = ang_r - (u - L3) / r1
        pos = c1 + r1 * wp.vec2(wp.cos(a), wp.sin(a))
        tan = wp.vec2(wp.sin(a), -wp.cos(a))
        om = -s / r1
    tg = wp.vec3(tan[0], tan[1], 0.0)
    nm = wp.vec3(-tan[1], tan[0], 0.0)
    R = wp.matrix_from_cols(tg, nm, wp.vec3(0.0, 0.0, 1.0))
    p3 = wp.vec3(pos[0], pos[1], 0.0)
    sh = shape[i]
    shape_transform[sh] = wp.transform(p3, wp.quat_from_matrix(R))
    if write_vel != 0:
        vel_lin[0, sh] = s * tg
        vel_ang[0, sh] = wp.vec3(0.0, 0.0, spin * om)
        vel_org[0, sh] = p3
        belt_dir[0, sh] = tg


@wp.kernel
def _read_belt_speed_kernel(body_qd: wp.array(dtype=wp.spatial_vector), belt: wp.array(dtype=int),
                            speed: wp.array(dtype=wp.float32)):
    t = wp.tid()
    speed[t] = body_qd[belt[t]][0]


@wp.kernel
def _integrate_u_kernel(track_u: wp.array(dtype=wp.float32), speed: wp.array(dtype=wp.float32), dt: float):
    t = wp.tid()
    track_u[t] = track_u[t] + speed[t] * dt


def add_moving_track_marv(b, xform, driven=False):
    """Chassis + 4 flippers; each flipper carries its track's capsules as shapes.
    driven: plus one slider body per track whose x velocity is the belt speed."""
    chassis = C._add_chassis(b, xform, True)
    joints = [b.add_joint_free(parent=-1, child=chassis, label="base_joint")]
    h = C.Track2D(C.MarvConfig.TRACK_R_REAR, C.MarvConfig.TRACK_R_FRONT, C.MarvConfig.TRACK_DIST)
    n_el = C.MarvConfig.TRACK_NUM_ELEMENTS
    cap = newton.ModelBuilder.ShapeConfig(density=100.0, mu=V.TRACK_MU, collision_group=-1)
    shapes, tracks, offs, flipper_joints = [], [], [], {}
    for t_idx, code in enumerate(CODES):
        off = C.MarvConfig.FLIPPER_OFFSETS[code]
        link = b.add_link(xform=wp.transform(wp.transform_point(xform, off), wp.mul(xform.q, C.MarvConfig.FLIPPER_ROT)),
                          label=f"flipper_{code}_arm", mass=5.0,
                          inertia=wp.mat33(0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01))
        j = b.add_joint_revolute(parent=chassis, child=link, parent_xform=wp.transform(off, C.MarvConfig.FLIPPER_ROT),
                                 child_xform=wp.transform_identity(), axis=(0.0, 0.0, 1.0),
                                 target_ke=C.MarvConfig.FLIPPER_KV, target_kd=0.0, label=f"flipper_{code}_joint",
                                 custom_attributes={"joint_dof_mode": [JointMode.TARGET_VELOCITY]})
        joints.append(j); flipper_joints[code] = j
        for e_idx in range(n_el):
            u = e_idx * h.total_len / n_el
            pos, tan = h.get_frame(u)
            tg = wp.vec3(tan[0], tan[1], 0.0); nm = wp.vec3(-tan[1], tan[0], 0.0)
            q = wp.quat_from_matrix(wp.matrix_from_cols(tg, nm, wp.vec3(0.0, 0.0, 1.0)))
            shapes.append(b.add_shape_capsule(body=link, xform=wp.transform(wp.vec3(pos[0], pos[1], 0.0), q),
                                              radius=C.MarvConfig.TRACK_ELEM_RADIUS,
                                              half_height=C.MarvConfig.TRACK_ELEM_WIDTH, cfg=cap,
                                              label=f"track_{code}_{e_idx}"))
            tracks.append(t_idx); offs.append(u)
    b.add_articulation(joints, label="marv")
    belts, belt_joints = [], {}
    if driven:
        for code in CODES:
            bb = b.add_link(xform=wp.transform((0.0, 0.0, -5.0), wp.quat_identity()), label=f"belt_{code}",
                            mass=BELT_MASS, inertia=wp.mat33(0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01))
            j = b.add_joint_prismatic(parent=-1, child=bb, parent_xform=wp.transform((0.0, 0.0, -5.0), wp.quat_identity()),
                                      axis=(1.0, 0.0, 0.0), target_ke=BELT_KV, target_kd=0.0, effort_limit=BELT_FORCE_CAP,
                                      limit_lower=-1.0e9, limit_upper=1.0e9, label=f"belt_{code}_joint",
                                      custom_attributes={"joint_dof_mode": [JointMode.TARGET_VELOCITY]})
            b.add_articulation([j], label=f"belt_{code}")
            belts.append(bb); belt_joints[code] = j
    return dict(shapes=shapes, tracks=tracks, offs=offs, helper=h, flipper_joints=flipper_joints,
                belts=belts, belt_joints=belt_joints)


class MovingTracks:
    def __init__(self, model, info, engine, spin=0.0):
        dev = model.device
        cms = engine.contact_model
        if cms is None:
            raise ValueError("moving-shape tracks need nr.friction_model != 'w' (the contact-model path)")
        self.model, self.cms, self.h = model, cms, info["helper"]
        self.shape = wp.array(info["shapes"], dtype=int, device=dev)
        self.track = wp.array(info["tracks"], dtype=int, device=dev)
        self.u_off = wp.array(info["offs"], dtype=wp.float32, device=dev)
        self.u = wp.zeros(len(CODES), dtype=wp.float32, device=dev)
        self.speed = wp.zeros(len(CODES), dtype=wp.float32, device=dev)
        self.flipper_joints = info["flipper_joints"]
        self.spin = float(spin)
        self.belts = info.get("belts", [])
        if self.belts:  # driven: the slider bodies carry the belt speed
            self.belt = wp.array(self.belts, dtype=int, device=dev)
            bb = cms.belt_body.numpy()
            bb[:, info["shapes"]] = np.array(self.belts)[info["tracks"]]
            wp.copy(cms.belt_body, wp.array(bb, dtype=wp.int32, device=dev))
            self.spin = 0.0  # material velocity s t exactly (the solve's column)
        self.place(0.0)

    def set_speeds(self, left, right):
        """Kinematic belts: belt speeds (m/s, + = forward like the capsule-body
        tracks). Left = FL, RL. Driven belts: set the belt joints' target_vel instead."""
        wp.copy(self.speed, wp.array([left, right, left, right], dtype=wp.float32, device=self.speed.device))

    def place(self, dt, write_vel=1):
        h = self.h
        wp.launch(_track_shapes_kernel, dim=self.shape.shape[0],
                  inputs=[self.shape, self.track, self.u_off, self.u, self.speed, dt, self.spin, int(write_vel),
                          float(h.r1), float(h.r2), wp.vec2(*h.p1_top), wp.vec2(*h.p2_top), wp.vec2(*h.p1_bot),
                          wp.vec2(*h.p2_bot), wp.vec2(*h.c1), wp.vec2(*h.c2), float(h.L1), float(h.L2), float(h.L3),
                          float(h.total_len), float(h.ang_f_start), float(h.ang_r_start)],
                  outputs=[self.model.shape_transform, self.cms.shape_vel_lin, self.cms.shape_vel_ang,
                           self.cms.shape_vel_org, self.cms.belt_dir], device=self.model.device)

    def sync_speed(self, state):
        """Driven: speed <- the sliders' solved velocity (no-op when kinematic)."""
        if self.belts:
            wp.launch(_read_belt_speed_kernel, dim=len(CODES), inputs=[state.body_qd, self.belt],
                      outputs=[self.speed], device=self.model.device)

    def advance(self, dt, state=None):
        """Call once per step before collide: u += s dt, then place the shapes."""
        if state is not None:
            self.sync_speed(state)
        wp.launch(_integrate_u_kernel, dim=len(CODES), inputs=[self.u, self.speed, dt], device=self.model.device)
        self.place(dt)

    def after_collide(self, dt, state=None):
        """For loops that collide before the control hook (InteractiveSimulator):
        velocities for this step at the pose just collided, then move the shapes
        to where the next collide should see them."""
        if state is not None:
            self.sync_speed(state)
        self.place(dt, write_vel=1)
        wp.launch(_integrate_u_kernel, dim=len(CODES), inputs=[self.u, self.speed, dt], device=self.model.device)
        self.place(dt, write_vel=0)


def build_scene(driven=False):
    b = OstrichModelBuilder()
    b.rigid_gap = 0.2
    info = add_moving_track_marv(b, wp.transform((0.0, 0.0, 0.5), wp.quat_identity()), driven=driven)
    V.add_box_scene(b)
    return b.finalize_replicated(num_worlds=1, gravity=-9.81), info
