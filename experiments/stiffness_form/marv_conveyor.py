"""MARV with conveyor tracks: one convex track shape per flipper whose surface
moves (belt speed in the C friction rows, optim/contact_models.py), instead of
12 capsule bodies per track moved along the path by their joint anchors.

build_scene(tracks="conveyor" | "capsule") builds the examples/marv_tracked/control.py
box scene (stairs, ramp, boulders, 30 cm box) with either track model.
"""
import pathlib
import random
import sys

import newton
import numpy as np
import warp as wp

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples/marv_tracked"))
import common as C  # noqa: E402
from ostrich import JointMode  # noqa: E402
from ostrich.core.model_builder import OstrichModelBuilder  # noqa: E402

TRACK_MU = 1.5
HALF_WIDTH = 0.1  # track pad half width (capsule half_height)


def track_hull(segments=24):
    """Track outline in the flipper frame (XY plane, the capsules' outer
    surface: pulley radius + element radius), extruded +-HALF_WIDTH in Z."""
    r = C.MarvConfig.TRACK_ELEM_RADIUS
    r1, r2 = C.MarvConfig.TRACK_R_REAR + r, C.MarvConfig.TRACK_R_FRONT + r
    d = C.MarvConfig.TRACK_DIST
    ang = np.linspace(0.0, 2 * np.pi, segments, endpoint=False)
    ring = np.concatenate([np.stack([r1 * np.cos(ang), r1 * np.sin(ang)], 1),
                           np.stack([d + r2 * np.cos(ang), r2 * np.sin(ang)], 1)])
    pts = np.concatenate([np.c_[ring, np.full(len(ring), -HALF_WIDTH)], np.c_[ring, np.full(len(ring), HALF_WIDTH)]])
    from scipy.spatial import ConvexHull
    hull = ConvexHull(pts)
    tris = hull.simplices.copy()
    for t in tris:  # outward winding
        a, b_, c = pts[t]
        if np.dot(np.cross(b_ - a, c - a), a - pts.mean(0)) < 0:
            t[1], t[2] = t[2], t[1]
    return newton.Mesh(pts.astype(np.float32), tris.astype(np.int32).flatten())


def belt_sign():
    """+1 if positive belt speed moves the material along a x n_out (a = flipper
    +Z) the way the capsule track's elements move for positive track velocity."""
    h = C.Track2D(C.MarvConfig.TRACK_R_REAR, C.MarvConfig.TRACK_R_FRONT, C.MarvConfig.TRACK_DIST)
    _, tan = h.get_frame(0.5 * h.L1)  # middle of the top run
    n_out = (h.p1_top - h.c1) / np.linalg.norm(h.p1_top - h.c1)
    a_x_n = np.array([-n_out[1], n_out[0]])  # z x (nx, ny, 0)
    return float(np.sign(np.dot(tan, a_x_n)))


def add_conveyor_marv(b, xform):
    chassis = C._add_chassis(b, xform, True)
    joints = [b.add_joint_free(parent=-1, child=chassis, label="base_joint")]
    track_shapes, flipper_joints = {}, {}
    hull = track_hull()
    for name, code in [("flipper_front_left", "FL"), ("flipper_front_right", "FR"),
                       ("flipper_rear_left", "RL"), ("flipper_rear_right", "RR")]:
        off = C.MarvConfig.FLIPPER_OFFSETS[code]
        link = b.add_link(xform=wp.transform(wp.transform_point(xform, off), wp.mul(xform.q, C.MarvConfig.FLIPPER_ROT)),
                          label=f"{name}_arm", mass=5.0,
                          inertia=wp.mat33(0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01))
        j = b.add_joint_revolute(parent=chassis, child=link, parent_xform=wp.transform(off, C.MarvConfig.FLIPPER_ROT),
                                 child_xform=wp.transform_identity(), axis=(0.0, 0.0, 1.0),
                                 target_ke=C.MarvConfig.FLIPPER_KV, target_kd=0.0, label=f"{name}_joint",
                                 custom_attributes={"joint_dof_mode": [JointMode.TARGET_VELOCITY]})
        joints.append(j); flipper_joints[code] = j
        track_shapes[code] = b.add_shape_convex_hull(
            body=link, mesh=hull,
            cfg=newton.ModelBuilder.ShapeConfig(density=0.0, mu=TRACK_MU, collision_group=-1),
            label=f"{name}_track")
    b.add_articulation(joints, label="marv")
    return chassis, track_shapes, flipper_joints


def add_box_scene(b, mu_ground=0.5):
    g = newton.ModelBuilder.ShapeConfig(ke=1.0e4, kd=1.0e3, kf=1.0e3, mu=mu_ground)
    b.add_ground_plane(cfg=g)
    for i in range(6):  # stairs
        h = (i + 1) * 0.08
        b.add_shape_box(-1, wp.transform(wp.vec3(5.0 + i * 0.6, -4.0, h / 2), wp.quat_identity()),
                        hx=0.3, hy=2.0, hz=h / 2, cfg=g)
    ang = float(np.arctan2(1.0, 5.0))  # ramp
    b.add_shape_box(-1, wp.transform(wp.vec3(7.0, 4.0, 0.45), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), -ang)),
                    hx=2.5, hy=2.0, hz=0.05, cfg=g)
    random.seed(42)  # boulders
    for _ in range(30):
        rx, ry = random.uniform(3.0, 12.0), random.uniform(-2.0, 2.0)
        b.add_shape_box(-1, wp.transform(wp.vec3(rx, ry, 0.05),
                                         wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), random.uniform(0, 3.14))),
                        hx=random.uniform(0.15, 0.5), hy=random.uniform(0.15, 0.5), hz=random.uniform(0.05, 0.15), cfg=g)
    b.add_shape_box(-1, wp.transform(wp.vec3(3.0, 0.0, 0.10), wp.quat_identity()), hx=0.5, hy=0.5, hz=0.20, cfg=g)


def build_scene(tracks="conveyor"):
    """Returns (model, info). info: conveyor -> {"shapes": {code: shape}};
    capsule -> the track_info dict of create_marv_tracked_model."""
    b = OstrichModelBuilder()
    b.rigid_gap = 0.2
    xf = wp.transform((0.0, 0.0, 0.5), wp.quat_identity())
    if tracks == "conveyor":
        _, shapes, fj = add_conveyor_marv(b, xf)
        info = {"shapes": shapes, "flipper_joints": fj}
    else:
        _, info = C.create_marv_tracked_model(b, xform=xf)
    add_box_scene(b)
    return b.finalize_replicated(num_worlds=1, gravity=-9.81), info


def set_belts(engine, model, shapes, left, right):
    """Belt speeds (m/s, + = forward like the capsule tracks). Left = FL, RL."""
    cms = engine.contact_model
    if cms is None:
        raise ValueError("conveyor tracks need nr.friction_model != 'w' (the contact-model path)")
    n_w, n_s = cms.belt_speed.shape
    axis = np.zeros((n_w, n_s, 3), np.float32); speed = np.zeros((n_w, n_s), np.float32)
    sgn = belt_sign()
    for code, s in shapes.items():
        axis[:, s] = (0.0, 0.0, 1.0)
        speed[:, s] = sgn * (left if code in ("FL", "RL") else right)
    wp.copy(cms.belt_axis, wp.array(axis, dtype=wp.vec3, device=cms.belt_axis.device))
    wp.copy(cms.belt_speed, wp.array(speed, dtype=wp.float32, device=cms.belt_speed.device))
