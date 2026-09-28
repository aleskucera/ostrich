"""Helhest Junior on flat ground or a heightfield: model, engine settings and NeRD-style contact slots.

Contact slots follow NeRD's fixed per-shape rule (NVlabs/neural-robot-dynamics,
envs/fixed_contact_environment.py on the nerd_newton_dev branch), adapted to the
wheels: a CYLINDER wheel is described like NeRD's CAPSULE, by its two axle
endpoints (local z = +-half_height) with thickness = radius; a BOX gives its 8
corners. The slots only DESCRIBE where the robot is relative to the ground --
Ostrich still simulates the real cylinder contact.
"""
import pathlib
import sys
from dataclasses import dataclass

import newton
import numpy as np
import warp as wp

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from examples.helhest_junior.common import create_helhest_junior_model  # noqa: E402
from ostrich import OstrichEngineConfig, LoggingConfig  # noqa: E402
from ostrich.collision.config import ContactReductionConfig  # noqa: E402
from ostrich.core.engine_config import (ComplianceConfig, ContactsConfig, LinearSolverConfig,  # noqa: E402
                                        NewtonRaphsonConfig, WarmStartConfig)
from ostrich.core.model_builder import OstrichModelBuilder  # noqa: E402
from ostrich.optim.zeroth_order import fixed_iteration_config  # noqa: E402
from terrain import add_to_builder as add_terrain  # noqa: E402

BODIES = ("chassis", "left_wheel", "right_wheel", "rear_wheel")
NUM_WHEELS = 3
WHEEL_DOFS = slice(6, 9)      # per-world dof indices of the three wheel joints
WHEEL_AXIS = np.array([0.0, 1.0, 0.0])   # wheel joint axis in the chassis frame


def build_model(num_worlds: int, k_p: float = 250.0, terrain=None):
    """num_worlds replicas of the Helhest Junior above a ground plane, or above a
    terrain.Terrain heightfield shared by all worlds (one global shape: replicated per
    world, a 100 m terrain x 2000 worlds exceeds warp's 32-bit array size)."""
    b = OstrichModelBuilder()
    shared = None
    if terrain is None:
        b.add_ground_plane()
    else:
        shared = OstrichModelBuilder()
        add_terrain(shared, terrain)
    create_helhest_junior_model(b, xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity()), is_visible=False,
                                control_mode="velocity", k_p=k_p, k_d=0.0)
    return b.finalize_replicated(num_worlds=num_worlds, gravity=-9.81, global_builder=shared)


def collision_pipeline(model, triangle_pairs_per_world: int = 16384):
    """Newton's default pipeline (explicit broad phase) with a triangle-pair budget that
    scales with the world count. A robot on the 5 cm terrain grid needs ~6k pairs per
    world; the default 1M total overflows (and drops contacts) above ~170 worlds."""
    return newton.CollisionPipeline(model, broad_phase="explicit",
                                    max_triangle_pairs=triangle_pairs_per_world * model.world_count)


def engine_config(fixed_iterations: bool = True) -> OstrichEngineConfig:
    """examples/conf/engine/ostrich.yaml settings, made Markov and world-independent:
    no warm start (it seeds a step with the previous step's forces, i.e. history
    beyond (state, control)) and fixed solver iteration counts (early stopping is
    decided across all worlds and couples them). fixed_iterations=False keeps early
    stopping (Newton atol 1e-3): ~4.6x cheaper for one interactive world, and within
    ~0.1 m of the fixed-iteration trajectory over an 8 s drive."""
    ec = OstrichEngineConfig(
        nr=NewtonRaphsonConfig(max_iters=16, backtrack_min_iter=4, atol=1e-3, w_relaxation=0.5),
        linear=LinearSolverConfig(max_iters=26, tol=1e-3, atol=1e-3, regularization=1e-6),
        compliance=ComplianceConfig(joint=6e-10, contact=1e-6, friction=1e-8),
        contacts=ContactsConfig(max_per_world=256,
                                reduction=ContactReductionConfig(policy="fps", max_per_pair=8)),
        warm_start=WarmStartConfig(enabled=False),
    )
    return fixed_iteration_config(ec) if fixed_iterations else ec


def create_engine(model, num_steps: int):
    return engine_config().create_engine(model, sim_steps=num_steps, logging_config=LoggingConfig(),
                                         differentiable_simulation=False)


@dataclass
class ContactSlots:
    body: np.ndarray        # (S,) body index within a world
    point0: np.ndarray      # (S, 3) point in that body's frame
    thickness: np.ndarray   # (S,)
    kind: list              # (S,) "wheel" / "box"


def contact_slots(model) -> ContactSlots:
    """NeRD fixed contact slots for one world (identical for every world)."""
    bpw = model.body_count // model.world_count
    types, scales = model.shape_type.numpy(), model.shape_scale.numpy()
    xforms, bodies = model.shape_transform.numpy(), model.shape_body.numpy()
    flags = model.shape_flags.numpy()
    collide = int(newton.ShapeFlags.COLLIDE_SHAPES)
    body, point0, thickness, kind = [], [], [], []
    for s in np.nonzero(model.shape_world.numpy() == 0)[0]:          # world 0's shapes (global ones are -1)
        if bodies[s] < 0 or not (int(flags[s]) & collide):
            continue
        tf = wp.transform(wp.vec3(*xforms[s][:3]), wp.quat(*xforms[s][3:]))
        if types[s] == newton.GeoType.CYLINDER:          # capsule rule: axle endpoints, thickness = radius
            radius, half = scales[s][0], scales[s][1]
            for sgn in (1.0, -1.0):
                point0.append(np.array(wp.transform_point(tf, wp.vec3(0.0, 0.0, sgn * half))))
                body.append(bodies[s] % bpw); thickness.append(radius); kind.append("wheel")
        elif types[s] == newton.GeoType.BOX:              # box rule: 8 corners, thickness 0
            hx, hy, hz = scales[s][:3]
            for cx in (-hx, hx):
                for cy in (-hy, hy):
                    for cz in (-hz, hz):
                        point0.append(np.array(wp.transform_point(tf, wp.vec3(cx, cy, cz))))
                        body.append(bodies[s] % bpw); thickness.append(0.0); kind.append("box")
        else:
            raise NotImplementedError(f"no contact-slot rule for shape type {types[s]}")
    return ContactSlots(np.array(body), np.array(point0, dtype=np.float64), np.array(thickness), kind)


def body_com(model) -> np.ndarray:
    """(bodies_per_world, 3) centre of mass in each body's frame."""
    return model.body_com.numpy()[: model.body_count // model.world_count].astype(np.float64)


def wheel_offsets(model) -> np.ndarray:
    """(3, 3) wheel joint positions in the chassis frame (joints 1..3 of a world)."""
    return model.joint_X_p.numpy()[1:1 + NUM_WHEELS, :3].astype(np.float64)
