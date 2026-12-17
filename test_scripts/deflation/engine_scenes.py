"""Scenes for the in-engine DPCR experiments (engine_dpcr.py).

    terrain   Helhest driving over the surface.obj mesh (dump_linear_systems.py),
              k = 18 joint/control rows
    chain     12-link chain, masses alternating by 100, no contacts
              (adjoint_articulated.py), k = 72
    marv      tracked MARV of examples/marv_tracked (chassis, 4 flippers, 4 tracks of
              12 capsules on FIXED track joints) driving into the boulder field of
              examples/marv/control.py; step size and contact budget of
              examples/conf/marv_tracked.yaml, default contact compliance (1e-4,
              not the example's 1e-9). Until 2026-12-01: a wheeled
              approximation (16 sphere wheels, k = 120).

Each scene gives a model builder (with num_worlds), the step size, the number of
steps, the control field and per-step targets, and the control DOFs whose
gradients the adjoint experiments look at. Optionally: engine config overrides,
and a driver that moves kinematic parts (the MARV tracks) to their pose of a given
step; it is called before every forward step and every backward step.
"""

import random
from dataclasses import dataclass, field
from typing import Callable

import newton
import numpy as np
import warp as wp

from examples.marv_tracked.common import create_marv_tracked_model
from examples.marv_tracked.control import update_track_joints_kernel
from ostrich.core.engine_config import ContactsConfig
from ostrich.core.model_builder import OstrichModelBuilder
from test_scripts.deflation.adjoint_articulated import build_chain, targets_for
from test_scripts.dump_linear_systems import build_helhest_surface_model

CHAIN_LINKS, CHAIN_MASS_RATIO = 12, 100.0
MARV_DT = 0.03                               # examples/conf/simulation/marv_tracked.yaml
MARV_TRACK_SPEED = 0.75                      # m/s, all four tracks (forward of examples/marv_tracked)
MARV_FLIPPER_DOFS = (6, 7, 8, 9)             # after the 6 DOFs of the chassis free joint


@dataclass(frozen=True)
class Scene:
    name: str
    label: str
    build: Callable[[int], newton.Model]     # num_worlds -> model
    dt: float
    steps: int
    control_field: str                       # "joint_target_vel" | "joint_target_pos"
    targets: Callable[[int, int], np.ndarray]  # (step, num_dofs) -> targets of one world
    grad_dofs: tuple                         # control DOFs whose gradients are compared
    engine_overrides: dict = field(default_factory=dict)  # OstrichEngineConfig fields
    make_driver: Callable | None = None      # model -> (step -> None), poses kinematic parts
    feedback: bool = False                   # targets(step, num_dofs, state), state at the step's start


def _terrain_targets(step, num_dofs):
    t = np.zeros(num_dofs, dtype=np.float32)
    t[-3:] = 6.0                             # the three wheels, as in dump_linear_systems.py
    return t


def _chain_targets(step, num_dofs):
    return targets_for(None, CHAIN_LINKS)


def _marv_targets(step, num_dofs):
    return np.zeros(num_dofs, dtype=np.float32)    # flippers hold their angle


def build_marv_model(num_worlds=1):
    """Tracked MARV in front of the boulder field and stairs of examples/marv/control.py."""
    builder = OstrichModelBuilder()
    builder.rigid_gap = 0.2
    _, track_info = create_marv_tracked_model(builder, xform=MARV_START)
    add_marv_terrain(builder)
    joints_per_world = builder.joint_count
    model = builder.finalize_replicated(num_worlds=num_worlds, gravity=-9.81, requires_grad=True)
    model.marv_tracks = (track_info, joints_per_world)
    return model


def make_track_driver(model, speed=MARV_TRACK_SPEED, dt=MARV_DT):
    """Moves the capsules of all tracks in all worlds to their pose of step `step`, as
    examples/marv_tracked/control.py does: track coordinate u = speed * dt * (step + 1),
    written into the FIXED track joints' parent frames (model.joint_X_p, which the engine
    reads through a view). Deterministic in `step`, so the backward pass can restore the
    pose of every step (the TrajectoryBuffer does not store joint_X_p)."""
    track_info, J = model.marv_tracks
    W, dev = model.world_count, model.device
    offsets = model.track_u_offset.numpy()
    tracks = []
    for info in track_info.values():
        idx = np.array(info["indices"])
        all_idx = (idx[None, :] + J * np.arange(W)[:, None]).ravel()
        tracks.append((wp.array(all_idx, dtype=int, device=dev),
                       wp.array(offsets[all_idx], dtype=wp.float32, device=dev), info["helper"], info["xform"]))
    u = wp.zeros(1, dtype=wp.float32, device=dev)

    def drive(step):
        u.fill_(speed * dt * (step + 1))
        for indices, offs, h, xform in tracks:
            wp.launch(update_track_joints_kernel, dim=len(indices), device=dev, inputs=[
                indices, offs, u, xform, h.r1, h.r2, wp.vec2(h.p1_top), wp.vec2(h.p2_top),
                wp.vec2(h.p1_bot), wp.vec2(h.p2_bot), wp.vec2(h.c1), wp.vec2(h.c2),
                h.L1, h.L2, h.L3, h.total_len, h.ang_f_start, h.ang_r_start, model.joint_X_p])
    return drive


MARV_START = wp.transform((2.0, 0.0, 0.5), wp.quat_identity())


def add_marv_terrain(builder):
    """Ground, stairs and the seeded boulder field of the marv scene (also used by the
    tracked MARV of render_scenes.py)."""
    ground_cfg = newton.ModelBuilder.ShapeConfig(ke=1.0e4, kd=1.0e3, kf=1.0e3, mu=1.0)
    builder.add_ground_plane(cfg=ground_cfg)
    step_depth, step_height, step_width, start_x, start_y = 0.6, 0.08, 4.0, 5.0, -4.0
    for i in range(6):
        h = (i + 1) * step_height
        builder.add_shape_box(-1, wp.transform(wp.vec3(start_x + i * step_depth, start_y, h / 2.0), wp.quat_identity()),
                              hx=step_depth / 2.0, hy=step_width / 2.0, hz=h / 2.0, cfg=ground_cfg)
    rng = random.Random(42)
    for _ in range(30):
        rx, ry = rng.uniform(3.0, 12.0), rng.uniform(-2.0, 2.0)
        builder.add_shape_box(
            -1, wp.transform(wp.vec3(rx, ry, 0.05), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), rng.uniform(0, 3.14))),
            hx=rng.uniform(0.15, 0.5), hy=rng.uniform(0.15, 0.5), hz=rng.uniform(0.05, 0.15), cfg=ground_cfg)


SCENES = {
    "terrain": Scene("terrain", "Helhest, terrain", lambda w: build_helhest_surface_model(num_worlds=w),
                     dt=0.03, steps=25, control_field="joint_target_vel", targets=_terrain_targets,
                     grad_dofs=(-3, -2, -1)),
    "chain": Scene("chain", "12-link chain", lambda w: build_chain(CHAIN_LINKS, CHAIN_MASS_RATIO, num_worlds=w),
                   dt=0.01, steps=40, control_field="joint_target_vel", targets=_chain_targets,
                   grad_dofs=tuple(range(CHAIN_LINKS))),
    "marv": Scene("marv", "MARV, boulders", build_marv_model,
                  dt=MARV_DT, steps=50, control_field="joint_target_vel", targets=_marv_targets,
                  grad_dofs=MARV_FLIPPER_DOFS,
                  # contacts budget of examples/conf/marv_tracked.yaml; its contact compliance
                  # 1e-9 is not used: with it the strength rule of DPCR + 8 rows picks nearly
                  # dependent contact-row pairs and the float32 Cholesky of A_SS fails (NaN).
                  engine_overrides=dict(contacts=ContactsConfig(max_per_world=1024)),
                  make_driver=make_track_driver),
}
