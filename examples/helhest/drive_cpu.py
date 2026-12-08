"""Drive Helhest over stairs, a ramp and boulders with the C++ CPU engine (cpp/), keys I/J/K/L.

Physics and collision run in the C++ engine; Newton's GL viewer only draws the poses it returns.
Build the module first:

    cmake -S cpp -B cpp/build-py -G Ninja -DOSTRICH_CPU_PYTHON=ON -DOSTRICH_CPU_TESTS=OFF \\
          -DPython_EXECUTABLE=$(which python) && cmake --build cpp/build-py
    python examples/helhest/drive_cpu.py             # stairs, ramp and boulders
    python examples/helhest/drive_cpu.py --surface   # the triangle-mesh terrain of surface_drive.py

The course is the one in control.py (static boxes); obstacles use mu = 0.7. --surface uses
assets/surface.obj placed as in surface_drive.py, but with a 0.1 m contact gap where
surface_drive.py uses 0.5 m: about 25% faster, and the robot still moves only ~2 cm per step.
The gap changes how far the robot slides sideways on the slope (--gap 0.5 reproduces
surface_drive.py). The C++ collision handles an infinite plane
against spheres, boxes and cylinders, and boxes, cylinders and triangle meshes against boxes and
cylinders (cpp/include/ostrich_cpu/collision.hpp).
"""

import argparse
import pathlib
import random
import sys
import time

import newton
import numpy as np
import warp as wp

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "cpu_parity"))
sys.path.insert(0, str(ROOT / "examples"))

from harness import import_cpu_module  # noqa: E402
from helhest.common import ASSETS_DIR  # noqa: E402
from helhest.common import create_helhest_model  # noqa: E402
from ostrich.core.model_builder import OstrichModelBuilder  # noqa: E402
from ostrich.export import export_model  # noqa: E402
from ostrich.simulation.sim_config import RenderingConfig  # noqa: E402

DT = 0.01
FRAME_DT = 1.0 / 30.0
WHEEL_DOFS = slice(6, 9)  # left, right, rear
FORWARD, TURN = 7.0, 3.0  # wheel speeds [rad/s], as in control.py


def add_course(b):
    """Stairs, a ramp and boulders, laid out as in control.py."""
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.7)
    for i in range(6):  # stairs: 8 cm steps
        h = (i + 1) * 0.08
        b.add_shape_box(-1, wp.transform(wp.vec3(5.0 + i * 0.6, -4.0, h / 2), wp.quat_identity()),
                        hx=0.3, hy=2.0, hz=h / 2, cfg=cfg)
    angle = float(np.arctan2(1.0, 5.0))  # ramp: 1 m over 5 m
    b.add_shape_box(-1, wp.transform(wp.vec3(7.0, 4.0, 0.45), wp.quat_from_axis_angle(wp.vec3(0, 1, 0), -angle)),
                    hx=2.5, hy=2.0, hz=0.05, cfg=cfg)
    random.seed(42)  # boulders
    for _ in range(30):
        x, y = random.uniform(3.0, 12.0), random.uniform(-2.0, 2.0)
        yaw = random.uniform(0, 3.14)
        b.add_shape_box(-1, wp.transform(wp.vec3(x, y, 0.05), wp.quat_from_axis_angle(wp.vec3(0, 0, 1), yaw)),
                        hx=random.uniform(0.15, 0.5), hy=random.uniform(0.15, 0.5), hz=random.uniform(0.05, 0.15),
                        cfg=cfg)


def build():
    b = OstrichModelBuilder()
    b.rigid_gap = 0.1
    b.add_ground_plane()
    add_course(b)
    create_helhest_model(b, xform=wp.transform(wp.vec3(0, 0, 0.4), wp.quat_identity()),
                         control_mode="velocity", k_p=150.0, k_d=0.0)
    return b.finalize_replicated(num_worlds=1, gravity=-9.81)


def build_surface(gap=0.1):
    """Helhest on the surface.obj terrain mesh, placed and scaled as in surface_drive.py."""
    import openmesh

    b = OstrichModelBuilder()
    b.rigid_gap = gap
    create_helhest_model(b, xform=wp.transform(wp.vec3(-1.5, 0.0, 1.7), wp.quat_identity()),
                         control_mode="velocity", k_p=150.0, k_d=0.0)
    surface = openmesh.read_trimesh(str(ASSETS_DIR / "surface.obj"))
    points = np.array(surface.points()) * np.array([6.0, 6.0, 4.0]) + np.array([0.0, 0.0, 0.05])
    indices = np.array(surface.face_vertex_indices(), dtype=np.int32).flatten()
    terrain = newton.ModelBuilder()  # a global shape (world -1), as in surface_drive.py
    terrain.add_shape_mesh(body=-1, mesh=newton.Mesh(points, indices),
                           cfg=newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.5))
    return b.finalize_replicated(num_worlds=1, gravity=-9.81, global_builder=terrain)


def wheel_targets(viewer):
    left = right = 0.0
    if viewer.is_key_down("i"):
        left += FORWARD
        right += FORWARD
    if viewer.is_key_down("k"):
        left -= FORWARD
        right -= FORWARD
    if viewer.is_key_down("j"):
        left -= TURN
        right += TURN
    if viewer.is_key_down("l"):
        left += TURN
        right -= TURN
    return [left, right, 0.5 * (left + right)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--surface", action="store_true", help="drive on the surface.obj terrain mesh")
    parser.add_argument("--gap", type=float, default=0.1, help="contact gap on the surface [m] (default 0.1)")
    args = parser.parse_args()
    cpu = import_cpu_module()
    model = build_surface(args.gap) if args.surface else build()
    cpu_model = cpu.parse_model(export_model(model))
    engine = cpu.Engine(cpu_model)  # default config, matching the Warp engine's defaults

    state = model.state()
    body_q = state.body_q.numpy().astype(float)
    body_qd = state.body_qd.numpy().astype(float)
    body_f = np.zeros_like(body_qd)
    target_pos = np.zeros(model.joint_dof_count)
    target_vel = np.zeros(model.joint_dof_count)

    viewer = RenderingConfig(vis_type="gl").create_viewer(model, None)
    viewer.set_model(model)
    print("Keys: I/K forward/back, J/L turn. Close the window to quit.")

    sim_time, busy, steps, last_report = 0.0, 0.0, 0, time.perf_counter()
    while viewer.is_running():
        frame_start = time.perf_counter()
        if not viewer.is_paused():
            target_vel[WHEEL_DOFS] = wheel_targets(viewer)
            t0 = time.perf_counter()
            for _ in range(round(FRAME_DT / DT)):
                contacts = cpu.collide(cpu_model, body_q)
                body_q, body_qd, *_ = engine.step(body_q, body_qd, body_f, target_pos, target_vel,
                                                  **contacts, dt=DT)
                steps += 1
            busy += time.perf_counter() - t0
            sim_time += round(FRAME_DT / DT) * DT
            state.body_q.assign(body_q.astype(np.float32))

        viewer.begin_frame(sim_time)
        viewer.log_state(state)
        viewer.end_frame()

        now = time.perf_counter()
        if now - last_report > 2.0 and steps:
            print(f"collision + step: {busy / steps * 1e3:.3f} ms per {DT * 1e3:.0f} ms step "
                  f"(Python loop included); chassis at {np.round(body_q[0, :3], 2)}")
            busy, steps, last_report = 0.0, 0, now
        time.sleep(max(0.0, FRAME_DT - (time.perf_counter() - frame_start)))  # real time
    viewer.close()


if __name__ == "__main__":
    main()
