"""GPU time of the linear solver variants on the 9 wheeled scenes.

Scenes: those of dump_wheeled_systems.py (helhest, taros6, jackal x flat, surface, stairs;
dt 0.02, 100 steps = 2 s, the scripted "drive forward" targets), one world, engine config
examples/conf/engine/ostrich.yaml. The variants change only linear.*:

    Jacobi PCR               the yaml as is (PCR cap 26, tol = atol = 1e-3)
    DPCR + 8 strength rows   joint/control rows + 8 contact rows by strength of connection
    DPCR + 8 rho rows        ... by raw rho = (A_rr - c_r) / c_r
    DPCR + 8 kaporin rows    ... by the greedy Kaporin search
    DPCR, rho-pivoted        joint/control rows + rho-pivoted Cholesky (tau 1e2, <= 16 rows)
    DPCR + bodies            joint/control rows + the 3 stiffest motions per body
                             (stiffness-from-bodies)
    Cholesky, refine 0 | 1   direct float64 Cholesky of the active rows of A, with 0 or 1
                             step of iterative refinement (linear.solver = "cholesky")

Measured with engine_dpcr.py, rolled out as CUDA graphs like production: forward_budget
(Newton iterations per step and linear-solver iterations over the last 80% of the rollout)
and forward_time (CUDA-graph replays of the production engine.step at 5 states along the
rollout: ms per step, and ms per Newton iteration of the preconditioner/factor phase and the
solve phase).

Run (from the repo root, on cuda:0):
    PYTHONPATH=. .venv/bin/python test_scripts/deflation/time_wheeled.py [--robot R] [--map M]
Output: data/baselines/wheeled_timing.json (merged per scene), and a table on stdout.
"""

import argparse
import dataclasses
import json
import pathlib
import sys

import hydra
import newton
import numpy as np
import warp as wp
from omegaconf import OmegaConf

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import test_scripts.deflation.dump_wheeled_systems as W  # noqa: E402
import test_scripts.deflation.engine_dpcr as E  # noqa: E402
from test_scripts.deflation.engine_scenes import SCENES, Scene  # noqa: E402

DT, STEPS = 0.02, 100
OUT = REPO_ROOT / "data/baselines/wheeled_timing.json"


def variants(base):
    r = dataclasses.replace
    return {
        "Jacobi PCR": base,
        "DPCR + 8 strength rows": r(base, deflation="joint_control", deflation_strength_rows=8,
                                    deflation_einv="triangular"),
        "DPCR + 8 rho rows": r(base, deflation="joint_control", deflation_strength_rows=8,
                               deflation_row_score="rho", deflation_einv="triangular"),
        "DPCR + 8 kaporin rows": r(base, deflation="joint_control", deflation_strength_rows=8,
                                   deflation_row_score="kaporin", deflation_einv="triangular"),
        "DPCR, rho-pivoted": r(base, deflation="rho_pivoted", deflation_einv="triangular"),
        "DPCR + bodies": r(base, deflation="stiffness_from_bodies", deflation_einv="triangular"),
        "Cholesky, refine 0": r(base, solver="cholesky", cholesky_refine_steps=0),
        "Cholesky, refine 1": r(base, solver="cholesky", cholesky_refine_steps=1),
    }


def world_variation(robot, map_name, num_worlds):
    """Start pose (x, y, z, yaw) and drive-speed factor of every world. World 0 is the nominal
    run of dump_wheeled_systems.py; world w > 0 is drawn from its own seed, so it is the same
    in every batch that contains it (a batch is the first num_worlds worlds):

        flat, stairs   x - U(0, 0.3) m, y + U(-0.3, 0.3) m, yaw U(-15, 15) deg
        surface        x, y + U(-3, 3) m, any yaw, z from the terrain under the footprint
        all            speed factor U(0.7, 1)"""
    surface = map_name == "surface"
    pts = W.surface_mesh()[0] if surface else None
    x0, y0 = W.START_XY if surface else (0.0, 0.0)
    pose, speed = np.zeros((num_worlds, 4)), np.ones(num_worlds)
    for w in range(num_worlds):
        dx, dy, yaw = 0.0, 0.0, 0.0
        if w > 0:
            u = np.random.default_rng([0, w]).uniform(size=4)
            if surface:
                dx, dy, yaw = 6.0 * u[0] - 3.0, 6.0 * u[1] - 3.0, 2.0 * np.pi * u[2] - np.pi
            else:
                dx, dy, yaw = -0.3 * u[0], 0.6 * u[1] - 0.3, np.radians(30.0 * u[2] - 15.0)
            speed[w] = 0.7 + 0.3 * u[3]
        xy = (x0 + dx, y0 + dy)
        z = W.surface_spawn_z(robot, pts, xy, yaw) if surface else W.ROBOTS[robot]["rest_z"]
        pose[w] = (*xy, z, yaw)
    return pose, speed


def wheeled_scene(robot, map_name, num_worlds=1):
    """A Scene for engine_dpcr.py, and the yaml's linear config. The worlds differ as in
    world_variation; with one world it is the nominal run."""
    ex_cfg = W.example_config(robot)
    eng = hydra.utils.instantiate(OmegaConf.load(W.CONF_DIR / "engine/ostrich.yaml"))
    overrides = {f.name: getattr(eng, f.name) for f in dataclasses.fields(eng) if f.name not in ("linear", "profiling")}

    # Built once per scene and shared by forward_budget and forward_time, as engine_dpcr.py
    # already shares one model across the variants (each rollout starts from model.state()).
    model = W.build_model(robot, map_name, ex_cfg, num_worlds)[0]
    pose, speed = world_variation(robot, map_name, num_worlds)
    q = model.joint_q.numpy().reshape(num_worlds, -1)        # the root free joint comes first
    q[:, :3] = pose[:, :3]
    q[:, 3:7] = np.stack([0 * speed, 0 * speed, np.sin(pose[:, 3] / 2), np.cos(pose[:, 3] / 2)], axis=1)
    model.joint_q.assign(q.ravel())
    # Newton's contact buffers are shared by all worlds and do not grow enough with their
    # number: with the defaults, 16 helhests on the surface overflow the contact buffer and 64
    # also the mesh contact reducer (max_triangle_pairs slots, no warning), and they sink into
    # the terrain. Needed per world: <= 185 contacts, <= 17.4k reducer slots.
    model.collide(model.state(), collision_pipeline=newton.CollisionPipeline(
        model, broad_phase="explicit", rigid_contact_max=max(1000, 256 * num_worlds),
        max_triangle_pairs=max(1_000_000, 40_000 * num_worlds)))
    # Only joint_target_vel is written per step; the position targets (TAROS steering)
    # stay at the model default, which must be the "straight ahead" zero of the driver.
    assert not model.control().joint_target_pos.numpy().any()

    def build(n):
        assert n == num_worlds, f"this scene was built with {num_worlds} worlds"
        return model

    driver = W.Driver(robot, model.joint_dof_count // num_worlds, DT)
    seq = []
    for _ in range(STEPS):
        pos, vel = driver.targets()
        assert not pos.any()
        seq.append((speed[:, None] * vel).astype(np.float32))
    name = f"{robot}_{map_name}"
    scene = Scene(name, f"{robot}, {map_name}", build, DT, STEPS, "joint_target_vel",
                  lambda step, num_dofs: seq[step], grad_dofs=(), engine_overrides=overrides)
    return scene, eng.linear


COLS = ("newton_mean", "iters_p50", "it_preconditioner", "it_cr_solve", "step_total")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", choices=[*W.ROBOTS, "all"], default="all")
    ap.add_argument("--map", choices=[*W.MAPS, "all"], default="all")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    robots = list(W.ROBOTS) if args.robot == "all" else [args.robot]
    maps = list(W.MAPS) if args.map == "all" else [args.map]
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    with wp.ScopedDevice(args.device):
        for robot in robots:
            for map_name in maps:
                scene, base = wheeled_scene(robot, map_name)
                SCENES[scene.name] = scene
                E.VARIANTS.clear()
                E.VARIANTS.update(variants(base))
                budget, timing = E.forward_budget(scene.name), E.forward_time(scene.name)
                results[scene.name] = {v: {**budget[v], **timing[v]} for v in E.VARIANTS}
                OUT.write_text(json.dumps(results, indent=1))
                print(f"\n{scene.label}   " + "  ".join(f"{c:>17s}" for c in COLS))
                for v, row in results[scene.name].items():
                    print(f"  {v:24s} " + "  ".join(f"{row[c]:17.3g}" for c in COLS))


if __name__ == "__main__":
    main()
