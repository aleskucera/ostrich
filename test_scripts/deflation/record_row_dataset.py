"""Record linear systems for learning which contact rows DPCR should eliminate.

Robots helhest, taros6, jackal (dump_wheeled_systems.py) on 7 scenes:

    flat, surface, stairs   as in dump_wheeled_systems.py
    back, tip               started upside down / rolled by 110 deg, on flat ground
    ridge                   chassis on a narrow box, 1 cm higher than its underside at rest
    spike                   a thin, long box between the wheels, touching the chassis

Every world differs in start position and yaw, forward speed, turn rate, wheel friction and
chassis mass (`variation`). One rollout per scene and solver, each with its own seed:

    0  DPCR + 8 Kaporin rows   all worlds kept
    1  DPCR + 16 rho rows      the first third of the worlds kept
    2  Jacobi PCR              the default engine (ostrich.yaml as is), all worlds kept

Neighbouring Newton iterations are nearly identical, so only iterations NEWTON_ITS of every
STEP_STRIDE-th step are stored; the first iteration has hardly any stiff contact row yet. A
system is dropped if it has fewer than MIN_CONTACT_ROWS active contact rows, or if its world has
diverged (non-finite values or |b| > MAX_B).

The raw matrix-free system is stored, not the picked rows, so labels can be computed later.
Arrays are those of dump_wheeled_systems.py, (systems, 1, N_c, ...), plus per system: world,
step_idx, iter_in_step, solver (the number above), and the variation of its world.

Run (from the repo root, on cuda:0):
    PYTHONPATH=. .venv/bin/python test_scripts/deflation/record_row_dataset.py [--robot R] [--scene S]
    ... --solvers 2        only these solvers; their systems are replaced in an existing file,
                           those of the other solvers are kept
Output: data/baselines/row_selection/{robot}_{scene}.npz
"""

import argparse
import pathlib
import sys
import time

import hydra
import newton
import numpy as np
import warp as wp
from omegaconf import OmegaConf

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import test_scripts.deflation.dump_wheeled_systems as W  # noqa: E402
from ostrich import LoggingConfig  # noqa: E402

SCENES = ("flat", "surface", "stairs", "back", "tip", "ridge", "spike")
DT, STEPS = 0.02, 60
STEP_STRIDE, NEWTON_ITS = 6, (2, 6, 15)
MIN_CONTACT_ROWS, MAX_B = 12, 1e8
# (name, linear.* on top of ostrich.yaml, kept share of the worlds is 1 / the last number)
SOLVERS = (
    ("kaporin 8", dict(deflation="joint_control", deflation_strength_rows=8, deflation_row_score="kaporin"), 1),
    ("rho 16", dict(deflation="joint_control", deflation_strength_rows=16, deflation_row_score="rho"), 3),
    ("jacobi", dict(), 1),
)
VARIED = ("x", "y", "yaw", "speed", "turn", "friction", "payload")


def _box(x0, x1, y0, y1, z0, z1):
    return np.array([(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])


def outline(robot):
    """Corner points of chassis and wheels in the body frame, and z of the chassis underside."""
    if robot == "jackal":
        c = W.JackalConfig
        (l, w, h), wheels, r, hw = c.CHASSIS_SIZE, c.WHEEL_POSITIONS.values(), c.WHEEL_RADIUS, c.WHEEL_WIDTH / 2
        chassis = _box(-l / 2, l / 2, -w / 2, w / 2, 0.0, h)
    elif robot == "taros6":
        c = W.Taros6Config
        wheels, r, hw = c.WHEEL_POSITIONS.values(), c.WHEEL_RADIUS, c.WHEEL_WIDTH / 2
        chassis = _box(-c.LENGTH / 2, c.LENGTH / 2, -c.WIDTH / 2, c.WIDTH / 2, c.HULL_BOTTOM_Z, c.HULL_TOP_Z)
    else:
        c = W.HelhestConfig
        (l, w, h), r, hw = c.CHASSIS_SIZE, c.WHEEL_RADIUS, 0.1
        wheels = (c.LEFT_WHEEL_POS, c.RIGHT_WHEEL_POS, c.REAR_WHEEL_POS)
        chassis = _box(-l / 2 - 0.05, l / 2, -w / 2, w / 2, -h / 2, h / 2)
    pts = [chassis] + [np.array([float(v) for v in p]) + _box(-r, r, -hw, hw, -r, r) for p in wheels]
    return np.vstack(pts), chassis[:, 2].min()


def build_model(robot, scene, ex_cfg, num_worlds):
    """dump_wheeled_systems.build_model; ridge and spike take the place of the stairs."""
    if scene not in ("ridge", "spike"):
        return W.build_model(robot, scene if scene in W.MAPS else "flat", ex_cfg, num_worlds)[0]
    h = W.ROBOTS[robot]["rest_z"] + outline(robot)[1] + 0.01
    hx, hy = (0.02, 0.1) if scene == "ridge" else (0.15, 0.01)

    def obstacle(builder, cfg, **_):
        builder.add_shape_box(-1, wp.transform(wp.vec3(0.0, 0.0, h / 2), wp.quat_identity()),
                              hx=hx, hy=hy, hz=h / 2, cfg=cfg)

    add_stairs, W.add_stairs = W.add_stairs, obstacle
    try:
        return W.build_model(robot, "stairs", ex_cfg, num_worlds)[0]
    finally:
        W.add_stairs = add_stairs


def variation(scene, num_worlds, seed):
    """{name: (num_worlds,)}: start offsets [m, rad], speed and turn factors, wheel friction and
    chassis mass factors. Every second world drives straight: wheels that slide in a turn leave
    fewer stiff rows."""
    u = np.random.default_rng([seed, SCENES.index(scene)]).uniform(size=(num_worlds, len(VARIED)))
    lim = dict(speed=(0.4, 1.0), turn=(-1.0, 1.0), friction=(0.6, 1.4), payload=(0.8, 1.6))
    if scene == "surface":
        lim.update(x=(-3.0, 3.0), y=(-3.0, 3.0), yaw=(-np.pi, np.pi))
    elif scene == "stairs":
        lim.update(x=(0.0, 0.5), y=(-0.3, 0.3), yaw=(-0.4, 0.4), turn=(-0.3, 0.3))
    elif scene in ("ridge", "spike"):
        lim.update(x=(-0.1, 0.1), y=(-0.05, 0.05), yaw=(-0.5, 0.5))
    else:
        lim.update(x=(0.0, 0.0), y=(0.0, 0.0), yaw=(-np.pi, np.pi))
    v = {k: lim[k][0] + (lim[k][1] - lim[k][0]) * u[:, i] for i, k in enumerate(VARIED)}
    v["turn"][::2] = 0.0
    return v


def start_pose(robot, scene, v, w):
    """Position and quaternion (yaw about z after the roll about x) of world w."""
    x, y, yaw = v["x"][w], v["y"][w], v["yaw"][w]
    roll = {"back": np.pi, "tip": np.radians(110.0)}.get(scene, 0.0)
    if scene == "surface":
        x, y = W.START_XY[0] + x, W.START_XY[1] + y
        z = W.surface_spawn_z(robot, W.surface_mesh()[0], (x, y), yaw)
    elif roll:
        pts = outline(robot)[0]
        z = 0.02 - (pts[:, 1] * np.sin(roll) + pts[:, 2] * np.cos(roll)).min()
    else:
        z = W.ROBOTS[robot]["rest_z"] + (0.02 if scene in ("ridge", "spike") else 0.0)
    cy, sy, cr, sr = np.cos(yaw / 2), np.sin(yaw / 2), np.cos(roll / 2), np.sin(roll / 2)
    return (x, y, z), (cy * sr, sy * sr, sy * cr, cy * cr)


def drive_targets(robot, v, w, num_dofs):
    """Final joint position and velocity targets of world w: the example's drive speed and turn
    rate, scaled."""
    pos, vel = np.zeros(num_dofs, np.float32), np.zeros(num_dofs, np.float32)
    s, t = v["speed"][w], v["turn"][w]
    if robot == "helhest":
        left, right = 7.0 * s * (1 - 0.5 * t), 7.0 * s * (1 + 0.5 * t)
        vel[6:9] = left, right, (left + right) / 2
    elif robot == "taros6":
        c = W.taros_control
        pos[6::2], vel[7::2] = W.wheel_commands(c.DRIVE_SPEED * s, 0.0, c.YAW_RATE * s * t)
    else:
        c = W.jackal_control
        vel[6:] = W.wheel_speeds(c.DRIVE_SPEED * s, c.YAW_RATE * t)
    return pos, vel


class Recorder:
    """Wraps engine.cr_solver.solve and stores the Newton systems of the first `keep` worlds."""

    def __init__(self, engine, keep):
        self.engine, self.keep, self.records, self.active = engine, keep, [], False
        self.step = self.newton_it = 0
        self.orig, engine.cr_solver.solve = engine.cr_solver.solve, self

    def __call__(self, A, b, x, preconditioner, iters, tol, atol, log=False):
        # Without deflation the warm start (C = 0, another x) goes through the same solver object.
        newton_solve = x.ptr == self.engine.data.dconstr_force.full.ptr
        if newton_solve and self.active and self.newton_it in NEWTON_ITS:
            d = A.data
            rec = dict(J_values=d.J_values, constr_body_idx=d.constraint_body_idx,
                       constr_active_mask=d.constraint_active_mask, C_values=d.C_values,
                       body_inv_mass=d.body_inv_mass, world_inv_inertia=d.world_inv_inertia, b=b)
            rec = {k: a.numpy()[:self.keep] for k, a in rec.items()}
            rec["step_idx"], rec["iter_in_step"] = self.step, self.newton_it
            self.records.append(rec)
        self.newton_it += newton_solve
        return self.orig(A=A, b=b, x=x, preconditioner=preconditioner, iters=iters, tol=tol, atol=atol, log=log)

    def stacked(self, first_contact_row):
        """Usable systems as (systems, 1, ...) arrays, and the number of diverged ones."""
        arrays = [k for k, a in self.records[0].items() if isinstance(a, np.ndarray)]
        out = {k: np.concatenate([r[k] for r in self.records]) for k in arrays}
        for k in ("step_idx", "iter_in_step"):
            out[k] = np.repeat([r[k] for r in self.records], self.keep)
        out["world"] = np.tile(np.arange(self.keep), len(self.records))
        finite = np.all([np.isfinite(out[k].reshape(len(out[k]), -1)).all(axis=1) for k in arrays], axis=0)
        diverged = ~finite | ~(np.abs(out["b"]).max(axis=1) <= MAX_B)
        ok = ~diverged & ((out["constr_active_mask"][:, first_contact_row:] > 0).sum(axis=1) >= MIN_CONTACT_ROWS)
        out = {k: a[ok] for k, a in out.items()}
        for k in arrays:
            out[k] = out[k][:, None]
        return out, int(diverged.sum())


def record(robot, scene, num_worlds, solvers):
    ex_cfg = W.example_config(robot)
    parts, diverged, dims = [], {}, None
    for s in solvers:
        _, linear, share = SOLVERS[s]
        model = build_model(robot, scene, ex_cfg, num_worlds)
        v = variation(scene, num_worlds, seed=s)
        q = model.joint_q.numpy().reshape(num_worlds, -1)          # the root free joint comes first
        for w in range(num_worlds):
            q[w, :3], q[w, 3:7] = start_pose(robot, scene, v, w)
        model.joint_q.assign(q.ravel())

        body_world, shape_body = model.body_world.numpy(), model.shape_body.numpy()
        mu = model.shape_material_mu.numpy()
        on_robot = shape_body >= 0
        mu[on_robot] *= v["friction"][body_world[shape_body[on_robot]]]
        model.shape_material_mu.assign(mu)
        for name, factor in (("body_mass", v["payload"]), ("body_inertia", v["payload"]),
                             ("body_inv_mass", 1 / v["payload"]), ("body_inv_inertia", 1 / v["payload"])):
            a = getattr(model, name).numpy()
            per_world = a.reshape(num_worlds, -1, *a.shape[1:])
            per_world[:, 0] *= factor.reshape(-1, *[1] * (per_world.ndim - 2))      # body 0 = chassis
            getattr(model, name).assign(a)

        # contact buffers as in time_wheeled.wheeled_scene
        rigid_contact_max = 256 * num_worlds
        model.collide(model.state(), collision_pipeline=newton.CollisionPipeline(
            model, broad_phase="explicit", rigid_contact_max=rigid_contact_max,
            max_triangle_pairs=max(1_000_000, 40_000 * num_worlds)))
        cfg = OmegaConf.load(W.CONF_DIR / "engine/ostrich.yaml")
        cfg.linear.update(linear)
        engine = hydra.utils.instantiate(cfg).create_engine(
            model=model, sim_steps=STEPS, logging_config=LoggingConfig(), differentiable_simulation=False)
        rec = Recorder(engine, num_worlds // share)

        targets = [drive_targets(robot, v, w, model.joint_dof_count // num_worlds) for w in range(num_worlds)]
        control = model.control()
        control.joint_target_pos.assign(np.concatenate([p for p, _ in targets]))
        control.joint_target_vel.assign(np.concatenate([u for _, u in targets]))
        state, nxt = model.state(), model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        for i in range(STEPS):
            rec.step, rec.newton_it, rec.active = i, 0, i % STEP_STRIDE == STEP_STRIDE - 1
            state.clear_forces()
            contacts = model.collide(state)
            if rec.active:
                n = int(contacts.rigid_contact_count.numpy()[0])
                assert n <= rigid_contact_max, f"contact buffer overflow: {n} > {rigid_contact_max}"
            engine.step(state, nxt, control, contacts, DT)
            state, nxt = nxt, state
        dims = engine.dims
        part, bad = rec.stacked(dims.offset_n)
        diverged[s] = bad
        part["solver"] = np.full(len(part["world"]), s)
        for k in VARIED:
            part[f"var_{k}"] = v[k][part["world"]]
        parts.append(part)
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out["regularization"] = np.full(len(out["world"]), float(cfg.linear.regularization))
    meta = dict(N_w=1, N_b=dims.N_b, N_c=dims.N_c, offset_n=dims.offset_n, offset_f=dims.offset_f, robot=robot,
                map=scene, dt=DT, steps=STEPS, solvers=SOLVERS, diverged=diverged, git=W.git_describe())
    out["meta"] = np.array([meta], dtype=object)
    return out


def merge(old, new, solvers):
    """`new` plus the systems in `old` of all other solvers, ordered by solver."""
    meta, meta_old = new["meta"][0], old["meta"][0]
    assert all(meta[k] == meta_old[k] for k in ("N_b", "N_c", "offset_n", "offset_f", "robot", "map", "dt", "steps"))
    meta["diverged"] = {**meta_old["diverged"], **meta["diverged"]}
    keep = ~np.isin(old["solver"], solvers)
    out = {k: np.concatenate([old[k][keep], new[k]]) for k in new if k != "meta"}
    order = np.argsort(out["solver"], kind="stable")
    return {**{k: a[order] for k, a in out.items()}, "meta": new["meta"]}


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--robot", choices=[*W.ROBOTS, "all"], default="all")
    ap.add_argument("--scene", choices=[*SCENES, "all"], default="all")
    ap.add_argument("--worlds", type=int, default=24)
    ap.add_argument("--solvers", type=int, nargs="+", choices=range(len(SOLVERS)), default=[*range(len(SOLVERS))])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", type=pathlib.Path, default=REPO_ROOT / "data/baselines/row_selection")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with wp.ScopedDevice(args.device):
        for robot in W.ROBOTS if args.robot == "all" else [args.robot]:
            for scene in SCENES if args.scene == "all" else [args.scene]:
                t0 = time.time()
                d = record(robot, scene, args.worlds, args.solvers)
                path = args.out_dir / f"{robot}_{scene}.npz"
                if path.exists() and len(args.solvers) < len(SOLVERS):
                    d = merge(dict(np.load(path, allow_pickle=True)), d, args.solvers)
                tmp = path.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, **d)
                tmp.replace(path)
                meta = d["meta"][0]
                n = (d["constr_active_mask"][:, 0, meta["offset_n"]:] > 0).sum(axis=1)
                per_solver = " + ".join(str(int((d["solver"] == s).sum())) for s in range(len(SOLVERS)))
                print(f"{robot:8s} {scene:8s} systems {len(n):5d} ({per_solver})  diverged {sum(meta['diverged'].values()):3d}  contact rows "
                      f"med {np.median(n):.0f} max {n.max()}  worlds {len(set(zip(d['solver'], d['world'])))}  "
                      f"{path.stat().st_size / 1e6:.1f} MB  {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
