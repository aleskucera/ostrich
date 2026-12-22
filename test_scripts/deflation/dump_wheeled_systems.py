"""Dump the linear systems the engine's PCR solves for three wheeled robots on three maps.

Robots: helhest, taros6 (TAROS 6x6), jackal (Clearpath Jackal), built and driven as in
their examples (examples/{helhest,taros_6,jackal}): model builder, control gains, friction,
rigid_gap, and the keyboard command for "drive forward" (i) with the example's ramp.
Maps:
    flat      ground plane
    surface   ground plane + the surface.obj mesh terrain (as dump_linear_systems.py)
    stairs    flat start, then 3 low steps (rise ~0.25 x wheel radius, as the examples'
              own staircases) ending in a long platform; the front wheels reach the
              first riser at about 0.5-0.7 s

All robots use the same engine config (examples/conf/engine/ostrich.yaml, unchanged) and
the same step size (--dt, default 0.02 s). The engine is stepped eagerly (no CUDA graph),
so its NR loop is the Python while-loop twin of the captured capture_while loop, and
every PCR call is intercepted by SystemCapture (dump_linear_systems.py) and stored in
the same matrix-free format, plus the engine's PCR outcome and per-step trajectory.

Run (from the repo root, on cuda:0):
    PYTHONPATH=. .venv/bin/python test_scripts/deflation/dump_wheeled_systems.py
    ... --robot jackal --map stairs --duration 2.0
fbsoc friction + GMRES (branch feat/stiffness-form, its src exported with git archive):
    PYTHONPATH=<export>/src:. .venv/bin/python test_scripts/deflation/dump_wheeled_systems.py --fbsoc
Output: data/baselines/wheeled/{robot}_{map}.npz
"""

import argparse
import pathlib
import subprocess
import sys

import numpy as np
import warp as wp

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import hydra  # noqa: E402
import newton  # noqa: E402
import openmesh  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
import ostrich  # noqa: E402
from ostrich import LoggingConfig  # noqa: E402
from ostrich.core.model_builder import OstrichModelBuilder  # noqa: E402

from examples.helhest.common import HelhestConfig, create_helhest_model  # noqa: E402
from examples.jackal.common import JackalConfig, create_jackal_model, wheel_speeds  # noqa: E402
from examples.jackal import control as jackal_control  # noqa: E402
from examples.taros_6.common import Taros6Config, create_taros6_model, wheel_commands  # noqa: E402
from examples.taros_6 import control as taros_control  # noqa: E402
from test_scripts.dump_linear_systems import SystemCapture  # noqa: E402

CONF_DIR = REPO_ROOT / "examples/conf"
START_XY = (-1.5, 0.0)  # surface map start, as dump_linear_systems.py; flat/stairs start at 0

# Per robot: example config name, rest height of the body frame on z = 0, x of the front
# and rear wheel centres in the body frame, footprint half-extents (for the surface spawn),
# and the stairs (rise, tread, x of the first riser, platform length, half-width).
ROBOTS = {
    "helhest": dict(
        conf="helhest", rest_z=HelhestConfig.WHEEL_RADIUS + 0.01, radius=HelhestConfig.WHEEL_RADIUS,
        wheel_x=(float(HelhestConfig.LEFT_WHEEL_POS[0]), float(HelhestConfig.REAR_WHEEL_POS[0])),
        footprint=((-1.1, 0.4), (-0.5, 0.5)),
        stairs=dict(rise=0.08, tread=0.6, x0=1.5, platform=3.0, hy=2.0),
    ),
    "taros6": dict(
        conf="taros-6", rest_z=Taros6Config.WHEEL_RADIUS, radius=Taros6Config.WHEEL_RADIUS,
        wheel_x=(Taros6Config.AXLE_SPACING, -Taros6Config.AXLE_SPACING),
        footprint=((-1.5, 1.5), (-0.9, 0.9)),
        stairs=dict(rise=0.08, tread=0.6, x0=1.7, platform=3.0, hy=2.0),
    ),
    "jackal": dict(
        conf="jackal", rest_z=JackalConfig.REST_HEIGHT, radius=JackalConfig.WHEEL_RADIUS,
        wheel_x=(JackalConfig.WHEELBASE / 2, -JackalConfig.WHEELBASE / 2),
        footprint=((-0.25, 0.25), (-0.25, 0.25)),
        stairs=dict(rise=0.03, tread=0.3, x0=0.6, platform=1.5, hy=1.0),
    ),
}
MAPS = ("flat", "surface", "stairs")


def example_config(robot):
    """The example's composed Hydra config (control gains, friction)."""
    with hydra.initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        return hydra.compose(config_name=ROBOTS[robot]["conf"])


def engine_config(args):
    """examples/conf/engine/ostrich.yaml, for every robot; with --deflation-jacobi the
    linear solver is DPCR on the joint/control rows + --deflation-strength-rows rows, or
    with --rho-pivoted DPCR with rho-pivoted Cholesky (up to --max-pivots rows, --rho-tau)."""
    cfg = OmegaConf.load(CONF_DIR / "engine/ostrich.yaml")
    if args.deflation_jacobi is not None:
        cfg.linear.deflation_jacobi = args.deflation_jacobi
        if args.rho_pivoted:
            cfg.linear.deflation = "rho_pivoted"
            cfg.linear.deflation_max_pivots = args.max_pivots
            cfg.linear.deflation_rho_tau = args.rho_tau
        else:
            cfg.linear.deflation = "joint_control"
            cfg.linear.deflation_strength_rows = args.deflation_strength_rows
            cfg.linear.deflation_row_score = args.row_score
    if args.cholesky:
        cfg.linear.solver = "cholesky"
        cfg.linear.cholesky_refine_steps = args.cholesky_refine
        cfg.linear.cholesky_precision = args.cholesky_precision
    if args.fbsoc:  # needs the ostrich of feat/stiffness-form first on PYTHONPATH
        cfg.nr.friction_model = "fbsoc"
        cfg.linear.solver = "gmres"
    return cfg


def ground_cfg(robot, friction):
    """The ground ShapeConfig of the robot's example build_model."""
    if robot == "helhest":
        return newton.ModelBuilder.ShapeConfig(mu=0.3, ke=4e4, kd=4e3, kf=1e3)
    if robot == "taros6":
        return newton.ModelBuilder.ShapeConfig(mu=0.3)
    return newton.ModelBuilder.ShapeConfig(mu=friction)


def surface_mesh():
    sm = openmesh.read_trimesh(str(REPO_ROOT / "examples/assets/surface.obj"))
    idx = np.array(sm.face_vertex_indices(), dtype=np.int32).flatten()
    pts = np.array(sm.points()) * np.array([6.0, 6.0, 4.0]) + np.array([0.0, 0.0, 0.05])
    return pts, idx


def surface_spawn_z(robot, pts, xy=START_XY, yaw=0.0):
    """Highest mesh vertex under the footprint at pose (xy, yaw), plus the rest height and 2 cm."""
    (x0, x1), (y0, y1) = ROBOTS[robot]["footprint"]
    dx, dy = pts[:, 0] - xy[0], pts[:, 1] - xy[1]
    bx, by = np.cos(yaw) * dx + np.sin(yaw) * dy, -np.sin(yaw) * dx + np.cos(yaw) * dy   # body frame
    sel = (bx >= x0) & (bx <= x1) & (by >= y0) & (by <= y1)
    return float(pts[sel, 2].max()) + ROBOTS[robot]["rest_z"] + 0.02


def add_stairs(builder, cfg, rise, tread, x0, platform, hy):
    """3 steps of height rise, 2 rise, 3 rise; the last one is `platform` long."""
    for i in range(3):
        depth = platform if i == 2 else tread
        h = (i + 1) * rise
        builder.add_shape_box(
            -1, wp.transform(wp.vec3(x0 + i * tread + depth / 2, 0.0, h / 2), wp.quat_identity()),
            hx=depth / 2, hy=hy, hz=h / 2, cfg=cfg,
        )


def build_model(robot, map_name, ex_cfg, num_worlds=1):
    friction = float(ex_cfg.friction_coeff)
    k_p, k_d = float(ex_cfg.control.k_p), float(ex_cfg.control.k_d)
    builder = OstrichModelBuilder()
    builder.rigid_gap = {"helhest": 1.0, "taros6": 0.2, "jackal": 0.05}[robot]
    gcfg = ground_cfg(robot, friction)
    builder.add_ground_plane(cfg=gcfg)

    global_builder = None
    start = (0.0, 0.0, ROBOTS[robot]["rest_z"])
    if map_name == "surface":
        pts, idx = surface_mesh()
        global_builder = newton.ModelBuilder()
        global_builder.add_shape_mesh(body=-1, mesh=newton.Mesh(pts, idx), cfg=gcfg)
        start = (*START_XY, surface_spawn_z(robot, pts))
    elif map_name == "stairs":
        add_stairs(builder, gcfg, **ROBOTS[robot]["stairs"])

    xform = wp.transform(start, wp.quat_identity())
    if robot == "helhest":
        create_helhest_model(builder, xform=xform, control_mode="velocity", k_p=k_p, k_d=k_d,
                             friction_left_right=friction, friction_rear=friction * 0.5)
    elif robot == "taros6":
        create_taros6_model(builder, xform=xform, k_p=k_p, k_d=k_d, friction=friction)
    else:
        create_jackal_model(builder, xform=xform, k_p=k_p, k_d=k_d, friction=friction)

    model = builder.finalize_replicated(num_worlds=num_worlds, gravity=-9.81, global_builder=global_builder)
    return model, start


class Driver:
    """Per-step joint targets for driving straight ahead, as the example's 'i' key."""

    def __init__(self, robot, num_dofs, dt):
        self.robot, self.n, self.dt = robot, num_dofs, dt
        self.steer = np.zeros(6)
        self.speeds = np.zeros(6)
        self.twist = np.zeros(2)

    def targets(self):
        pos, vel = np.zeros(self.n, np.float32), np.zeros(self.n, np.float32)
        if self.robot == "helhest":
            vel[6:9] = 7.0  # examples/helhest/control.py: base_speed, rear = mean of left/right
        elif self.robot == "taros6":
            tc = taros_control
            angles, speeds = wheel_commands(tc.DRIVE_SPEED, 0.0, 0.0)
            if np.abs(angles - self.steer).max() > tc.REALIGN_ANGLE:
                speeds = np.zeros(6)
            self.steer = tc.step_towards(self.steer, angles, tc.MAX_STEER_RATE * self.dt)
            self.speeds = tc.step_towards(self.speeds, speeds, tc.MAX_WHEEL_ACCEL * self.dt)
            pos[6::2], vel[7::2] = self.steer, self.speeds
        else:
            jc = jackal_control
            max_step = np.array([jc.MAX_ACCEL, jc.MAX_YAW_ACCEL]) * self.dt
            self.twist += np.clip(np.array([jc.DRIVE_SPEED, 0.0]) - self.twist, -max_step, max_step)
            vel[6:] = wheel_speeds(*self.twist)
        return pos, vel


class WheeledCapture(SystemCapture):
    """SystemCapture plus the engine's PCR outcome and the Jacobi diagonal it used."""

    def _wrapped_solve(self, A, b, x, preconditioner, iters, tol, atol, log=False):
        n_before = len(self.records)
        ret = super()._wrapped_solve(A, b, x, preconditioner, iters, tol, atol, log=log)
        if len(self.records) > n_before:
            s = self.engine.cr_solver
            rec = self.records[-1]
            rec["pcr_iters"] = int(s.iter_count.numpy()[0])
            rec["pcr_r_sq"] = s.r_sq.numpy()
            # DPCR's stopping test is relative to |b|^2 (b_ref_sq), not to |P b|^2 (b_sq)
            rec["pcr_b_sq"] = (s.b_sq if self.engine.deflation is None else s.b_ref_sq).numpy()
            rec["P_inv_diag"] = preconditioner._P_inv_diag.numpy()
            if self.engine.deflation is not None:
                dfl = self.engine.deflation
                rec["deflation_rows"] = dfl.rows.numpy()  # S: joint/control rows, then the strength rows / pivots
                # 1 if the factor with the strength rows failed and S fell back to the
                # joint/control rows (hotfix of to_do.md item 4); with one world this is per system
                rec["strength_fallback"] = int(dfl.any_failure.numpy()[0]) if dfl.strength_rows > 0 else 0
                rec["factor_failure"] = dfl.factor_failure.numpy()  # of the factor finally used
            if getattr(self.engine, "direct", None) is not None:  # linear.solver = "cholesky"
                rec["factor_failure"] = self.engine.direct.factor_failure.numpy()
        return ret

    def stacked(self):
        out = super().stacked()
        keys = ["pcr_r_sq", "pcr_b_sq", "P_inv_diag"]
        if "deflation_rows" in self.records[0]:
            keys += ["deflation_rows", "factor_failure"]
            out["strength_fallback"] = np.array([r["strength_fallback"] for r in self.records])
        elif "factor_failure" in self.records[0]:
            keys += ["factor_failure"]
        for k in keys:
            out[k] = np.stack([r[k] for r in self.records])
        out["pcr_iters"] = np.array([r["pcr_iters"] for r in self.records])
        return out


class FbsocCapture:
    """Snapshot of every fbsoc GMRES solve (engine.fbsoc.solve, feat/stiffness-form).

    A is non-symmetric: on non-contact rows (A x)_c = J_c M⁻¹ Jᵀ x + (C_c + reg) x_c, on the
    three rows (n, t1, t2) of contact k: G3[k] (J M⁻¹ Jᵀ x)_rows + E3[k] x_rows / dt + reg x_c
    (optim/fbsoc.py: schur_row). Stored with the same keys as WheeledCapture; pcr_* hold the
    GMRES outcome (iterations, |r|² estimate, |b|²) and P_inv_diag its right Jacobi diagonal."""

    def __init__(self, engine, max_systems: int):
        self.engine = engine
        self.max_systems = max_systems
        self.records = []
        self.step = 0
        self.iter_in_step = 0
        self._orig_solve = engine.fbsoc.solve
        engine.fbsoc.solve = self._wrapped_solve

    def _wrapped_solve(self):
        self._orig_solve()  # builds data.rhs and the preconditioner, then solves
        self.iter_in_step += 1
        if len(self.records) >= self.max_systems:
            return
        e, fb = self.engine, self.engine.fbsoc
        d = e.data
        C = d.C_values.full.numpy()
        b = d.rhs.numpy()
        info = fb.gmres.info.numpy()  # [done, columns used, tolerance, |r| estimate]
        self.records.append({
            "J_values": d.J_values.full.numpy(),
            "constr_body_idx": d.constr_body_idx.full.numpy(),
            "constr_active_mask": d.constr_active_mask.full.numpy(),
            "C_values": C,
            "body_inv_mass": e.ostrich_model.body_inv_mass.numpy(),
            "world_inv_inertia": d.world_inv_inertia.numpy(),
            "b": b,
            "x_engine": d.dconstr_force.full.numpy(),
            "G3": fb.G3.numpy(),
            "E3": fb.E3.numpy(),
            "regularization": float(e.config.linear.regularization),
            "c_all_zero": bool(np.all(C == 0.0)),
            "step_idx": int(self.step),
            "iter_in_step": int(self.iter_in_step - 1),
            "pcr_iters": int(info[1]),
            "pcr_r_sq": np.array([info[3] ** 2]),
            "pcr_b_sq": np.array([float(np.sum(b.astype(np.float64) ** 2))]),
            "P_inv_diag": fb._P_inv.numpy(),
        })

    def stacked(self):
        arr = ["J_values", "constr_body_idx", "constr_active_mask", "C_values", "body_inv_mass",
               "world_inv_inertia", "b", "x_engine", "G3", "E3", "pcr_r_sq", "pcr_b_sq", "P_inv_diag"]
        out = {k: np.stack([r[k] for r in self.records]) for k in arr}
        for k in ["regularization", "c_all_zero", "step_idx", "iter_in_step", "pcr_iters"]:
            out[k] = np.array([r[k] for r in self.records])
        return out


def git_describe():
    def run(*a):
        return subprocess.run(["git", "-C", str(REPO_ROOT), *a], capture_output=True, text=True).stdout.strip()
    return run("rev-parse", "--short", "HEAD") + (" (dirty)" if run("status", "--porcelain", "--", "src") else "")


def run_one(robot, map_name, args):
    ex_cfg = example_config(robot)
    eng_yaml = engine_config(args)
    steps = int(round(args.duration / args.dt))

    model, start = build_model(robot, map_name, ex_cfg)
    if args.fbsoc:
        # fbsoc has no guard for a contact between two static shapes (k_n = 0 -> ρ = ∞ -> NaN);
        # the surface map's mesh rim touches the ground plane. Such contacts carry no physics
        # (J = 0 rows), so drop the static-static pairs from the explicit broad phase.
        body, pairs = model.shape_body.numpy(), model.shape_contact_pairs.numpy()
        keep = (body[pairs[:, 0]] >= 0) | (body[pairs[:, 1]] >= 0)
        model.shape_contact_pairs = wp.array(pairs[keep], dtype=wp.vec2i, device=model.device)
        model.shape_contact_pair_count = int(keep.sum())
    eng_cfg = hydra.utils.instantiate(eng_yaml)
    engine = eng_cfg.create_engine(model=model, sim_steps=steps, logging_config=LoggingConfig(),
                                   differentiable_simulation=False)

    state, next_state = model.state(), model.state()
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    driver = Driver(robot, control.joint_target_vel.shape[0], args.dt)
    capture = FbsocCapture if args.fbsoc else WheeledCapture
    cap = capture(engine, max_systems=args.max_systems or sys.maxsize)

    body_q, body_qd, nr_iters, contacts_n, res_sq = [], [], [], [], []
    for s in range(steps):
        cap.step, cap.iter_in_step = s, 0
        state.clear_forces()
        contacts = model.collide(state)
        pos, vel = driver.targets()
        control.joint_target_pos.assign(pos)
        control.joint_target_vel.assign(vel)
        engine.step(state, next_state, control, contacts, args.dt)
        state, next_state = next_state, state
        body_q.append(state.body_q.numpy().copy())
        body_qd.append(state.body_qd.numpy().copy())
        nr_iters.append(int(engine.data.iter_count.numpy()[0]))
        contacts_n.append(engine.ostrich_contacts.contact_count.numpy().copy())
        res_sq.append(engine.data.res_norm_sq.numpy().copy())

    data = cap.stacked()
    data.update(
        body_q=np.stack(body_q), body_qd=np.stack(body_qd), nr_iters=np.array(nr_iters),
        contact_count=np.stack(contacts_n), res_norm_sq=np.stack(res_sq),
    )
    d = engine.dims
    meta = dict(
        N_w=d.N_w, N_b=d.N_b, N_c=d.N_c, N_j=d.N_j, N_ctrl=d.N_ctrl, N_n=d.N_n, N_f=d.N_f,
        offset_j=d.offset_j, offset_ctrl=d.offset_ctrl, offset_n=d.offset_n, offset_f=d.offset_f,
        robot=robot, map=map_name, dt=args.dt, steps=steps, start=start,
        wheel_x=ROBOTS[robot]["wheel_x"], wheel_radius=ROBOTS[robot]["radius"],
        stairs=ROBOTS[robot]["stairs"] if map_name == "stairs" else None,
        friction=float(ex_cfg.friction_coeff), k_p=float(ex_cfg.control.k_p), k_d=float(ex_cfg.control.k_d),
        pcr_cap=int(eng_cfg.linear.max_iters), engine_config=OmegaConf.to_yaml(eng_yaml), git=git_describe(),
        max_pivots=args.max_pivots if args.rho_pivoted else 0,
        ostrich_src=str(pathlib.Path(ostrich.__file__).parent),
    )
    data["meta"] = np.array([meta], dtype=object)

    out = REPO_ROOT / args.out_dir / f"{robot}_{map_name}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **data)
    summarize(data, meta, out)


def summarize(data, meta, out):
    """One line of statistics, plus the stairs check from the chassis pose (body 0)."""
    q = data["body_q"][:, 0, :]  # (steps, 7): chassis of world 0
    t = (np.arange(len(q)) + 1) * meta["dt"]
    its = data["pcr_iters"]
    print(f"{meta['robot']:8s} {meta['map']:8s} systems {len(its):5d} (C=0: {int(data['c_all_zero'].sum())})  "
          f"NR/step med {np.median(data['nr_iters']):.0f} max {data['nr_iters'].max()}  "
          f"PCR med {np.median(its):.0f}, at cap {np.mean(its >= meta["pcr_cap"]):.0%}  "
          f"contacts max {data['contact_count'].max()}  dx {q[-1, 0] - q[0, 0]:.2f} m  "
          f"dz {q[-1, 2] - meta['start'][2]:+.3f} m  nan {not np.isfinite(q).all()}  -> {out.name}")
    rel = np.sqrt(data["pcr_r_sq"][:, 0] / np.maximum(data["pcr_b_sq"][:, 0], 1e-30))
    extra = (f"  strength fallbacks {int(data['strength_fallback'].sum())}"
             f"  factor failures {int(data['factor_failure'].any(axis=-1).sum())}") if "strength_fallback" in data else ""
    if "factor_failure" in data and "strength_fallback" not in data:
        extra = f"  Cholesky factor failures {int(data['factor_failure'].any(axis=-1).sum())}"
    if "deflation_rows" in data and meta["max_pivots"]:
        n_piv = (data["deflation_rows"][:, 0, meta["offset_n"]:] >= 0).sum(axis=1)
        extra += (f"  pivots med {np.median(n_piv):.0f} max {n_piv.max()} "
                  f"(budget {meta['max_pivots']}, full {np.mean(n_piv >= meta['max_pivots']):.0%})")
    print(f"         PCR rel. residual med {np.median(rel):.1e} p90 {np.percentile(rel, 90):.1e}{extra}")
    if meta["stairs"]:
        # chassis yaw stays ~0 when driving straight, so wheel x = chassis x + body-frame offset
        front, rear = q[:, 0] + meta["wheel_x"][0], q[:, 0] + meta["wheel_x"][1]
        edge = meta["stairs"]["x0"] - meta["wheel_radius"]  # wheel centre x where its tyre touches the riser
        hit = t[np.argmax(front >= edge)] if (front >= edge).any() else None
        rear_up = t[np.argmax(rear >= meta["stairs"]["x0"])] if (rear >= meta["stairs"]["x0"]).any() else None
        print(f"         stairs: front wheel at riser t = {hit} s, rear wheel on step 1 t = {rear_up} s, "
              f"final rear wheel x - riser {rear[-1] - meta['stairs']['x0']:+.2f} m")


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--robot", choices=[*ROBOTS, "all"], default="all")
    ap.add_argument("--map", choices=[*MAPS, "all"], default="all")
    ap.add_argument("--duration", type=float, default=2.0)
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--max-systems", type=int, default=0, help="0 = no cap")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", default="data/baselines/wheeled")
    ap.add_argument("--deflation-jacobi", choices=["schur", "full"], default=None,
                    help="use DPCR (Z = joint/control rows + strength rows) with Jacobi on "
                         "diag(A_F) (schur) or diag(A) (full); default: plain Jacobi PCR")
    ap.add_argument("--deflation-strength-rows", type=int, default=8)
    ap.add_argument("--row-score", choices=["strength", "rho", "kaporin"], default="strength",
                    help="with --deflation-jacobi: score of the top-k rows (strength of connection or raw rho)")
    ap.add_argument("--rho-pivoted", action="store_true",
                    help="with --deflation-jacobi: DPCR with rho-pivoted Cholesky instead of strength rows")
    ap.add_argument("--max-pivots", type=int, default=16)
    ap.add_argument("--rho-tau", type=float, default=1e2)
    ap.add_argument("--cholesky", action="store_true",
                    help="linear.solver=cholesky: direct Cholesky of the active rows + 1 refinement step; "
                         "pcr_r_sq is then the residual before the refinement step")
    ap.add_argument("--cholesky-refine", type=int, default=1)
    ap.add_argument("--cholesky-precision", choices=["float32", "float64"], default="float64")
    ap.add_argument("--fbsoc", action="store_true",
                    help="nr.friction_model=fbsoc + linear.solver=gmres (run with the feat/stiffness-form "
                         "src first on PYTHONPATH); pcr_* then hold the GMRES outcome")
    args = ap.parse_args()

    robots = list(ROBOTS) if args.robot == "all" else [args.robot]
    maps = list(MAPS) if args.map == "all" else [args.map]
    with wp.ScopedDevice(args.device):
        for robot in robots:
            for map_name in maps:
                run_one(robot, map_name, args)


if __name__ == "__main__":
    main()
