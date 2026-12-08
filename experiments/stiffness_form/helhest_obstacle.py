"""Friction models on a real scene: Helhest driving into obstacles.

Headless replica of examples/helhest/obstacle_benchmark.py: Helhest at
6 rad/s wheel velocity (velocity control, k_p 150) driving at four box
obstacles of increasing height (0.10, 0.25, 0.40, 0.65 m), dt 0.03 s, 6 s.
Engine config = examples/conf/engine/ostrich.yaml (NR 16, atol 1e-5, PCR 26,
warm start, fps contact reduction), varied per config below.

Per step: NR iterations, the configured model's own lag-free residual ||F||
after every Newton iteration (-> iterations needed to reach 1e-3 / 1e-4; the
production atol 1e-5 is at the float32 floor, so the iteration count alone
mostly measures the cap), and the chassis pose. Output: printed summary + results/helhest_obstacle.npz.

Run: PYTHONPATH=src python experiments/stiffness_form/helhest_obstacle.py
"""

import dataclasses
import pathlib
import sys
import time

import hydra
import newton
import numpy as np
import warp as wp
from omegaconf import OmegaConf
from ostrich.core.engine import OstrichEngine
from ostrich.core.engine_config import LinearSolverConfig
from ostrich.core.engine_config import NewtonRaphsonConfig
from ostrich.core.logging_config import LoggingConfig
from ostrich.core.model_builder import OstrichModelBuilder

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
from exact_friction import true_residual  # noqa: E402
from examples.helhest.common import create_helhest_model  # noqa: E402

wp.init()

DT = 0.03
STEPS = 200
DRIVE = 6.0


def base_config():
    cfg = OmegaConf.load(ROOT / "examples/conf/engine/ostrich.yaml")
    return hydra.utils.instantiate(cfg)


def build_model():
    b = OstrichModelBuilder()
    b.rigid_gap = 1.0
    create_helhest_model(b, xform=wp.transform((-1.5, 0.0, 0.6), wp.quat_identity()),
                         control_mode="velocity", k_p=150.0, k_d=0.0,
                         friction_left_right=0.5, friction_rear=0.25)
    for x, hz in [(2.0, 0.10), (5.0, 0.25), (8.0, 0.40), (11.0, 0.65)]:
        b.add_shape_box(body=-1, xform=wp.transform((x, 0.0, 0.0), wp.quat_identity()),
                        hx=0.5, hy=1.0, hz=hz,
                        cfg=newton.ModelBuilder.ShapeConfig(mu=0.4, restitution=0.0))
    b.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(ke=1e4, kd=1e3, kf=1e3, mu=0.4, restitution=0.0))
    return b.finalize_replicated(num_worlds=1, gravity=-9.81)


def variant(base, nr=None, linear=None, compliance=None, relaxation=None):
    cfg = base
    if relaxation:
        cfg = dataclasses.replace(cfg, relaxation=dataclasses.replace(cfg.relaxation, **relaxation))
    if nr:
        cfg = dataclasses.replace(cfg, nr=dataclasses.replace(cfg.nr, **nr))
    if linear:
        cfg = dataclasses.replace(cfg, linear=dataclasses.replace(cfg.linear, **linear))
    if compliance:
        cfg = dataclasses.replace(cfg, compliance=dataclasses.replace(cfg.compliance, **compliance))
    return cfg


def run(model, cfg, steps=STEPS):
    engine = OstrichEngine(model=model, sim_steps=steps, config=cfg, logging_config=LoggingConfig())
    s_in, s_out = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s_in)
    ctrl = model.control()
    tgt = np.zeros(model.joint_dof_count, dtype=np.float32)
    tgt[6:9] = DRIVE
    wp.copy(ctrl.joint_target_vel, wp.array(tgt, dtype=wp.float32, device=model.device))
    iters, F, pose, wall, hist = [], [], [], [], []
    cur = []
    orig_check = engine._check_convergence

    def check():
        cur.append(true_residual(engine))
        orig_check()

    engine._check_convergence = check
    for _ in range(steps):
        cur.clear()
        s_in.clear_forces()
        contacts = model.collide(s_in)
        t0 = time.perf_counter()
        engine.step(s_in, s_out, ctrl, contacts, DT)
        wp.synchronize()
        wall.append(time.perf_counter() - t0)
        iters.append(int(engine.data.iter_count.numpy()[0]))
        F.append(true_residual(engine))
        hist.append(list(cur))
        s_in, s_out = s_out, s_in
        pose.append(s_in.body_q.numpy().reshape(-1, 7).copy())
    def to_tol(tol):  # Newton iterations until ||F|| <= tol (cap + 1 if never)
        return np.array([next((i + 1 for i, f in enumerate(h) if f <= tol), len(h) + 1) for h in hist])

    allpose = np.array(pose)
    return dict(iters=np.array(iters), F=np.array(F), pose=allpose[:, 0], allpose=allpose, wall=np.array(wall),
                it3=to_tol(1e-3), it4=to_tol(1e-4))


def main():
    base = base_config()
    nd = dict(contact=0.0)
    gm = dict(solver="gmres")
    configs = {
        "default": base,
        "default nodamp": variant(base, compliance=nd),
        "ac": variant(base, nr=dict(friction_model="ac", contact_linearization="exact"), linear=gm, compliance=nd),
        "fbsoc": variant(base, nr=dict(friction_model="fbsoc"), linear=gm, compliance=nd),
    }
    model = build_model()
    out = {}
    print("iters to ||F||<=1e-3 mean/max, <=1e-4 mean/max (17 = never) | NR iters mean | "
          "final ||F|| median/p90/max | final x, z, max |pitch|")
    for name, cfg in configs.items():
        r = run(model, cfg)
        out[name] = r
        it, F, p = r["iters"], r["F"], r["pose"]
        q = p[:, 3:7]  # xyzw
        pitch = np.degrees(np.arcsin(np.clip(2 * (q[:, 3] * q[:, 1] - q[:, 2] * q[:, 0]), -1, 1)))
        print(f"  {name:15s} to1e-3 {r['it3'].mean():4.1f}/{r['it3'].max():2d} to1e-4 {r['it4'].mean():4.1f}/{r['it4'].max():2d} | "
              f"NR {it.mean():4.1f} | "
              f"F {np.median(F):.1e}/{np.percentile(F, 90):.1e}/{F.max():.1e} | "
              f"x {p[-1, 0]:+.3f} z {p[-1, 2]:.3f} pitch {np.abs(pitch).max():5.1f} | "
              f"{'' if np.isfinite(p).all() else 'NaN'}", flush=True)
    np.savez(HERE / "results/helhest_obstacle.npz",
             **{f"{n}/{k}": v for n, r in out.items() for k, v in r.items()})


if __name__ == "__main__":
    main()
