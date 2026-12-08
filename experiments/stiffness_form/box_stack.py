"""Compliance vs stiffness Newton formulation on a stack of boxes.

Four 20 cm boxes stacked on a plane, dropped from a 1 mm gap per level and
simulated for 2 s. Two mass profiles:
  uniform -- 1 kg each
  heavy   -- 1, 10, 100, 1000 kg bottom to top (mass ratio 1000:1, the
             ill-conditioned case of Macklin et al. 2019, Fig. 14)

For each formulation the inner PCR solve is capped at a fixed iteration count
(tol = 0, so every Newton iteration runs exactly that many) and we record:
  z err   -- max over time and bodies of |z - z_rest| (mm); z_rest is the
             analytic resting height, so this captures sag/penetration/drift
  final   -- the same error at the last step (mm)
  NR      -- mean Newton iterations per step
  |res|   -- median Newton residual norm at the end of each step

With an exact linear solve both formulations take the same Newton step, so
differences come only from how a truncated PCR solve errs in each.

Run: PYTHONPATH=src python experiments/stiffness_form/box_stack.py
"""

import dataclasses

import newton
import numpy as np
import warp as wp
from ostrich.core.engine import OstrichEngine
from ostrich.core.engine_config import LinearSolverConfig
from ostrich.core.engine_config import OstrichEngineConfig
from ostrich.core.logging_config import LoggingConfig
from ostrich.core.model_builder import OstrichModelBuilder

wp.init()

DT = 0.01
STEPS = 200
HX = 0.1
GAP = 1e-3
MU = 0.5
PROFILES = {
    "uniform": [1.0, 1.0, 1.0, 1.0],
    "heavy": [1.0, 10.0, 100.0, 1000.0],
}
PCR_ITERS = [1, 2, 4, 8, 16, 64]


def build_model(masses):
    b = OstrichModelBuilder()
    b.rigid_gap = 0.01
    b.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=MU))
    for i, m in enumerate(masses):
        I = m * (2 * HX) ** 2 * 2 / 12.0
        z = HX * (2 * i + 1) + GAP * (i + 1)
        body = b.add_body(
            mass=m,
            inertia=wp.mat33(I, 0.0, 0.0, 0.0, I, 0.0, 0.0, 0.0, I),
            xform=wp.transform(wp.vec3(0.0, 0.0, z), wp.quat_identity()),
        )
        b.add_shape_box(body=body, hx=HX, hy=HX, hz=HX,
                        cfg=newton.ModelBuilder.ShapeConfig(mu=MU, density=0.0))
    return b.finalize_replicated(num_worlds=1, gravity=-9.81)


def run(model, config):
    engine = OstrichEngine(model=model, sim_steps=STEPS, config=config,
                           logging_config=LoggingConfig())
    s_in, s_out = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s_in)
    ctrl = model.control()
    n = model.body_count
    z_rest = HX * (2 * np.arange(n) + 1)
    zerr, iters, res = [], [], []
    for _ in range(STEPS):
        contacts = model.collide(s_in)
        engine.step(s_in, s_out, ctrl, contacts, DT)
        s_in, s_out = s_out, s_in
        q = s_in.body_q.numpy().reshape(-1, 7)
        zerr.append(np.abs(q[:, 2] - z_rest).max())
        iters.append(int(engine.data.iter_count.numpy()[0]))
        res.append(float(np.sqrt(engine.data.res_norm_sq.numpy()[0])))
    q = s_in.body_q.numpy().reshape(-1, 7)
    xy = np.abs(q[:, :2]).max()
    zerr = np.array(zerr)
    # ignore the first 0.1 s (the 1 mm drop itself) in the max
    return dict(zmax=zerr[10:].max() * 1e3, zfinal=zerr[-1] * 1e3, xy=xy * 1e3,
                nr=np.mean(iters), res=np.median(res), finite=bool(np.isfinite(q).all()))


def main():
    for name, masses in PROFILES.items():
        model = build_model(masses)
        print(f"\n{name} stack, masses {masses} (bottom to top), {STEPS} steps at dt={DT}")
        print(f"  {'PCR':>4s} | {'formulation':11s} | {'z err max':>9s} {'final':>8s} "
              f"{'xy drift':>8s} {'NR':>5s} {'|res|':>9s}")
        for k in PCR_ITERS:
            for form in ("compliance", "stiffness"):
                lin = dataclasses.replace(LinearSolverConfig(), formulation=form,
                                          max_iters=k, tol=0.0, atol=0.0)
                r = run(model, OstrichEngineConfig(linear=lin))
                bad = "" if r["finite"] else "  NaN"
                print(f"  {k:4d} | {form:11s} | {r['zmax']:7.3f}mm {r['zfinal']:6.3f}mm "
                      f"{r['xy']:6.3f}mm {r['nr']:5.1f} {r['res']:9.2e}{bad}")


if __name__ == "__main__":
    main()
