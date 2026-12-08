"""Compliance vs stiffness Newton formulation on a box on a plane.

Check 1 (linear-solve equivalence): run the default compliance engine and,
inside every Newton iteration, also solve the same assembled system in the
stiffness form. Both must give the same (Δu, Δλ) when the linear solves are
tight; the script reports the worst relative mismatch per phase.

Check 2 (end to end): simulate each scenario with formulation=compliance and
formulation=stiffness at default solver settings and compare the final pose,
velocity, Newton iterations and residual.

Scenarios: settle (box dropped 1 cm), stick (2 N push, below mu m g = 4.9 N),
slide (8 N push, above it), spin (torque about z).

Run: PYTHONPATH=src python experiments/stiffness_form/box_on_plane.py
"""

import dataclasses

import newton
import numpy as np
import warp as wp
import ostrich.core.base_engine as base_engine
from ostrich.core.engine import OstrichEngine
from ostrich.core.engine_config import LinearSolverConfig
from ostrich.core.engine_config import OstrichEngineConfig
from ostrich.core.logging_config import LoggingConfig
from ostrich.core.model_builder import OstrichModelBuilder
from ostrich.optim.stiffness_solver import StiffnessSolver

wp.init()

DT = 0.01
MU = 0.5
MASS = 1.0
SETTLE_STEPS = 50
PUSH_STEPS = 50

SCENARIOS = {
    "settle": None,
    "stick": (2.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "slide": (8.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "spin": (0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
}


@wp.kernel
def _set_force(body_f: wp.array(dtype=wp.spatial_vector), f: wp.spatial_vector):
    body_f[wp.tid()] = f


def build_model():
    b = OstrichModelBuilder()
    b.rigid_gap = 0.01
    b.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=MU))
    I = MASS * (0.2**2 + 0.2**2) / 12.0  # solid 20 cm cube
    body = b.add_body(mass=MASS, inertia=wp.mat33(I, 0.0, 0.0, 0.0, I, 0.0, 0.0, 0.0, I), xform=wp.transform(wp.vec3(0.0, 0.0, 0.11), wp.quat_identity()))
    b.add_shape_box(body=body, hx=0.1, hy=0.1, hz=0.1,
                    cfg=newton.ModelBuilder.ShapeConfig(mu=MU, density=0.0))
    return b.finalize_replicated(num_worlds=1, gravity=-9.81)


def run(model, config, force, on_step=None):
    engine = OstrichEngine(model=model, sim_steps=SETTLE_STEPS + PUSH_STEPS,
                           config=config, logging_config=LoggingConfig())
    s_in, s_out = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s_in)
    ctrl = model.control()
    iters, res = [], []
    n_steps = SETTLE_STEPS + (PUSH_STEPS if force is not None else 0)
    for k in range(n_steps):
        if force is not None and k >= SETTLE_STEPS:
            wp.launch(_set_force, dim=model.body_count,
                      inputs=[s_in.body_f, wp.spatial_vector(*force)])
        contacts = model.collide(s_in)
        if on_step:
            on_step(engine)
        engine.step(s_in, s_out, ctrl, contacts, DT)
        iters.append(int(engine.data.iter_count.numpy()[0]))
        res.append(float(np.sqrt(engine.data.res_norm_sq.numpy()[0])))
        s_in, s_out = s_out, s_in
    q = s_in.body_q.numpy().reshape(-1, 7)[0]
    qd = s_in.body_qd.numpy().reshape(-1, 6)[0]
    return q, qd, np.array(iters), np.array(res)


# -----------------------------------------------------------------------------
# Check 1: same assembled system, both solves
# -----------------------------------------------------------------------------


def check_linear_equivalence(model, force, tight):
    cfg = OstrichEngineConfig(linear=tight)
    mismatches = []
    holder = {}
    orig = base_engine.compute_dbody_qd_from_dbody_lambda

    def hooked(ostrich_model, data, config, dims):
        orig(ostrich_model, data, config, dims)
        du_c = data.dbody_vel.numpy().copy()
        dl_c = data._dconstr_force.numpy().copy()
        holder["solver"].solve()
        du_s = data.dbody_vel.numpy().copy()
        dl_s = data._dconstr_force.numpy().copy()
        # restore the compliance result so the run itself is unchanged
        data.dbody_vel.assign(du_c)
        data._dconstr_force.assign(dl_c)
        eu = np.abs(du_s - du_c).max() / max(np.abs(du_c).max(), 1e-9)
        el = np.abs(dl_s - dl_c).max() / max(np.abs(dl_c).max(), 1e-9)
        mismatches.append((eu, el))

    def attach(engine):
        if "solver" not in holder:
            holder["solver"] = StiffnessSolver(engine, engine.config.linear.regularization)

    base_engine.compute_dbody_qd_from_dbody_lambda = hooked
    try:
        run(model, cfg, force, on_step=attach)
    finally:
        base_engine.compute_dbody_qd_from_dbody_lambda = orig
    m = np.array(mismatches)
    return m[:, 0].max(), m[:, 1].max(), np.median(m[:, 0]), np.median(m[:, 1])


def main():
    model = build_model()
    tight = LinearSolverConfig(max_iters=64, tol=0.0, atol=0.0)

    print("Check 1: per-Newton-iteration (Δu, Δλ) relative mismatch, tight linear solves")
    print(f"  {'scenario':8s} {'max Δu':>10s} {'max Δλ':>10s} {'med Δu':>10s} {'med Δλ':>10s}")
    for name, force in SCENARIOS.items():
        mu_, ml_, du_, dl_ = check_linear_equivalence(model, force, tight)
        print(f"  {name:8s} {mu_:10.2e} {ml_:10.2e} {du_:10.2e} {dl_:10.2e}")

    print("\nCheck 2: end to end, default solver settings")
    for name, force in SCENARIOS.items():
        out = {}
        for form in ("compliance", "stiffness"):
            lin = dataclasses.replace(LinearSolverConfig(), formulation=form)
            out[form] = run(model, OstrichEngineConfig(linear=lin), force)
        (qc, vc, ic, rc), (qs, vs, is_, rs) = out["compliance"], out["stiffness"]
        print(f"  {name}:")
        for form, (q, v, it, r) in out.items():
            print(f"    {form:10s} pos=({q[0]:+.4f},{q[1]:+.4f},{q[2]:+.4f}) "
                  f"v=({v[0]:+.3f},{v[1]:+.3f},{v[2]:+.3f}) w_z={v[5]:+.3f} "
                  f"NR iters mean={it.mean():.1f} max={it.max()} "
                  f"|res| median={np.median(r):.2e} max={r.max():.2e}")
        print(f"    |Δpos|={np.abs(qs[:3] - qc[:3]).max():.2e}  |Δvel|={np.abs(vs - vc).max():.2e}")


if __name__ == "__main__":
    main()
