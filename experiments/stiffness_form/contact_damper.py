"""Contact damper on vs off, full engine.

The contact rows' Newton matrix gets a damper compliance.contact on its
diagonal that is not in the residual (default 1e-6). On the heavy stack it
stalls Newton at the iteration cap; with 0 it converges in ~7 iterations.

A per-row damper scaled by the row's effective mass (kappa * dt^2 J M^-1 J^T)
was tried and was worse on the heavy stack (kappa 1e-2: 1.5 mm error vs
0.42 mm default vs 0.001 mm with no damper): it grows on the light bottom
box's contacts, which carry the whole load. Removed; results in the
commit message.

Default engine settings otherwise (compliance form, PCR 16, NR 16).

Scenes:
  stack uniform / heavy -- box_stack.py (4 boxes, 2 s)
  box stick / slide     -- box_on_plane.py (1 kg, 2 N / 8 N push)
  box drop              -- 1 kg box dropped from 1 m: the case the config
                           comment says a large damper broke (rebound)

Run: PYTHONPATH=src python experiments/stiffness_form/contact_damper.py
"""

import dataclasses
import pathlib
import sys

import newton
import numpy as np
import warp as wp
from ostrich.core.engine import OstrichEngine
from ostrich.core.engine_config import ComplianceConfig
from ostrich.core.engine_config import OstrichEngineConfig
from ostrich.core.logging_config import LoggingConfig
from ostrich.core.model_builder import OstrichModelBuilder

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import box_on_plane  # noqa: E402
import box_stack  # noqa: E402

wp.init()

DT = 0.01
DAMPERS = {
    "abs 1e-6 (default)": dict(contact=1e-6),
    "none": dict(contact=0.0),
}


def config(d):
    return OstrichEngineConfig(compliance=dataclasses.replace(ComplianceConfig(), **d))


def drop_model():
    b = OstrichModelBuilder()
    b.rigid_gap = 0.01
    b.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
    I = (0.2**2 + 0.2**2) / 12.0
    body = b.add_body(mass=1.0, inertia=wp.mat33(I, 0.0, 0.0, 0.0, I, 0.0, 0.0, 0.0, I),
                      xform=wp.transform(wp.vec3(0.0, 0.0, 1.1), wp.quat_identity()))
    b.add_shape_box(body=body, hx=0.1, hy=0.1, hz=0.1,
                    cfg=newton.ModelBuilder.ShapeConfig(mu=0.5, density=0.0))
    return b.finalize_replicated(num_worlds=1, gravity=-9.81)


def run_drop(model, cfg, steps=150):
    engine = OstrichEngine(model=model, sim_steps=steps, config=cfg, logging_config=LoggingConfig())
    s_in, s_out = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s_in)
    ctrl = model.control()
    zs, vz, iters, res = [], [], [], []
    for _ in range(steps):
        contacts = model.collide(s_in)
        engine.step(s_in, s_out, ctrl, contacts, DT)
        s_in, s_out = s_out, s_in
        q = s_in.body_q.numpy().reshape(-1, 7)[0]
        v = s_in.body_qd.numpy().reshape(-1, 6)[0]
        zs.append(q[2])
        vz.append(v[2])
        iters.append(int(engine.data.iter_count.numpy()[0]))
        res.append(float(np.sqrt(engine.data.res_norm_sq.numpy()[0])))
    zs, vz = np.array(zs), np.array(vz)
    return dict(pen=(0.1 - zs.min()) * 1e3, rebound=vz.max(), zfinal=zs[-1],
                nr=np.mean(iters), res=np.median(res), resmax=np.max(res))


def main():
    print("Stacks: z err max / final (mm), mean NR iters, median |res|")
    for name, masses in box_stack.PROFILES.items():
        model = box_stack.build_model(masses)
        for dn, d in DAMPERS.items():
            r = box_stack.run(model, config(d))
            print(f"  {name:8s} {dn:19s} z err {r['zmax']:8.3f} / {r['zfinal']:7.3f}  "
                  f"NR {r['nr']:5.1f}  |res| {r['res']:.2e}" + ("" if r["finite"] else "  NaN"),
                  flush=True)

    print("\nBox push: final x (m), vx (m/s), mean NR iters, median / max |res|")
    model = box_on_plane.build_model()
    for scen in ("stick", "slide"):
        for dn, d in DAMPERS.items():
            q, v, it, res = box_on_plane.run(model, config(d), box_on_plane.SCENARIOS[scen])
            print(f"  {scen:8s} {dn:19s} x {q[0]:+.4f}  vx {v[0]:+.3f}  NR {it.mean():5.1f}  "
                  f"|res| {np.median(res):.2e} / {res.max():.2e}", flush=True)

    print("\nBox drop from 1 m: max penetration (mm), max rebound vz (m/s), final z, NR, |res|")
    model = drop_model()
    for dn, d in DAMPERS.items():
        r = run_drop(model, config(d))
        print(f"  {dn:19s} pen {r['pen']:7.3f}  rebound {r['rebound']:+.3f}  z {r['zfinal']:.4f}  "
              f"NR {r['nr']:5.1f}  |res| {r['res']:.2e} / {r['resmax']:.2e}", flush=True)


if __name__ == "__main__":
    main()
