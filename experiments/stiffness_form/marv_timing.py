"""MARV surface scene: graph-captured ms/step and delivered residual, default vs fbsoc.

Run: PYTHONPATH=src python experiments/stiffness_form/marv_timing.py (from the repo root)
"""
import sys, time; sys.path.insert(0, "experiments/stiffness_form")
import numpy as np, warp as wp, newton, marv_surface as M
from ostrich.core.engine import OstrichEngine
from ostrich.core.logging_config import LoggingConfig
base = M.base_config()
model, tracks = M.build_model()
fb = lambda gm, atol, it: M.variant(base, nr=dict(friction_model="fbsoc", contact_gap="linear", atol=atol, max_iters=it),
    linear=dict(solver="gmres", max_iters=gm, tol=1e-6, atol=1e-9), compliance=dict(contact=0.0),
    relaxation=dict(friction_load_gate=-1e30))
configs = {"default (prod, 16 it)": base,
           "fbsoc gm26 atol1e-4 16it": fb(26, 1e-4, 16),
           "fbsoc gm60 atol1e-4 16it": fb(60, 1e-4, 16),
           "fbsoc gm60 atol1e-4 24it": fb(60, 1e-4, 24)}

def make(cfg):
    e = OstrichEngine(model=model, sim_steps=M.STEPS + 2, config=cfg, logging_config=LoggingConfig())
    cur, nxt = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, cur)
    ctrl = model.control(); ctrl.joint_target_vel.zero_()
    belts = M.Tracks(model, tracks)
    contacts = model.collide(cur)
    def step():
        cur.clear_forces(); model.collide(cur, contacts); belts.advance()
        e.step(cur, nxt, ctrl, contacts, M.DT)
        wp.copy(cur.body_q, nxt.body_q); wp.copy(cur.body_qd, nxt.body_qd)
    return e, cur, step

for name, cfg in configs.items():
    # residual quality (eager, own residual after the last iteration actually run)
    r = M.run(model, tracks, cfg)
    last = np.array([row[~np.isnan(row)][-1] for row in r["hist"]])
    # graph timing (fresh engine; model.joint_X_p reset by eval of a new Tracks is not needed: u restarts at 0)
    e, cur, step = make(cfg)
    step()
    with wp.ScopedCapture() as cap:
        step()
    wp.capture_launch(cap.graph); wp.synchronize()
    t = []
    for _ in range(19):
        t0 = time.perf_counter()
        for _ in range(10): wp.capture_launch(cap.graph)
        wp.synchronize(); t.append((time.perf_counter() - t0) / 10 * 1e3)
    print(f"{name:26s} graph {np.median(t):6.1f} ms/step [{np.min(t):.1f}-{np.max(t):.1f}] | NR {r['iters'].mean():4.1f} | "
          f"final ||F|| median {np.median(last):.1e} p90 {np.percentile(last, 90):.1e} | <1e-3 {np.mean(last < 1e-3)*100:3.0f}% | "
          f"final x {r['pose'][-1, 0]:+.3f}", flush=True)
