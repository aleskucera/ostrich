"""Frozen vs exact friction linearisation in the real engine.

Configs (all else default: NR 16, linear 16 iters, tol 1e-5):
  frozen+pcr        the default engine
  frozen+gmres      same Newton matrix, Warp GMRES instead of PCR
  frozen+gmres θ=1  ... and no w under-relaxation (exact mode forces θ=1)
  exact+gmres       nr.friction_linearization="exact"
  frozen+gmres bt   frozen, θ=1, backtracking on the lag-free ‖F‖
  exact+gmres bt    exact + the same backtracking

Per step we report the engine's NR iterations and, for all configs alike,
the lag-free residual ‖F‖: w evaluated at the final iterate (prev := λ,
θ = 1) -- the frozen modes' own residual lags w one iteration, so their
reported numbers are not comparable. Also the physics (slide v, spin ω),
and the worst Coulomb ratio |λ_f| / (μ λ_n) over loaded contacts.

Run: PYTHONPATH=src python experiments/stiffness_form/exact_friction.py
"""

import dataclasses
import pathlib
import sys
import time

import newton
import numpy as np
import warp as wp
from ostrich.core.engine import OstrichEngine
from ostrich.core.engine_config import LinearSolverConfig
from ostrich.core.engine_config import NewtonRaphsonConfig
from ostrich.core.engine_config import OstrichEngineConfig
from ostrich.core.logging_config import LoggingConfig
from ostrich.core.residual import compute_residual

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import box_on_plane  # noqa: E402
import box_stack  # noqa: E402

wp.init()

DT = 0.01
MU = 0.5

CONFIGS = {
    "frozen+pcr": OstrichEngineConfig(),
    "frozen+gmres": OstrichEngineConfig(linear=LinearSolverConfig(solver="gmres")),
    "frozen+gmres θ=1": OstrichEngineConfig(linear=LinearSolverConfig(solver="gmres"),
                                            nr=NewtonRaphsonConfig(w_relaxation=1.0)),
    "exact+gmres": OstrichEngineConfig(linear=LinearSolverConfig(solver="gmres"),
                                       nr=NewtonRaphsonConfig(friction_linearization="exact")),
    "frozen+gmres bt": OstrichEngineConfig(linear=LinearSolverConfig(solver="gmres"),
                                           nr=NewtonRaphsonConfig(residual_backtracking=True)),
    "exact+gmres bt": OstrichEngineConfig(linear=LinearSolverConfig(solver="gmres"),
                                          nr=NewtonRaphsonConfig(friction_linearization="exact",
                                                                 residual_backtracking=True)),
}


@wp.kernel
def _set_force(body_f: wp.array(dtype=wp.spatial_vector), f: wp.spatial_vector):
    body_f[wp.tid()] = f


def true_residual(engine, contacts_unused=None):
    """‖F‖ with w at the current iterate; leaves the engine state unchanged."""
    data = engine.data
    cfg = dataclasses.replace(engine.config, nr=dataclasses.replace(engine.config.nr, w_relaxation=1.0))
    saved_prev = wp.clone(data._constr_force_prev_iter)
    saved_w = wp.clone(data.friction_w)
    wp.copy(dest=data._constr_force_prev_iter, src=data._constr_force)
    compute_residual(engine.ostrich_model, engine.ostrich_contacts, data, cfg, engine.dims)
    if engine.contact_model is not None:  # the configured friction model's residual
        engine.contact_model.apply(linear=False)
    F = data._res.numpy()[0]
    wp.copy(dest=data._constr_force_prev_iter, src=saved_prev)
    wp.copy(dest=data.friction_w, src=saved_w)
    return float(np.linalg.norm(F))


def cone_ratio(engine):
    d = engine.dims
    lam = engine.data._constr_force.numpy()[0]
    lf = lam[d.slice_f].reshape(-1, 2)
    ln = lam[d.slice_n]
    loaded = ln > 1e-3
    if not loaded.any():
        return 0.0
    return float((np.linalg.norm(lf[loaded], axis=1) / (MU * ln[loaded])).max())


def run(model, cfg, force, settle, push):
    engine = OstrichEngine(model=model, sim_steps=settle + push, config=cfg,
                           logging_config=LoggingConfig())
    s_in, s_out = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s_in)
    ctrl = model.control()
    iters, F, cone = [], [], []
    t0 = time.perf_counter()
    for k in range(settle + push):
        if force is not None and k >= settle:
            wp.launch(_set_force, dim=model.body_count, inputs=[s_in.body_f, wp.spatial_vector(*force)])
        contacts = model.collide(s_in)
        engine.step(s_in, s_out, ctrl, contacts, DT)
        iters.append(int(engine.data.iter_count.numpy()[0]))
        F.append(true_residual(engine))
        cone.append(cone_ratio(engine))
        s_in, s_out = s_out, s_in
    wall = (time.perf_counter() - t0) / (settle + push) * 1e3
    q = s_in.body_q.numpy().reshape(-1, 7)
    v = s_in.body_qd.numpy().reshape(-1, 6)
    a = settle  # report the forced phase (or everything for settle-only scenes)
    return dict(q=q, v=v, nr=np.mean(iters[a:] or iters), nrmax=max(iters[a:] or iters),
                F=np.median(F[a:] or F), Fmax=max(F[a:] or F), cone=max(cone[a:] or cone),
                wall=wall, finite=bool(np.isfinite(q).all()))


def main():
    S, P = box_on_plane.SETTLE_STEPS, box_on_plane.PUSH_STEPS
    box = box_on_plane.build_model()
    scenes = [("box stick", box, box_on_plane.SCENARIOS["stick"], S, P),
              ("box slide", box, box_on_plane.SCENARIOS["slide"], S, P),
              ("box spin", box, box_on_plane.SCENARIOS["spin"], S, P)]
    for name, masses in box_stack.PROFILES.items():
        scenes.append((f"stack {name}", box_stack.build_model(masses), None, 0, box_stack.STEPS))
    print("forced phase: NR iters mean/max | lag-free ‖F‖ median/max | max |λ_f|/(μλ_n) | "
          "state | ms/step (eager, unoptimised)")
    for scen, model, force, settle, push in scenes:
        print(f"\n{scen}")
        for cn, cfg in CONFIGS.items():
            r = run(model, cfg, force, settle, push)
            v = r["v"][-1]
            if scen.startswith("stack"):
                z_rest = box_stack.HX * (2 * np.arange(model.body_count) + 1)
                state = f"z err {np.abs(r['q'][:, 2] - z_rest).max() * 1e3:6.3f} mm"
            elif "spin" in scen:
                state = f"ω_z {v[5]:6.2f}"
            else:
                state = f"vx {v[0]:+.3f}"
            print(f"  {cn:17s} NR {r['nr']:5.1f}/{r['nrmax']:2d} | ‖F‖ {r['F']:.1e}/{r['Fmax']:.1e} | "
                  f"cone {r['cone']:5.2f} | {state} | {r['wall']:6.1f}"
                  + ("" if r["finite"] else "  NaN"), flush=True)


if __name__ == "__main__":
    main()
