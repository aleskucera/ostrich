"""How converged is each solver? Helhest obstacle scene, eager, 200 steps.

At the end of every step the lag-free residual F of the configured model
(friction weight w evaluated at the current iterate, i.e. what the solver
claims to have zeroed) is split into blocks:
  dyn   momentum rows  M(u - u⁻) - dt f - dt Jᵀλ   [kg m/s, kg m²/s]
  joint joint + control rows                      [m/s]
  n     normal contact rows                       [m/s]
  f     friction rows                             [m/s]
Each block: median and p90 over steps of its 2-norm; plus the fraction of
steps whose whole ‖F‖ is below 1e-3 and 1e-5, and the mean NR iterations.

Run: PYTHONPATH=src python experiments/stiffness_form/residuals.py
"""

import dataclasses
import pathlib
import sys

import newton
import numpy as np
import warp as wp
from ostrich.core.engine import OstrichEngine
from ostrich.core.logging_config import LoggingConfig
from ostrich.core.residual import compute_residual

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import helhest_obstacle as H  # noqa: E402

STEPS = 200


def residual_vector(engine):
    data = engine.data
    cfg = dataclasses.replace(engine.config, nr=dataclasses.replace(engine.config.nr, w_relaxation=1.0))
    saved_prev, saved_w = wp.clone(data._constr_force_prev_iter), wp.clone(data.friction_w)
    wp.copy(dest=data._constr_force_prev_iter, src=data._constr_force)
    compute_residual(engine.ostrich_model, engine.ostrich_contacts, data, cfg, engine.dims)
    if engine.contact_model is not None:
        engine.contact_model.apply(linear=False)
    F = data._res.numpy()[0].copy()
    wp.copy(dest=data._constr_force_prev_iter, src=saved_prev)
    wp.copy(dest=data.friction_w, src=saved_w)
    return F


def run(model, cfg):
    engine = OstrichEngine(model=model, sim_steps=STEPS, config=cfg, logging_config=LoggingConfig())
    s_in, s_out = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s_in)
    ctrl = model.control()
    tgt = np.zeros(model.joint_dof_count, dtype=np.float32)
    tgt[6:9] = H.DRIVE
    wp.copy(ctrl.joint_target_vel, wp.array(tgt, dtype=wp.float32, device=model.device))
    d = engine.dims
    blocks = {"dyn": slice(0, d.N_u),
              "joint": slice(d.N_u + d.slice_j.start, d.N_u + d.slice_ctrl.stop),
              "n": slice(d.N_u + d.slice_n.start, d.N_u + d.slice_n.stop),
              "f": slice(d.N_u + d.slice_f.start, d.N_u + d.slice_f.stop)}
    rows, total, iters = {k: [] for k in blocks}, [], []
    for _ in range(STEPS):
        s_in.clear_forces()
        contacts = model.collide(s_in)
        engine.step(s_in, s_out, ctrl, contacts, H.DT)
        F = residual_vector(engine)
        for k, sl in blocks.items():
            rows[k].append(np.linalg.norm(F[sl]))
        total.append(np.linalg.norm(F))
        iters.append(int(engine.data.iter_count.numpy()[0]))
        s_in, s_out = s_out, s_in
    return {k: np.array(v) for k, v in rows.items()}, np.array(total), np.array(iters), \
        float(s_in.body_q.numpy().reshape(-1, 7)[0, 0])


def main():
    base = H.base_config()
    fb = dict(friction_model="fbsoc", contact_gap="linear")
    fbx = dict(linear=dict(solver="gmres"), compliance=dict(contact=0.0), relaxation=dict(friction_load_gate=-1e30))
    configs = {
        "default atol 1e-5": H.variant(base, nr=dict(atol=1e-5)),
        "default atol 1e-3": H.variant(base, nr=dict(atol=1e-3)),
        "default 64 iters": H.variant(base, nr=dict(atol=1e-7, max_iters=64)),
        "fbsoc atol 1e-5": H.variant(base, nr=dict(atol=1e-5, **fb), **fbx),
        "fbsoc atol 1e-3": H.variant(base, nr=dict(atol=1e-3, **fb), **fbx),
        "fbsoc 64 iters": H.variant(base, nr=dict(atol=1e-7, max_iters=64, **fb), **fbx),
    }
    model = H.build_model()
    print(f"{'':20s} {'NR':>5s} | ‖F‖<1e-3 <1e-5 | median [p90] block norms: "
          f"{'dyn':>17s} {'joint':>17s} {'normal':>17s} {'friction':>17s} | final x")
    for name, cfg in configs.items():
        rows, tot, it, x = run(model, cfg)
        cols = " ".join(f"{np.median(v):.1e} [{np.percentile(v, 90):.1e}]" for v in rows.values())
        print(f"{name:20s} {it.mean():5.1f} | {np.mean(tot < 1e-3) * 100:5.0f}% {np.mean(tot < 1e-5) * 100:4.0f}% | "
              f"{cols} | {x:+.3f}", flush=True)


if __name__ == "__main__":
    main()
