"""Graph-captured timing on the Helhest obstacle scene.

Like production (InteractiveSimulator with use_cuda_graph): one physics step
(clear forces, collide, engine.step, copy next -> current) is captured into a
CUDA graph once and replayed. The engine's NR loop runs under
wp.capture_while, so a step costs what its iterations cost.

Per config: ms/step over the replayed run (median of per-segment timings),
NR iterations (read back in a separate pass), and, as a correctness check,
the chassis x trajectory over the first 45 steps (flat driving, before any
impact; later the obstacle climb is chaotic and runs diverge) compared with
an eager run of the same config.

Run: PYTHONPATH=src python experiments/stiffness_form/timing.py
"""

import pathlib
import sys
import time

import newton
import numpy as np
import warp as wp
from ostrich.core.engine import OstrichEngine
from ostrich.core.logging_config import LoggingConfig

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import helhest_obstacle as H  # noqa: E402

STEPS = 200
SEGMENT = 10  # steps per timing sample


def make(model, cfg):
    engine = OstrichEngine(model=model, sim_steps=STEPS + 1, config=cfg, logging_config=LoggingConfig())
    cur, nxt = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, cur)
    ctrl = model.control()
    tgt = np.zeros(model.joint_dof_count, dtype=np.float32)
    tgt[6:9] = H.DRIVE
    wp.copy(ctrl.joint_target_vel, wp.array(tgt, dtype=wp.float32, device=model.device))

    def step():
        cur.clear_forces()
        contacts = model.collide(cur)
        engine.step(cur, nxt, ctrl, contacts, H.DT)
        wp.copy(cur.body_q, nxt.body_q)
        wp.copy(cur.body_qd, nxt.body_qd)

    return engine, cur, step


def run_eager(model, cfg, steps=50):
    engine, cur, step = make(model, cfg)
    iters, xs = [], []
    for _ in range(steps):
        step()
        iters.append(int(engine.data.iter_count.numpy()[0]))
        xs.append(float(cur.body_q.numpy().reshape(-1, 7)[0, 0]))
    return np.array(xs), np.array(iters)


def run_graph(model, cfg):
    engine, cur, step = make(model, cfg)
    step()  # first step eagerly: loads modules (no compilation inside capture)
    with wp.ScopedCapture() as cap:
        step()
    graph = cap.graph
    # Pass 1: timing, no host reads inside the timed segments.
    samples = []
    for _ in range((STEPS - 2) // SEGMENT):
        wp.synchronize()
        t0 = time.perf_counter()
        for _ in range(SEGMENT):
            wp.capture_launch(graph)
        wp.synchronize()
        samples.append((time.perf_counter() - t0) / SEGMENT)
    return np.array(samples)


def iters_graph(model, cfg):
    engine, cur, step = make(model, cfg)
    step()
    with wp.ScopedCapture() as cap:
        step()
    iters, xs = [], []
    for _ in range(STEPS - 2):
        wp.capture_launch(cap.graph)
        iters.append(int(engine.data.iter_count.numpy()[0]))
        xs.append(float(cur.body_q.numpy().reshape(-1, 7)[0, 0]))
    return np.array(iters), np.array(xs)


def main():
    base = H.base_config()
    nd = dict(contact=0.0)
    ng = dict(friction_load_gate=-1e30)
    fb = dict(friction_model="fbsoc", contact_gap="linear")
    configs = {}
    for atol in (1e-5, 1e-4, 1e-3):  # 1e-5 is the production default
        configs[f"default atol {atol:.0e}"] = H.variant(base, nr=dict(atol=atol))
        configs[f"fbsoc atol {atol:.0e}"] = H.variant(base, nr=dict(atol=atol, **fb), linear=dict(solver="gmres"),
                                                     compliance=nd, relaxation=ng)
    model = H.build_model()
    print("graph-captured ms/step median [p10, p90] | NR iters mean over the run | "
          "first 44 steps: NR graph vs eager, max |x_graph - x_eager|")
    for name, cfg in configs.items():
        t = run_graph(model, cfg)
        it, xs_g = iters_graph(model, cfg)
        xs_e, it_e = run_eager(model, cfg)
        # One eager step precedes capture; capture records without executing,
        # so replay i is step i + 2, i.e. eager index i + 1.
        dx = np.abs(xs_g[:44] - xs_e[1:45]).max()
        print(f"  {name:20s} {np.median(t) * 1e3:6.2f} ms [{np.percentile(t, 10) * 1e3:.2f}, "
              f"{np.percentile(t, 90) * 1e3:.2f}] | NR {it.mean():4.1f} | first 44 steps: NR graph "
              f"{it[:44].mean():4.1f} eager {it_e[1:45].mean():4.1f}, dx {dx * 1e3:.2f} mm", flush=True)


if __name__ == "__main__":
    main()
