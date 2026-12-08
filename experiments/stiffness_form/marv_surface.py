"""MARV tracked robot on the uneven surface mesh: default vs fbsoc.

Headless replica of examples/marv_tracked/surface_drive.py: chassis, four
flipper arms (velocity-driven revolute joints, held at 0) and four tracks of
12 capsules each on fixed joints whose anchors move along the belt path every
step (track speed 0.75 m/s both sides, straight ahead). Surface: assets/
surface.obj scaled (6, 6, 4), mu 0.8. dt 0.03 s, 200 steps (6 s). Engine:
examples/conf/engine/ostrich.yaml with the marv_tracked.yaml overrides
(compliance.contact 1e-9, 1024 contacts per world).

Per step: NR iterations, the lag-free residual ||F|| of the configured model
after every Newton iteration, chassis pose, wall time (eager).

Run: PYTHONPATH=src python experiments/stiffness_form/marv_surface.py [out.png]
"""

import dataclasses
import pathlib
import sys
import time

import hydra
import matplotlib
import newton
import numpy as np
import openmesh
import warp as wp
from omegaconf import OmegaConf
from ostrich.core.engine import OstrichEngine
from ostrich.core.logging_config import LoggingConfig
from ostrich.core.model_builder import OstrichModelBuilder

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
from exact_friction import true_residual  # noqa: E402
from examples.marv_tracked.common import create_marv_tracked_model  # noqa: E402
from examples.marv_tracked.control import integrate_track_kernel  # noqa: E402
from examples.marv_tracked.control import update_track_joints_kernel  # noqa: E402

wp.init()

DT = 0.03
STEPS = 200
SPEED = 0.75
ITERS = 32  # NR iterations for the convergence histories (no early stop)


def base_config():
    cfg = OmegaConf.load(ROOT / "examples/conf/engine/ostrich.yaml")
    cfg = OmegaConf.merge(cfg, {"compliance": {"contact": 1e-9}, "contacts": {"max_per_world": 1024}})
    return hydra.utils.instantiate(cfg)


def variant(base, **groups):
    cfg = base
    for group, values in groups.items():
        cfg = dataclasses.replace(cfg, **{group: dataclasses.replace(getattr(cfg, group), **values)})
    return cfg


def build_model():
    b = OstrichModelBuilder()
    b.rigid_gap = 0.2
    _chassis, tracks = create_marv_tracked_model(b, xform=wp.transform((-1.5, 0.0, 1.7), wp.quat_identity()))
    m = openmesh.read_trimesh(str(ROOT / "examples/assets/surface.obj"))
    idx = np.array(m.face_vertex_indices(), dtype=np.int32).flatten()
    pts = np.array(m.points()) * np.array([6.0, 6.0, 4.0]) + np.array([0.0, 0.0, 0.05])
    b.add_shape_mesh(body=-1, mesh=newton.Mesh(pts, idx),
                     cfg=newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=True,
                                                         mu=0.8, ke=150.0, kd=150.0, kf=500.0))
    return b.finalize_replicated(num_worlds=1), tracks


class Tracks:
    """Belt motion: advance u, move the fixed-joint anchors (as control_policy in the example)."""

    def __init__(self, model, tracks):
        dev = model.device
        offs = model.track_u_offset.numpy()
        self.model, self.items = model, []
        for code, info in tracks.items():
            self.items.append(dict(
                u=wp.zeros(1, dtype=wp.float32, device=dev),
                vel=wp.array([SPEED], dtype=wp.float32, device=dev),
                idx=wp.array(info["indices"], dtype=int, device=dev),
                off=wp.array(offs[info["indices"]], dtype=wp.float32, device=dev),
                h=info["helper"], x=info["xform"]))

    def advance(self):
        for t in self.items:
            h = t["h"]
            wp.launch(integrate_track_kernel, dim=1, inputs=[t["u"], t["vel"], DT], device=self.model.device)
            wp.launch(update_track_joints_kernel, dim=len(t["idx"]),
                      inputs=[t["idx"], t["off"], t["u"], t["x"], h.r1, h.r2, wp.vec2(h.p1_top),
                              wp.vec2(h.p2_top), wp.vec2(h.p1_bot), wp.vec2(h.p2_bot), wp.vec2(h.c1),
                              wp.vec2(h.c2), h.L1, h.L2, h.L3, h.total_len, h.ang_f_start, h.ang_r_start,
                              self.model.joint_X_p], device=self.model.device)


def run(model, tracks, cfg, steps=STEPS):
    engine = OstrichEngine(model=model, sim_steps=steps, config=cfg, logging_config=LoggingConfig())
    s_in, s_out = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s_in)
    ctrl = model.control()
    ctrl.joint_target_vel.zero_()  # flippers held
    belts = Tracks(model, tracks)
    cur, hist, iters, pose, wall = [], [], [], [], []
    orig = engine._check_convergence

    def check():
        cur.append(true_residual(engine))
        orig()

    engine._check_convergence = check
    for _ in range(steps):
        cur.clear()
        s_in.clear_forces()
        contacts = model.collide(s_in)
        belts.advance()
        t0 = time.perf_counter()
        engine.step(s_in, s_out, ctrl, contacts, DT)
        wp.synchronize()
        wall.append(time.perf_counter() - t0)
        iters.append(int(engine.data.iter_count.numpy()[0]))
        hist.append(cur[:ITERS] + [np.nan] * (ITERS - len(cur)))
        s_in, s_out = s_out, s_in
        pose.append(s_in.body_q.numpy().reshape(-1, 7)[0].copy())
    return dict(hist=np.array(hist), iters=np.array(iters), pose=np.array(pose), wall=np.array(wall),
                ncontacts=int(contacts.rigid_contact_count.numpy()[0]))


def main():
    png = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "marv_convergence.png")
    base = base_config()
    full = dict(atol=0.0, max_iters=ITERS)
    configs = {
        "Default (lagged friction weight, PCR)": variant(base, nr=full),
        "C: fbsoc, GMRES 26 (Helhest setting)": variant(
            base, nr=dict(friction_model="fbsoc", contact_gap="linear", **full), linear=dict(solver="gmres"),
            compliance=dict(contact=0.0), relaxation=dict(friction_load_gate=-1e30)),
        # ~1700 unknowns: 26 GMRES iterations leave the Newton step inexact (linear
        # outer convergence); 60 at tol 1e-6 restores the fast rate.
        "C: fbsoc, GMRES 60": variant(
            base, nr=dict(friction_model="fbsoc", contact_gap="linear", **full),
            linear=dict(solver="gmres", max_iters=60, tol=1e-6, atol=1e-9),
            compliance=dict(contact=0.0), relaxation=dict(friction_load_gate=-1e30)),
    }
    model, tracks = build_model()
    print(f"bodies {model.body_count}, joints {model.joint_count}, dt {DT}, {STEPS} steps, {ITERS} NR iters each")
    res = {}
    for name, cfg in configs.items():
        r = run(model, tracks, cfg)
        res[name] = r
        h, p = r["hist"], r["pose"]
        fin = h[:, -1]
        it3 = np.array([next((i + 1 for i, f in enumerate(row) if f <= 1e-3), np.inf) for row in h])
        print(f"{name}\n  contacts at end {r['ncontacts']}, eager {np.median(r['wall']) * 1e3:.0f} ms/step | "
              f"||F|| after 4/8/16/32 its (median): "
              + " ".join(f"{np.nanmedian(h[:, k - 1]):.1e}" for k in (4, 8, 16, 32))
              + f" | steps reaching 1e-3: {np.mean(np.isfinite(it3)) * 100:.0f}% "
              f"(median iters {np.median(it3[np.isfinite(it3)]) if np.isfinite(it3).any() else float('nan'):.0f}) | "
              f"final 32-it ||F|| p90 {np.nanpercentile(fin, 90):.1e} max {np.nanmax(fin):.1e}\n"
              f"  chassis final x {p[-1, 0]:+.3f} y {p[-1, 1]:+.3f} z {p[-1, 2]:+.3f}", flush=True)
    np.savez(png.with_suffix(".npz"), **{f"h{i}": r["hist"] for i, r in enumerate(res.values())},
             **{f"pose{i}": r["pose"] for i, r in enumerate(res.values())})

    colors = ["#257de0", "#f2a600", "#f47230"]  # categorical slots 1, 4, 2
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    it = np.arange(1, ITERS + 1)
    for (name, r), c in zip(res.items(), colors):
        q10, q25, q50, q75, q90 = np.nanpercentile(r["hist"], [10, 25, 50, 75, 90], axis=0)
        ax.fill_between(it, q10, q90, color=c, alpha=0.12, lw=0)
        ax.fill_between(it, q25, q75, color=c, alpha=0.25, lw=0)
        ax.plot(it, q50, color=c, lw=2, label=name)
    ax.axhline(1e-3, color="#666666", lw=1, ls="--")
    ax.text(ITERS, 1.25e-3, "1e-3", color="#666666", ha="right", va="bottom", fontsize=8)
    ax.axvline(16, color="#999999", lw=1, ls=":")
    ax.set_yscale("log")
    ax.set_xlim(1, ITERS)
    ax.set_xlabel("Newton iteration")
    ax.set_ylabel("residual ‖F‖ (own model, lag-free)")
    ax.set_title(f"MARV tracked on surface mesh, {STEPS} steps: median, 25-75 % and 10-90 % over steps",
                 fontsize=10, loc="left")
    ax.grid(True, which="major", color="#e6e6e6", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(png)
    print("saved", png)


if __name__ == "__main__":
    main()
