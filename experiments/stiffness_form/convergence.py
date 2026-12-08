"""Typical Newton convergence on the Helhest obstacle scene: default vs fbsoc.

Both run 32 NR iterations per step (atol 0, no early stop) for 200 steps; the
lag-free residual ‖F‖ of each solver's own model is recorded after every
iteration. Plot: median over steps with the 25-75 % and 10-90 % bands.

Run: PYTHONPATH=src python experiments/stiffness_form/convergence.py [out.png]
"""

import pathlib
import sys

import matplotlib
import newton
import numpy as np
import warp as wp
from ostrich.core.engine import OstrichEngine
from ostrich.core.logging_config import LoggingConfig

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import helhest_obstacle as H  # noqa: E402
from exact_friction import true_residual  # noqa: E402

STEPS, ITERS = 200, 32


def histories(model, cfg):
    engine = OstrichEngine(model=model, sim_steps=STEPS, config=cfg, logging_config=LoggingConfig())
    s_in, s_out = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s_in)
    ctrl = model.control()
    tgt = np.zeros(model.joint_dof_count, dtype=np.float32)
    tgt[6:9] = H.DRIVE
    wp.copy(ctrl.joint_target_vel, wp.array(tgt, dtype=wp.float32, device=model.device))
    cur, out = [], []
    orig = engine._check_convergence

    def check():
        cur.append(true_residual(engine))
        orig()

    engine._check_convergence = check
    for _ in range(STEPS):
        cur.clear()
        s_in.clear_forces()
        engine.step(s_in, s_out, ctrl, model.collide(s_in), H.DT)
        out.append(cur[:ITERS] + [np.nan] * (ITERS - len(cur)))
        s_in, s_out = s_out, s_in
    return np.array(out)


def main():
    png = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "convergence.png")
    base = H.base_config()
    configs = {
        "Default (lagged friction weight, PCR)": H.variant(base, nr=dict(atol=0.0, max_iters=ITERS)),
        "C: fbsoc (SOC Fischer-Burmeister, GMRES)": H.variant(
            base, nr=dict(atol=0.0, max_iters=ITERS, friction_model="fbsoc", contact_gap="linear"),
            linear=dict(solver="gmres"), compliance=dict(contact=0.0),
            relaxation=dict(friction_load_gate=-1e30)),
    }
    model = H.build_model()
    data = {name: histories(model, cfg) for name, cfg in configs.items()}
    np.savez(png.with_suffix(".npz"), **{f"h{i}": h for i, h in enumerate(data.values())})

    colors = ["#257de0", "#f47230"]  # categorical slots 1, 2
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    it = np.arange(1, ITERS + 1)
    for (name, h), c in zip(data.items(), colors):
        q10, q25, q50, q75, q90 = np.nanpercentile(h, [10, 25, 50, 75, 90], axis=0)
        ax.fill_between(it, q10, q90, color=c, alpha=0.12, lw=0)
        ax.fill_between(it, q25, q75, color=c, alpha=0.25, lw=0)
        ax.plot(it, q50, color=c, lw=2, label=name)
    ax.axhline(1e-3, color="#666666", lw=1, ls="--")
    ax.text(ITERS, 1.25e-3, "1e-3", color="#666666", ha="right", va="bottom", fontsize=8)
    ax.axvline(16, color="#999999", lw=1, ls=":")
    ax.text(16.3, ax.get_ylim()[1], "production cap (16)", color="#666666", va="top", fontsize=8)
    ax.set_yscale("log")
    ax.set_xlim(1, ITERS)
    ax.set_xlabel("Newton iteration")
    ax.set_ylabel("residual ‖F‖ (own model, lag-free)")
    ax.set_title(f"Helhest obstacle scene, {STEPS} steps: median, 25-75 % and 10-90 % over steps",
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
