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

import pathlib
import sys

import newton
import numpy as np
from ostrich.core.engine import OstrichEngine
from ostrich.core.logging_config import LoggingConfig

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import helhest_obstacle as H  # noqa: E402
from residual_check import residual_vector  # noqa: E402

STEPS = 200


def main():
    base = H.base_config()
    fb = dict(friction_model="fbsoc", contact_gap="linear")
    fbx = dict(linear=dict(solver="gmres"), compliance=dict(contact=0.0))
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
