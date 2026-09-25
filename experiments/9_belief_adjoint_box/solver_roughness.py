"""Is the loss roughness physics or solver truncation? Deterministic CPU.

For each solver setting: loss at theta + t*d (d = hard-adjoint direction of
the task setting) for small t. A smooth loss has |L(+t) - L(0)| ~ slope*t;
jumps of 1e-3 at t=0.002 mean roughness.
"""
import dataclasses
import pathlib
import sys

import numpy as np
import warp as wp

wp.set_device("cpu")
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bundled_gradient as bg  # noqa: E402
from ostrich import AdjointConfig  # noqa: E402

_make_configs = bg.box2.make_configs
SETTINGS = {
    "task (nr 16/atol 1e-3, lin 16/1e-3)": {},
    "nr 32/atol 1e-5, lin 32/1e-5": dict(nr=dict(max_iters=32, atol=1e-5, backtrack_min_iter=24), lin=dict(max_iters=32, tol=1e-5, atol=1e-5)),
    "nr 40/atol 1e-6, lin 64/1e-6": dict(nr=dict(max_iters=40, atol=1e-6, backtrack_min_iter=30), lin=dict(max_iters=64, tol=1e-6, atol=1e-6)),
}
T_LIST = [-0.004, -0.002, -0.001, 0.0, 0.001, 0.002, 0.004]

ic = {"xy": [0.0, float(sys.argv[1]) if len(sys.argv) > 1 else 0.21], "yaw": 0.0}
target = {"xy": [3.0, 0.0], "yaw": 0.0}
weights = {"track": 1.0, "pos": 1.0, "yaw": 0.5, "vel": 0.3, "smooth": 1e-3, "reg": 1e-5}
params = bg.box2.initial_spline(10, bg.box2.NUM_WHEEL_DOFS, 0, "distance-aware", target["xy"], 4.0, noise_std=0.0)
d = None
for name, s in SETTINGS.items():
    def make_configs(duration, dt, s=s):
        sim_cfg, rc, ec = _make_configs(duration, dt)
        if s:
            ec = dataclasses.replace(ec, nr=dataclasses.replace(ec.nr, **s["nr"]),
                                     linear=dataclasses.replace(ec.linear, **s["lin"]))
        return dataclasses.replace(sim_cfg, use_cuda_graph=False), rc, ec
    bg.box2.make_configs = make_configs
    sim = bg.make_sim(4.0, 0.08, ic, target, weights, 10, AdjointConfig())
    L0, g, _ = bg.loss_and_grad(sim, params)
    if d is None:
        d = (g / np.linalg.norm(g)).reshape(params.shape)
    ls = [bg.loss_and_grad(sim, params + t * d)[0] for t in T_LIST]
    jumps = np.abs(np.diff(ls))
    print(f"{name:38s} |g|={np.linalg.norm(g):.4f} slope along d={float(g.ravel() @ d.ravel()):+.4f}")
    print(f"{'':38s} L(t) = " + " ".join(f"{v:.6f}" for v in ls))
    print(f"{'':38s} max jump between neighbours {jumps.max():.2e} (smooth would be ~{abs(float(g.ravel() @ d.ravel())) * 0.002:.1e})", flush=True)
