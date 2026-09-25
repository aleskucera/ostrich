"""Loss along the hard-adjoint direction: L(theta + t d), to see whether the
adjoint's slope holds locally and how rough the loss is at the FD scale."""
import dataclasses, pathlib, sys
import numpy as np
import warp as wp
wp.set_device("cpu")
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bundled_gradient as bg
_mc = bg.box2.make_configs
def _tight(duration, dt):
    sim_cfg, rc, ec = _mc(duration, dt)
    ec = dataclasses.replace(ec, nr=dataclasses.replace(ec.nr, max_iters=60, atol=1e-8, backtrack_min_iter=50),
                             linear=dataclasses.replace(ec.linear, max_iters=200, tol=1e-9, atol=1e-9))
    return dataclasses.replace(sim_cfg, use_cuda_graph=False), rc, ec
bg.box2.make_configs = _tight
from ostrich import AdjointConfig
ic_y = float(sys.argv[1])
ic = {"xy": [0.0, ic_y], "yaw": 0.0}; target = {"xy": [3.0, 0.0], "yaw": 0.0}
weights = {"track": 1.0, "pos": 1.0, "yaw": 0.5, "vel": 0.3, "smooth": 1e-3, "reg": 1e-5}
params = bg.box2.initial_spline(10, bg.box2.NUM_WHEEL_DOFS, 0, "distance-aware", target["xy"], 4.0, noise_std=0.0)
sim = bg.make_sim(4.0, 0.08, ic, target, weights, 10, AdjointConfig())
g = np.mean([bg.loss_and_grad(sim, params)[1].ravel() for _ in range(1)], 0)
d = (g / np.linalg.norm(g)).reshape(params.shape)
print(f"adjoint slope along d: {np.linalg.norm(g):.4f}")
L0 = np.mean([bg.loss_and_grad(sim, params)[0] for _ in range(1)])
for t in [-0.2, -0.1, -0.05, -0.02, -0.01, -0.005, -0.002, -0.001, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]:
    ls = [bg.loss_and_grad(sim, params + t * d)[0] for _ in range(1)]
    m = np.mean(ls)
    slope = (m - L0) / t if t else float("nan")
    print(f"t={t:+.3f}  L={m:.6f} (spread {np.ptp(ls):.1e})  secant slope={slope:+.4f}  adjoint predicts dL={np.linalg.norm(g)*t:+.6f}, actual dL={m-L0:+.6f}", flush=True)
