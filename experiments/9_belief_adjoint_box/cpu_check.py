"""Is the box scene deterministic, and fast enough, on CPU?"""
import dataclasses
import pathlib
import sys
import time

import numpy as np
import warp as wp

wp.set_device("cpu")
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bundled_gradient as bg  # noqa: E402

_make_configs = bg.box2.make_configs


def make_configs_cpu(duration, dt):
    sim_cfg, rc, ec = _make_configs(duration, dt)
    return dataclasses.replace(sim_cfg, use_cuda_graph=False), rc, ec


bg.box2.make_configs = make_configs_cpu
from ostrich import AdjointConfig  # noqa: E402

ic = {"xy": [0.0, 0.21], "yaw": 0.0}
target = {"xy": [3.0, 0.0], "yaw": 0.0}
weights = {"track": 1.0, "pos": 1.0, "yaw": 0.5, "vel": 0.3, "smooth": 1e-3, "reg": 1e-5}
params = bg.box2.initial_spline(10, bg.box2.NUM_WHEEL_DOFS, 0, "distance-aware", target["xy"], 4.0, noise_std=0.0)
sim = bg.make_sim(4.0, 0.08, ic, target, weights, 10, AdjointConfig())
print("device:", sim.model.device, flush=True)
for k in range(3):
    t0 = time.perf_counter()
    loss, g, _ = bg.loss_and_grad(sim, params)
    print(f"call {k}: loss={loss:.12f} |g|={np.linalg.norm(g):.9f} {time.perf_counter() - t0:.2f}s", flush=True)
