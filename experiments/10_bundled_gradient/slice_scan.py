"""Layer 2 worker: loss and adjoint slope along a line theta0 + u d on the box
scene (edge case), deterministic CPU, converged solver. d = normalized hard
adjoint gradient at theta0. Writes one chunk of the u-grid.

    PYTHONPATH=src python slice_scan.py <chunk> <n_chunks> <out_dir>
"""
import dataclasses
import pathlib
import sys

import numpy as np
import warp as wp

wp.set_device("cpu")
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "9_belief_adjoint_box"))
import bundled_gradient as bg  # noqa: E402
from ostrich import AdjointConfig  # noqa: E402

U = np.round(np.arange(-0.6, 0.6 + 1e-9, 5e-4), 6)
IC_Y = 0.21
_make_configs = bg.box2.make_configs


def make_configs(duration, dt):
    sim_cfg, rc, ec = _make_configs(duration, dt)
    ec = dataclasses.replace(
        ec, nr=dataclasses.replace(ec.nr, max_iters=32, atol=1e-5, backtrack_min_iter=24),
        linear=dataclasses.replace(ec.linear, max_iters=32, tol=1e-5, atol=1e-5))
    return dataclasses.replace(sim_cfg, use_cuda_graph=False), rc, ec


bg.box2.make_configs = make_configs


def setup():
    ic = {"xy": [0.0, IC_Y], "yaw": 0.0}
    target = {"xy": [3.0, 0.0], "yaw": 0.0}
    weights = {"track": 1.0, "pos": 1.0, "yaw": 0.5, "vel": 0.3, "smooth": 1e-3, "reg": 1e-5}
    theta0 = bg.box2.initial_spline(10, bg.box2.NUM_WHEEL_DOFS, 0, "distance-aware", target["xy"], 4.0, noise_std=0.0)
    sim = bg.make_sim(4.0, 0.08, ic, target, weights, 10, AdjointConfig())
    _, g0, _ = bg.loss_and_grad(sim, theta0)
    d = g0 / np.linalg.norm(g0)
    return sim, theta0, d


if __name__ == "__main__":
    chunk, n_chunks, out = int(sys.argv[1]), int(sys.argv[2]), pathlib.Path(sys.argv[3])
    sim, theta0, d = setup()
    idx = np.array_split(np.arange(len(U)), n_chunks)[chunk]
    L, S = np.zeros(len(idx)), np.zeros(len(idx))
    for k, i in enumerate(idx):
        loss, g, _ = bg.loss_and_grad(sim, theta0 + U[i] * d)
        L[k], S[k] = loss, float(g.ravel() @ d.ravel())
    np.savez(out / f"chunk_{chunk:02d}.npz", idx=idx, u=U[idx], loss=L, slope=S, d=d, theta0=theta0)
    print(f"chunk {chunk} done: {len(idx)} points", flush=True)
