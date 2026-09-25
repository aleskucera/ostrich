"""Step 1: is there a gap between the hard gradient and the bundled gradient,
measured with an adjoint-free referee?

Bundled objective F(theta) = E_w[L(theta; x0 + w)], w ~ N(0, s^2 I2) a rigid
xy shift of the initial state (as in bundled_gradient.py). Referee: central
differences of F along a set of directions, with common random numbers (the
same draws on both sides) -- no adjoint involved. Rollouts are not
bit-identical on the GPU (~0.2% loss), so the FD step is large (EPS) and every
quantity carries a standard error from the per-draw spread.

Directional derivatives along D (6 random orthonormal + the hard-adjoint and
adjoint-average directions) are compared for:
  A  FD of L at the nominal state   vs  FD of F      (true smoothing gap)
  B  hard adjoint at nominal        vs  FD of L      (adjoint's own error)
  C  hard adjoint at nominal        vs  FD of F      (the old question)
  D  mean adjoint over the draws    vs  FD of F      (was the old referee valid?)

    PYTHONPATH=src python experiments/9_belief_adjoint_box/step1_referee.py --ic-y 0.21 --sigma 0.05
"""
import argparse
import dataclasses
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
if "--cpu" in sys.argv:  # deterministic; must be set before any warp allocation
    import warp as wp
    wp.set_device("cpu")
import bundled_gradient as bg  # noqa: E402
from ostrich import AdjointConfig  # noqa: E402

_make_configs = bg.box2.make_configs


def patch_configs(cpu, converged):
    """cpu: no CUDA graph. converged: nr 32/atol 1e-5, linear 32/1e-5 (the
    task's 16/1e-3 inflates |g| ~7x; tighter than 1e-6 NaNs in float32)."""
    def make_configs(duration, dt):
        sim_cfg, rc, ec = _make_configs(duration, dt)
        if converged:
            ec = dataclasses.replace(
                ec, nr=dataclasses.replace(ec.nr, max_iters=32, atol=1e-5, backtrack_min_iter=24),
                linear=dataclasses.replace(ec.linear, max_iters=32, tol=1e-5, atol=1e-5))
        if cpu:
            sim_cfg = dataclasses.replace(sim_cfg, use_cuda_graph=False)
        return sim_cfg, rc, ec
    bg.box2.make_configs = make_configs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ic-y", type=float, default=0.21)
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--n-draws", type=int, default=64)
    ap.add_argument("--nominal-repeats", type=int, default=16)
    ap.add_argument("--n-random-dirs", type=int, default=6)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--horizon-s", type=float, default=4.0)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--converged", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    patch_configs(args.cpu, args.converged)

    ic = {"xy": [0.0, args.ic_y], "yaw": 0.0}
    target = {"xy": [3.0, 0.0], "yaw": 0.0}
    weights = {"track": 1.0, "pos": 1.0, "yaw": 0.5, "vel": 0.3, "smooth": 1e-3, "reg": 1e-5}
    params = bg.box2.initial_spline(10, bg.box2.NUM_WHEEL_DOFS, 0, "distance-aware",
                                    target["xy"], args.horizon_s, noise_std=0.0)
    sim = bg.make_sim(args.horizon_s, 0.08, ic, target, weights, 10, AdjointConfig())
    rng = np.random.default_rng(1234)
    draws = rng.standard_normal((args.n_draws, 2)) * args.sigma
    t0 = time.perf_counter()

    def L(theta, w=(0.0, 0.0)):
        return bg.loss_and_grad(sim, theta, w)[0]

    # hard adjoint at nominal (averaged over repeats: GPU atomics)
    g_nom = np.mean([bg.loss_and_grad(sim, params)[1].ravel() for _ in range(args.nominal_repeats)], 0)
    # adjoint at every draw -> the old referee
    g_draws = np.array([bg.loss_and_grad(sim, params, w)[1].ravel() for w in draws])
    g_avg = g_draws.mean(0)

    n = params.size
    R = np.linalg.qr(rng.standard_normal((n, args.n_random_dirs)))[0].T
    dirs = np.vstack([R, g_nom / np.linalg.norm(g_nom), g_avg / np.linalg.norm(g_avg)])
    names = [f"rand{i}" for i in range(args.n_random_dirs)] + ["hard_dir", "avg_dir"]

    def fd_dirs(w_list):
        """per-w directional FD values, shape (len(w_list), n_dirs)"""
        out = np.zeros((len(w_list), len(dirs)))
        for j, w in enumerate(w_list):
            for k, d in enumerate(dirs):
                dd = d.reshape(params.shape) * args.eps
                out[j, k] = (L(params + dd, w) - L(params - dd, w)) / (2 * args.eps)
        return out

    fd_nom_all = fd_dirs([(0.0, 0.0)] * args.nominal_repeats)
    fd_bun_all = fd_dirs(list(draws))
    fd_nom, fd_nom_se = fd_nom_all.mean(0), fd_nom_all.std(0, ddof=1) / np.sqrt(len(fd_nom_all))
    fd_bun, fd_bun_se = fd_bun_all.mean(0), fd_bun_all.std(0, ddof=1) / np.sqrt(len(fd_bun_all))

    def rel(a, b):
        return float(np.linalg.norm(a - b) / np.linalg.norm(b))

    res = {
        "args": vars(args),
        "wall_s": time.perf_counter() - t0,
        "dirs": names,
        "fd_nominal": fd_nom.tolist(), "fd_nominal_se": fd_nom_se.tolist(),
        "fd_bundled": fd_bun.tolist(), "fd_bundled_se": fd_bun_se.tolist(),
        "adj_nominal": (dirs @ g_nom).tolist(), "adj_avg": (dirs @ g_avg).tolist(),
        "referee_se_rel": float(np.linalg.norm(fd_bun_se) / np.linalg.norm(fd_bun)),
        "nominal_se_rel": float(np.linalg.norm(fd_nom_se) / np.linalg.norm(fd_nom)),
        "A_smoothing_gap": rel(fd_nom, fd_bun),
        "B_adjoint_error": rel(dirs @ g_nom, fd_nom),
        "C_hard_vs_bundled": rel(dirs @ g_nom, fd_bun),
        "D_oldref_vs_bundled": rel(dirs @ g_avg, fd_bun),
    }
    tag = f"ic_y={args.ic_y} sigma={args.sigma}"
    print(f"[{tag}] referee SE {res['referee_se_rel']:.3f}, nominal-FD SE {res['nominal_se_rel']:.3f}, {res['wall_s']:.0f}s")
    for k in ["A_smoothing_gap", "B_adjoint_error", "C_hard_vs_bundled", "D_oldref_vs_bundled"]:
        print(f"[{tag}] {k:22s} {res[k]:.3f}")
    print(f"[{tag}] per direction (FD nominal | FD bundled +- SE | adj nominal | adj avg):")
    for k, nm in enumerate(names):
        print(f"[{tag}]   {nm:8s} {fd_nom[k]:+.4f} | {fd_bun[k]:+.4f} +- {fd_bun_se[k]:.4f} | "
              f"{res['adj_nominal'][k]:+.4f} | {res['adj_avg'][k]:+.4f}")
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
