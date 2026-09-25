"""Zeroth-order arms of the comparison with ALL trials in one GPU batch.

Same trials, init, Adam, rng streams and output format as run_compare.py
(zo / zo_anneal arms); each optimizer iteration is one MultiBox rollout of
n_trials * (2 N_ZO + 1) worlds.

    PYTHONPATH=src python run_zo_batched.py --arm zo [--trials 0-24] [--iters 100] [--sigma 0.1]
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import multibatch as MB  # noqa: E402
import run_compare as rc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["zo", "zo_anneal"])
    ap.add_argument("--trials", default="0-24")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--sigma", type=float, default=None, help="zo: fixed sigma; zo_anneal: start sigma")
    ap.add_argument("--n-zo", type=int, default=rc.N_ZO)
    ap.add_argument("--tag", default="", help="suffix for the arm name in outputs, e.g. _s0.3")
    ap.add_argument("--out", default=str(HERE / "results" / "compare"))
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.trials.split("-"))
    trials = list(range(lo, hi + 1))
    n, P = a.n_zo, 2 * a.n_zo + 1
    sigma0 = a.sigma if a.sigma is not None else (rc.SIGMA if a.arm == "zo" else rc.SIGMA0)
    arm_name = a.arm + a.tag
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)

    tasks = [rc.trial_task(k) for k in trials]
    ics = [ic for ic, _, _ in tasks for _ in range(P)]
    targets = [t for _, t, _ in tasks for _ in range(P)]
    mb = MB.MultiBox(ics, targets, horizon=rc.HORIZON, dt=rc.DT, K=rc.K)
    theta = np.array([p0 for _, _, p0 in tasks])                       # (n_trials, K, 3)
    rngs = [np.random.default_rng(10_000 + k) for k in trials]
    adams = [rc.box2.SplineAdam(K=rc.K, num_dofs=rc.DOFS, lr=rc.LR, lr_min_ratio=rc.LR_MIN_RATIO,
                                total_steps=a.iters, betas=rc.BETAS) for _ in trials]
    losses = [[] for _ in trials]; sigmas = []
    best = [(np.inf, theta[i].copy(), -1) for i in range(len(trials))]
    t0 = time.perf_counter()
    for it in range(a.iters):
        sigma = sigma0 if a.arm == "zo" else sigma0 * (0.1 ** (it / max(a.iters - 1, 1)))
        sigmas.append(sigma)
        W = np.array([r.standard_normal((n, rc.K, rc.DOFS)) * sigma for r in rngs])   # (n_trials, n, K, 3)
        batch = np.concatenate([theta[:, None], theta[:, None] + W, theta[:, None] - W], 1)  # (n_trials, P, K, 3)
        L = mb.loss(*mb.rollout(batch.reshape(-1, rc.K, rc.DOFS))).reshape(len(trials), P)
        for i in range(len(trials)):
            loss = float(L[i, 0]); losses[i].append(loss)
            if loss < best[i][0]:
                best[i] = (loss, theta[i].copy(), it)
            g = np.einsum("n,nkd->kd", L[i, 1:n + 1] - L[i, n + 1:], W[i]) / (2 * n * sigma ** 2)
            theta[i] = adams[i].step(theta[i], g)
        if it % 10 == 0 or it == a.iters - 1:
            print(f"iter {it:3d} sigma {sigma:.3f}: median loss {np.median(L[:, 0]):.4f} "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
    wall = time.perf_counter() - t0
    for i, k in enumerate(trials):
        ic, target, _ = tasks[i]
        res = {"arm": arm_name, "trial": k, "ic": ic, "target": target, "iters": a.iters, "losses": losses[i],
               "sigmas": sigmas, "best_loss": best[i][0], "best_iter": best[i][2],
               "best_params": best[i][1].tolist(), "final_params": theta[i].tolist(),
               "rollouts": a.iters * P, "wall_s": wall / len(trials), "wall_s_batch": wall,
               "settings": {"N_ZO": n, "sigma0": sigma0, "LR": rc.LR, "batched_trials": len(trials)}}
        (out / f"{arm_name}_trial{k:02d}.json").write_text(json.dumps(res))
    print(f"done: {len(trials)} trials x {a.iters} iters in {wall:.0f}s", flush=True)


if __name__ == "__main__":
    main()
