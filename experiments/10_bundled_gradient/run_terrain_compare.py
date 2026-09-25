"""Terrain traversal: hard adjoint vs zeroth-order bundled gradient.

Per seed: the original optimizer (settled, target episode run, paper-batch
task) provides start, target and init params. Same Adam (optimize.SplineAdam,
cosine lr 0.1 -> 0.01) and iterations for every arm.
  hard       the engine's adjoint through the original single-world simulator
  zo         zeroth-order, sigma fixed, N antithetic pairs, one MultiTerrain batch
  zo_anneal  zeroth-order, sigma annealed sigma0 -> sigma0/10
GPU rollouts on terrain are nondeterministic (~13% loss), so every plan
(init, best-by-RMSE, final) is graded as the mean over EVAL_REPS identical
worlds.

    PYTHONPATH=src python run_terrain_compare.py --arm zo --seeds 0-9
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import terrain_multi as TM  # noqa: E402
import zo_estimators as Z  # noqa: E402

EVAL_REPS = 16


def grade(mt_eval, params):
    L, R = mt_eval.loss_rmse(*mt_eval.rollout(np.stack([params] * mt_eval.N)))
    return {"loss_mean": float(L.mean()), "loss_sd": float(L.std()), "rmse_mean": float(R.mean()),
            "rmse_sd": float(R.std())}


def run(arm, seed, iters, sigma0, n, out, dirs="iid", agg="plain", tag=""):
    sim = TM.make_task(seed)
    theta = sim.spline_params.copy()
    init = theta.copy()
    adam = TM.TT.SplineAdam(K=sim.K, num_dofs=TM.TT.NUM_WHEEL_DOFS, lr=TM.TASK["lr"],
                            lr_min_ratio=TM.TASK["lr_min_ratio"], total_steps=iters)
    rng = np.random.default_rng(20_000 + seed)
    if arm != "hard":
        mt = TM.MultiTerrain(seed, 2 * n + 1, sim)
    losses, rmses, sigmas = [], [], []
    best = (np.inf, theta.copy(), -1)
    t0 = time.perf_counter()
    for it in range(iters):
        if arm == "hard":
            loss, g, rmse = TM.hard_loss_grad(sim, theta)
        else:
            sigma = sigma0 if arm == "zo" else sigma0 * (0.1 ** (it / max(iters - 1, 1)))
            sigmas.append(sigma)
            eps = Z.directions(rng, n, sim.K, TM.TT.NUM_WHEEL_DOFS, dirs)
            poses, u = mt.rollout(np.concatenate([theta[None], theta + sigma * eps, theta - sigma * eps]))
            L, R = mt.loss_rmse(poses, u)
            lt = mt.step_losses(poses, u)
            loss, rmse = float(L[0]), float(R[0])
            g = Z.estimate(lt[:, 1:n + 1], lt[:, n + 1:], eps, sigma, agg, sim.W)
        losses.append(loss); rmses.append(rmse)
        if rmse < best[0]:
            best = (rmse, theta.copy(), it)
        theta = adam.step(theta, g)
    wall = time.perf_counter() - t0
    mt_eval = TM.MultiTerrain(seed, EVAL_REPS, sim)
    arm = arm + tag
    res = {"arm": arm, "seed": seed, "dirs": dirs, "agg": agg, "iters": iters, "sigma0": sigma0, "n_pairs": n, "losses": losses,
           "rmses": rmses, "sigmas": sigmas, "best_iter": best[2], "best_rmse_seen": best[0],
           "best_params": best[1].tolist(), "final_params": theta.tolist(), "wall_s": wall,
           "rollouts": iters * (1 if arm == "hard" else 2 * n + 1),
           "eval": {"init": grade(mt_eval, init), "best": grade(mt_eval, best[1]), "final": grade(mt_eval, theta)}}
    (out / f"{arm}_seed{seed:02d}.json").write_text(json.dumps(res))
    e = res["eval"]
    print(f"{arm:9s} seed {seed:2d}: RMSE init {e['init']['rmse_mean']:.3f} -> best {e['best']['rmse_mean']:.3f} "
          f"final {e['final']['rmse_mean']:.3f} (eval means over {EVAL_REPS}); {wall:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["hard", "zo", "zo_anneal"])
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--sigma", type=float, default=0.3)
    ap.add_argument("--n-zo", type=int, default=16)
    ap.add_argument("--dirs", default="iid", choices=["iid", "orth"])
    ap.add_argument("--agg", default="plain", choices=["plain", "causal"])
    ap.add_argument("--tag", default="", help="suffix for the arm name in outputs")
    ap.add_argument("--seed-list", default=None, help="comma-separated seeds, overrides --seeds")
    ap.add_argument("--out", default=str(HERE / "results" / "terrain"))
    a = ap.parse_args()
    if a.seed_list:
        seeds = [int(x) for x in a.seed_list.split(",")]
    else:
        lo, hi = (int(x) for x in a.seeds.split("-")); seeds = range(lo, hi + 1)
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for s in seeds:
        run(a.arm, s, a.iters, a.sigma, a.n_zo, out, a.dirs, a.agg, a.tag)
