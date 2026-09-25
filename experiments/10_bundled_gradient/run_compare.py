"""Optimization comparison on the box-obstacle task (exp 3 box2 trial set):
does a bundled gradient optimize better than the hard adjoint?

Arms (same Adam, same init, same iterations; every arm uses the task solver
with FIXED iteration counts, see batched.task_configs):
  hard       the engine's adjoint (1 rollout + backward per iteration)
  fo         first-order bundled: mean adjoint over N_FO perturbed params
  zo         zeroth-order bundled, sigma fixed (N_ZO antithetic pairs, one batch)
  zo_anneal  zeroth-order, sigma annealed geometrically SIGMA0 -> SIGMA0/10

Writes results/compare/<arm>_trial<k>.json with the per-iteration loss at
theta (unperturbed), the best iterate and rollout counts. Grading of the
final plans is done by evaluate.py (deterministic CPU).

    PYTHONPATH=src python run_compare.py --arm zo --trials 0-24 [--iters 100]
"""
import argparse
import dataclasses
import json
import pathlib
import sys
import time

import numpy as np
import warp as wp

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import batched as B  # noqa: E402
from ostrich import LoggingConfig  # noqa: E402

box2 = B.box2
K, DOFS, HORIZON, DT = 10, box2.NUM_WHEEL_DOFS, 6.0, 0.08
LR, LR_MIN_RATIO, BETAS = 0.3, 0.2, (0.9, 0.999)
N_FO, N_ZO = 8, 16
SIGMA, SIGMA0 = 0.1, 0.3


def trial_task(k, seed_base=42):
    ic_perturb = {"xy": 0.1, "yaw_rad": np.deg2rad(5.0)}
    target_perturb = {"xy_center": (3.0, 0.0), "xy_jitter": 0.3, "yaw_rad": np.deg2rad(15.0)}
    rng = np.random.default_rng(seed_base)
    for _ in range(k + 1):
        ic, target = box2.sample_ic_target(rng, ic_perturb, target_perturb)
    params0 = box2.initial_spline(K, DOFS, seed_base + k + 1000, "constant", target["xy"], HORIZON, noise_std=0.2)
    return ic, target, params0


def make_hard_sim(ic, target):
    sim_cfg, rc, ec = B.task_configs(HORIZON, DT, fixed_iters=True)
    sim = box2.HelhestJuniorBoxFinalPoseOptimizer(sim_cfg, rc, ec, LoggingConfig(), ic_xy=ic["xy"], ic_yaw=ic["yaw"],
                                                   target_xy=target["xy"], target_yaw=target["yaw"],
                                                   weights=B.WEIGHTS, K=K)
    return sim


def adjoint(sim, params):
    sim.spline_params = params.copy()
    sim._apply_params(params)
    sim.diff_step()
    wp.synchronize()
    loss = float(sim.loss.numpy()[0])
    gv = sim.trajectory.joint_target_vel.grad.numpy()[:, 0, B.WHEELS]
    g = sim._contract(gv).copy()
    sim.trajectory.joint_target_vel.grad.zero_()
    sim.tape.zero()
    sim.loss.zero_()
    return loss, g


def run(arm, k, iters, out):
    ic, target, theta = trial_task(k)
    rng = np.random.default_rng(10_000 + k)
    adam = box2.SplineAdam(K=K, num_dofs=DOFS, lr=LR, lr_min_ratio=LR_MIN_RATIO, total_steps=iters, betas=BETAS)
    if arm in ("hard", "fo"):
        sim = make_hard_sim(ic, target)
    else:
        bb = B.BatchedBox(2 * N_ZO + 1, ic, target, horizon=HORIZON, dt=DT, K=K, fixed_iters=True)
    losses, sigmas, rollouts = [], [], 0
    best = (np.inf, theta.copy(), -1)
    t0 = time.perf_counter()
    for it in range(iters):
        if arm == "hard":
            loss, g = adjoint(sim, theta); rollouts += 1
        elif arm == "fo":
            loss, _ = adjoint(sim, theta)
            w = rng.standard_normal((N_FO, *theta.shape)) * SIGMA
            g = np.mean([adjoint(sim, theta + wi)[1] for wi in w], 0); rollouts += 1 + N_FO
        else:
            sigma = SIGMA if arm == "zo" else SIGMA0 * (0.1 ** (it / max(iters - 1, 1)))
            w = rng.standard_normal((N_ZO, *theta.shape)) * sigma
            L = bb.loss(*bb.rollout(np.concatenate([theta[None], theta + w, theta - w])))
            loss = float(L[0])
            g = np.einsum("n,nkd->kd", L[1:N_ZO + 1] - L[N_ZO + 1:], w) / (2 * N_ZO * sigma ** 2)
            rollouts += 2 * N_ZO + 1
            sigmas.append(sigma)
        losses.append(loss)
        if loss < best[0]:
            best = (loss, theta.copy(), it)
        theta = adam.step(theta, g)
    res = {"arm": arm, "trial": k, "ic": ic, "target": target, "iters": iters, "losses": losses, "sigmas": sigmas,
           "best_loss": best[0], "best_iter": best[2], "best_params": best[1].tolist(), "final_params": theta.tolist(),
           "rollouts": rollouts, "wall_s": time.perf_counter() - t0,
           "settings": {"N_FO": N_FO, "N_ZO": N_ZO, "SIGMA": SIGMA, "SIGMA0": SIGMA0, "LR": LR}}
    (out / f"{arm}_trial{k:02d}.json").write_text(json.dumps(res))
    print(f"{arm:9s} trial {k:2d}: loss {losses[0]:.4f} -> best {best[0]:.4f} (iter {best[2]}), "
          f"{rollouts} rollouts, {res['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["hard", "fo", "zo", "zo_anneal"])
    ap.add_argument("--trials", default="0-24")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--out", default=str(HERE / "results" / "compare"))
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.trials.split("-")) if "-" in a.trials else (int(a.trials),) * 2
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for k in range(lo, hi + 1):
        run(a.arm, k, a.iters, out)
