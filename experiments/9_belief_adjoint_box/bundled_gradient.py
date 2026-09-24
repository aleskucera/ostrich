"""Tier-1 belief-weighted adjoint on the helhest_junior box scene.

Question: does the adjoint with belief-weighted contact clamps (Phi(z)
branch probabilities under an injected position-noise width) reproduce the
BUNDLED gradient (Suh, Pang, Tedrake 2022: E_w[grad L(x0 + w)]) better than
the hard adjoint does, at the cost of a single forward/backward?

Setup (nominal task, fixed spline):
  * scene, loss and spline exactly as experiments/3_gradient_quality_box2
  * gradient w.r.t. the K x 3 wheel-velocity spline knots
  * referee: N draws of the initial chassis xy shifted by w ~ N(0, s^2 I2)
    (all bodies shifted rigidly), hard adjoint per draw, averaged
  * candidates at the nominal (unshifted) state: hard adjoint (sigma=0),
    belief adjoint with belief_sigma=(s, s, 0) for each s, and the legacy
    frozen + temperature blend (friction only) for reference.

The forward pass is identical in every arm; only the backward differs.
"""
import argparse
import dataclasses
import importlib.util
import json
import pathlib
import sys
import time

import numpy as np
import warp as wp

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ostrich import AdjointConfig, LoggingConfig  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "box2", ROOT / "experiments/3_gradient_quality_box2/optimize_ostrich.py")
box2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(box2)


def make_sim(horizon, dt, ic, target, weights, K, adjoint: AdjointConfig):
    sim_cfg, rc, ec = box2.make_configs(horizon, dt)
    ec = dataclasses.replace(ec, adjoint=adjoint)
    sim = box2.HelhestJuniorBoxFinalPoseOptimizer(
        sim_cfg, rc, ec, LoggingConfig(),
        ic_xy=ic["xy"], ic_yaw=ic["yaw"],
        target_xy=target["xy"], target_yaw=target["yaw"],
        weights=weights, K=K,
    )
    sim._q0_nominal = sim.states[0].body_q.numpy().copy()
    return sim


def loss_and_grad(sim, params, offset_xy=(0.0, 0.0)):
    q0 = sim._q0_nominal.copy()
    q0[:, 0] += offset_xy[0]
    q0[:, 1] += offset_xy[1]
    wp.copy(sim.states[0].body_q, wp.array(q0, dtype=wp.transform, device=sim.states[0].body_q.device))
    sim.spline_params = params.copy()
    sim._apply_params(sim.spline_params)
    sim.diff_step()
    wp.synchronize()
    loss = float(sim.loss.numpy()[0])
    grad_v = sim.trajectory.joint_target_vel.grad.numpy()[
        :, 0, box2.WHEEL_DOF_OFFSET:box2.WHEEL_DOF_OFFSET + box2.NUM_WHEEL_DOFS]
    grad_params = sim._contract(grad_v).copy()
    final_xy = sim.states[-1].body_q.numpy()[0, :2].copy()
    sim.trajectory.joint_target_vel.grad.zero_()
    sim.tape.zero()
    sim.loss.zero_()
    return loss, grad_params, final_xy


def averaged_grad(sim, params, repeats):
    """Mean gradient over `repeats` calls at the nominal state. The engine is
    run-to-run nondeterministic (atomics, chaotic contact): two identical
    calls differ by ~15 % in gradient, so every arm is averaged and its
    spread reported next to the referee's standard error."""
    gs, ls = [], []
    for _ in range(repeats):
        l, g, _ = loss_and_grad(sim, params)
        gs.append(g); ls.append(l)
    gs = np.array(gs)
    gm = gs.mean(0)
    spread = float(np.linalg.norm(gs.std(0, ddof=1)) / np.sqrt(repeats) / np.linalg.norm(gm))
    return gm, spread, float(np.mean(ls))


def compare(g, ref):
    g = g.ravel(); ref = ref.ravel()
    cos = float(g @ ref / (np.linalg.norm(g) * np.linalg.norm(ref) + 1e-30))
    rel = float(np.linalg.norm(g - ref) / (np.linalg.norm(ref) + 1e-30))
    return {"cos": cos, "rel_err": rel, "norm": float(np.linalg.norm(g))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.02, 0.05])
    ap.add_argument("--n-draws", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=8)
    ap.add_argument("--belief-scales", type=float, nargs="+", default=[1.0, 2.0])
    ap.add_argument("--horizon-s", type=float, default=4.0)
    ap.add_argument("--dt", type=float, default=0.08)
    ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--ic-y", type=float, default=0.0)
    ap.add_argument("--init-noise", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--w-track", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ic = {"xy": [0.0, args.ic_y], "yaw": 0.0}
    target = {"xy": [3.0, 0.0], "yaw": 0.0}
    weights = {"track": args.w_track, "pos": 1.0, "yaw": 0.5, "vel": 0.3, "smooth": 1e-3, "reg": 1e-5}
    params = box2.initial_spline(args.K, box2.NUM_WHEEL_DOFS, args.seed, "distance-aware",
                                 target["xy"], args.horizon_s, noise_std=args.init_noise)

    rng = np.random.default_rng(1234)
    out = {"args": vars(args), "ic": ic, "target": target, "params": params.tolist(), "arms": {}}

    # ---- hard adjoint sim: nominal gradient + referee draws ----
    hard = make_sim(args.horizon_s, args.dt, ic, target, weights, args.K, AdjointConfig())
    t0 = time.perf_counter()
    loss0, g_hard, xy0 = loss_and_grad(hard, params)
    t_step = time.perf_counter() - t0
    g_hard, hard_spread, loss0 = averaged_grad(hard, params, args.repeats)
    print(f"nominal: loss={loss0:.5f} |g|={np.linalg.norm(g_hard):.5f} spread/|g|={hard_spread:.3f} final_xy={xy0} ({t_step:.1f}s/step)", flush=True)
    out["nominal"] = {"loss": loss0, "final_xy": xy0.tolist(), "grad": g_hard.tolist()}
    out["arms"]["hard"] = {"grad": g_hard.tolist(), "spread": hard_spread}

    for s in args.sigmas:
        draws = rng.standard_normal((args.n_draws, 2)) * s
        gs, losses, xys = [], [], []
        t0 = time.perf_counter()
        for i, w in enumerate(draws):
            l, g, xy = loss_and_grad(hard, params, offset_xy=tuple(w))
            gs.append(g); losses.append(l); xys.append(xy)
            if (i + 1) % 16 == 0:
                print(f"  sigma={s}: draw {i+1}/{args.n_draws} ({time.perf_counter()-t0:.0f}s)", flush=True)
        gs = np.array(gs); losses = np.array(losses); xys = np.array(xys)
        g_ref = gs.mean(0)
        se = gs.std(0, ddof=1) / np.sqrt(args.n_draws)
        out.setdefault("referee", {})[str(s)] = {
            "grad_mean": g_ref.tolist(), "grad_se": se.tolist(),
            "se_rel": float(np.linalg.norm(se) / np.linalg.norm(g_ref)),
            "loss_mean": float(losses.mean()), "loss_sd": float(losses.std()),
            "loss_q": np.quantile(losses, [0.05, 0.5, 0.95]).tolist(),
            "final_xy_sd": xys.std(0).tolist(),
        }
        print(f"sigma={s}: referee |g|={np.linalg.norm(g_ref):.5f}  se/|g|={np.linalg.norm(se)/np.linalg.norm(g_ref):.3f}  "
              f"loss {losses.mean():.4f}+-{losses.std():.4f}  final-xy sd={xys.std(0)}", flush=True)
        print(f"   hard   : {compare(g_hard, g_ref)}", flush=True)
        out["arms"]["hard"][str(s)] = compare(g_hard, g_ref)

        # ---- belief-weighted adjoint at the nominal, width = scale * s ----
        for scale in args.belief_scales:
            bs = scale * s
            belief = make_sim(args.horizon_s, args.dt, ic, target, weights, args.K,
                              AdjointConfig(belief_sigma=(bs, bs, 0.0)))
            g_bel, sp, lb = averaged_grad(belief, params, args.repeats)
            r = compare(g_bel, g_ref); r["grad"] = g_bel.tolist(); r["spread"] = sp; r["loss"] = lb
            out["arms"][f"belief_x{scale}_{s}"] = r
            print(f"   belief x{scale} (w={bs:.3f}): cos={r['cos']:+.4f} rel_err={r['rel_err']:.4f} |g|={r['norm']:.5f} spread={sp:.3f} loss={lb:.5f}", flush=True)
            belief.close(); del belief

    # ---- legacy temperature blend (friction rows only) for reference ----
    legacy = make_sim(args.horizon_s, args.dt, ic, target, weights, args.K,
                      AdjointConfig(friction_linearization="frozen", soft_blending=True))
    g_leg, sp, _ = averaged_grad(legacy, params, args.repeats)
    out["arms"]["legacy_temperature"] = {"grad": g_leg.tolist(), "spread": sp}
    for s in args.sigmas:
        r = compare(g_leg, np.array(out["referee"][str(s)]["grad_mean"]))
        out["arms"]["legacy_temperature"][str(s)] = r
        print(f"legacy temperature blend vs referee sigma={s}: {r}", flush=True)
    legacy.close(); hard.close()

    if args.out:
        pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(args.out, "w"), indent=1)
        print("saved", args.out)


if __name__ == "__main__":
    main()
