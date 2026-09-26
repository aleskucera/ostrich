"""How much does velocity-noise smoothing change the one-step dynamics, and where?

Simulates trajectories (as generate.py), classifies the transitions, and for a
subset per class computes smoothed labels with a large K. It reports, per
class and noise scale and per target group,
    effect = mean |smoothed - hard| / sd(hard over all transitions)
    noise  = mean sd_K / sqrt(K)   / sd(hard)   (remaining Monte Carlo error)
Classes:
    airborne  lowest point > 2 cm above the ground
    impact    touching, vertical velocity changes by > 0.3 m/s in the step
    turning   touching, |yaw rate| > 0.8 rad/s
    steady    the rest, touching

    PYTHONPATH=src python diag_smoothing.py --dt 0.02 --out results/diag_dt0.02.json
"""
import argparse
import dataclasses
import json
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import generate as G  # noqa: E402
import representation as R  # noqa: E402

GROUPS = {"dp": slice(0, 3), "dq": slice(3, 7), "dangle": slice(7, 10), "domega": slice(10, 13),
          "dv": slice(13, 16), "drate": slice(16, 19)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--num-trajectories", type=int, default=128)
    ap.add_argument("--k", type=int, default=512)
    ap.add_argument("--per-class", type=int, default=80)
    ap.add_argument("--scales", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    ap.add_argument("--label-batch-worlds", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = G.GenConfig(num_trajectories=a.num_trajectories, traj_len=int(round(a.seconds / a.dt)), dt=a.dt,
                      batch_worlds=a.num_trajectories, seed=a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    data, rb, _ = G.simulate_trajectories(cfg, gen)
    T, N = data["body_q"].shape[:2]
    flat = {k: v.reshape(T * N, *v.shape[2:]) for k, v in data.items()}
    s = R.generalized_state(flat["body_q"], flat["body_qd"], rb.axis)
    s1 = R.generalized_state(flat["next_body_q"], flat["next_body_qd"], rb.axis)
    hard = R.state_to_prediction(s, s1)
    sd_all = hard.std(0)

    low = G.lowest_point(rb, flat["body_q"])
    dvz = s1[:, 15] - s[:, 15]                      # world vertical COM velocity change
    yaw_rate = s[:, 12].abs()
    touching = low <= 0.02
    classes = {"airborne": ~touching,
               "impact": touching & (dvz > 0.3),
               "turning": touching & (dvz <= 0.3) & (yaw_rate > 0.8),
               "steady": touching & (dvz <= 0.3) & (yaw_rate <= 0.8)}
    counts = {k: int(v.sum()) for k, v in classes.items()}
    print(f"dt {a.dt}: {T * N} transitions, class counts {counts}", flush=True)

    picks = {}
    for k, m in classes.items():
        idx = torch.nonzero(m).flatten()
        picks[k] = idx[torch.randperm(len(idx), generator=gen)[: a.per_class]]
    sel = torch.cat(list(picks.values()))
    sub = {k: v[sel] for k, v in flat.items()}
    sd_base = torch.tensor([cfg.sigma_omega] * 3 + [cfg.sigma_v] * 3 + [cfg.sigma_rate] * 3, dtype=torch.float64)
    stepper = G.Stepper((a.label_batch_worlds // a.k) * a.k, a.dt)
    smooth, smooth_sd = G.smooth_labels(sub, s[sel], rb, stepper, a.k, a.scales, sd_base, gen)

    res = {"args": vars(a), "counts": counts, "sd_hard": sd_all.tolist(), "classes": {}}
    off = 0
    for k, idx in picks.items():
        n = len(idx)
        res["classes"][k] = {}
        for si, scale in enumerate(a.scales):
            eff = (smooth[si, off:off + n] - hard[sel][off:off + n]).abs().mean(0) / sd_all
            noise = (smooth_sd[si, off:off + n] / np.sqrt(a.k)).mean(0) / sd_all
            res["classes"][k][str(scale)] = {g: {"effect": float(eff[sl].mean()), "mc_noise": float(noise[sl].mean())}
                                             for g, sl in GROUPS.items()}
            line = "  ".join(f"{g} {eff[sl].mean():.3f}({noise[sl].mean():.3f})" for g, sl in GROUPS.items())
            print(f"  {k:8s} n={n:3d} scale {scale}: effect(mc noise) {line}", flush=True)
        off += n
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
