"""Gradient quality of zeroth-order estimator variants on terrain.

At a plan theta (init, or the zo run's final params) on a seed: a reference
bundled gradient from N_REF antithetic pairs (iid, plain; its two halves give
the reference's own noise), then each variant (directions x aggregation) at
n = 4/8/16 pairs, REPS repeats, cosine and relative error to the reference.
All rollouts are packed into batches of BATCH worlds.

    PYTHONPATH=src python probe_terrain_zo.py <seed> [<seed> ...]
"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import terrain_multi as TM  # noqa: E402
import zo_estimators as Z  # noqa: E402

SIGMA, N_REF, REPS, BATCH = 0.3, 128, 12, 256
NS = (4, 8, 16)
VARIANTS = [(k, a) for k in ("iid", "orth") for a in ("plain", "causal")]


def lt_for(mt, thetas):
    """Per-step losses (T+1, len(thetas)) for any number of plans, in BATCH-world chunks."""
    out = []
    for i in range(0, len(thetas), BATCH):
        chunk = thetas[i:i + BATCH]
        pad = np.concatenate([chunk, np.repeat(chunk[:1], BATCH - len(chunk), 0)]) if len(chunk) < BATCH else chunk
        out.append(mt.step_losses(*mt.rollout(pad))[:, :len(chunk)])
    return np.concatenate(out, 1)


def probe(seed, rng):
    sim = TM.make_task(seed)
    mt = TM.MultiTerrain(seed, BATCH, sim)
    W, K, D = sim.W, sim.K, TM.TT.NUM_WHEEL_DOFS
    plans = {"init": sim.spline_params.copy()}
    zf = HERE / "results" / "terrain" / f"zo_seed{seed:02d}.json"
    if zf.exists():
        plans["zo_final"] = np.asarray(json.loads(zf.read_text())["final_params"])
    results = {}
    for name, theta in plans.items():
        # reference: iid plain with N_REF pairs, two halves for its own noise
        eps = Z.directions(rng, N_REF, K, D, "iid")
        lt = lt_for(mt, np.concatenate([theta + SIGMA * eps, theta - SIGMA * eps]))
        lp, lm = lt[:, :N_REF], lt[:, N_REF:]
        ref = Z.estimate(lp, lm, eps, SIGMA, "plain")
        h = N_REF // 2
        ha = Z.estimate(lp[:, :h], lm[:, :h], eps[:h], SIGMA, "plain")
        hb = Z.estimate(lp[:, h:], lm[:, h:], eps[h:], SIGMA, "plain")
        cos = lambda a, b: float(a.ravel() @ b.ravel() / (np.linalg.norm(a) * np.linalg.norm(b)))
        rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
        res = {"ref_half_cos": cos(ha, hb), "variants": {}}
        # all variant samples in one pass: for each kind, n and rep draw directions
        jobs, thetas = [], []
        for kind in ("iid", "orth"):
            for n in NS:
                for r in range(REPS):
                    e = Z.directions(rng, n, K, D, kind)
                    jobs.append((kind, n, e, len(thetas)))
                    thetas.extend(list(theta + SIGMA * e) + list(theta - SIGMA * e))
        lt = lt_for(mt, np.array(thetas))
        for kind, n, e, i0 in jobs:
            lp, lm = lt[:, i0:i0 + n], lt[:, i0 + n:i0 + 2 * n]
            for agg in ("plain", "causal"):
                g = Z.estimate(lp, lm, e, SIGMA, agg, W)
                res["variants"].setdefault(f"{kind}+{agg}", {}).setdefault(str(n), []).append((cos(g, ref), rel(g, ref)))
        results[name] = res
        line = " | ".join(f"{v}: " + " ".join(f"N{n}={np.mean([c for c, _ in res['variants'][v][str(n)]]):+.2f}"
                                                for n in NS) for v in res["variants"])
        print(f"seed {seed} {name:8s} ref half-cos {res['ref_half_cos']:+.2f} || {line}", flush=True)
    (HERE / "results" / "terrain_probe").mkdir(parents=True, exist_ok=True)
    (HERE / "results" / "terrain_probe" / f"seed{seed:02d}.json").write_text(json.dumps(results))


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    for s in sys.argv[1:]:
        probe(int(s), rng)
