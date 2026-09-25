"""Grade the plans from run_compare.py deterministically on CPU.

Per result file: one CPU batch of 1 + M worlds running the best params,
world 0 from the nominal start, worlds 1..M from starts shifted rigidly by
N(0, SHIFT^2) in xy (same draws for every arm). Also grades the trial's
initial params as the baseline. Success = task criterion (final position
error < 0.2 m and terminal speed < 0.3 m/s).

    python evaluate.py grade <chunk> <n_chunks>   # CPU workers
    python evaluate.py summary
"""
import json
import pathlib
import sys

import numpy as np

MODE = sys.argv[1]
if MODE == "grade":
    import warp as wp
    wp.set_device("cpu")
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
R = HERE / "results" / "compare"
E = HERE / "results" / "eval"
M, SHIFT = 16, 0.03


def grade(chunk, n_chunks):
    import batched as B
    import run_compare as rc
    E.mkdir(parents=True, exist_ok=True)
    files = sorted(R.glob("*_trial*.json"))
    jobs = [(f, "best_params") for f in files]
    jobs += [(f, "initial") for f in files if f.name.startswith("hard_")]   # one baseline per trial
    for f, which in jobs[chunk::n_chunks]:
        out = E / (f"initial_trial{f.stem.split('_trial')[1]}.json" if which == "initial" else f"{f.stem}.json")
        if out.exists():
            continue
        r = json.loads(f.read_text())
        k = r["trial"]
        ic, target, params0 = rc.trial_task(k)
        params = params0 if which == "initial" else np.asarray(r["best_params"])
        shifts = np.vstack([np.zeros((1, 2)), np.random.default_rng(500 + k).standard_normal((M, 2)) * SHIFT])
        bb = B.BatchedBox(M + 1, ic, target, fixed_iters=True)
        poses, u = bb.rollout(np.stack([params] * (M + 1)), ic_offsets=shifts)
        L = bb.loss(poses, u)
        pe, sp, ok = bb.metrics(poses)
        res = {"file": f.name, "which": which, "trial": k, "arm": "initial" if which == "initial" else r["arm"],
               "nominal": {"loss": float(L[0]), "pos_err": float(pe[0]), "speed": float(sp[0]), "success": bool(ok[0])},
               "robust": {"mean_loss": float(L[1:].mean()), "success_rate": float(ok[1:].mean()),
                          "mean_pos_err": float(pe[1:].mean())}}
        out.write_text(json.dumps(res))
        print(f"{out.name}: nominal loss {L[0]:.4f} success {ok[0]}, robust success {ok[1:].mean():.2f}", flush=True)


def summary():
    rows = [json.loads(p.read_text()) for p in sorted(E.glob("*.json"))]
    arms = ["initial", "hard", "fo", "zo", "zo_anneal"]
    train = {a: [json.loads(p.read_text()) for p in sorted(R.glob(f"{a}_trial*.json"))] for a in arms[1:]}
    print(f"{'arm':10s} {'n':>3s} | {'nominal loss (median)':>21s} {'success':>8s} | "
          f"{'robust loss (median)':>20s} {'robust success':>14s} | {'rollouts/trial':>14s} {'wall/trial':>10s}")
    for a in arms:
        rs = [r for r in rows if r["arm"] == a]
        if not rs:
            continue
        nl = np.median([r["nominal"]["loss"] for r in rs])
        ns = np.mean([r["nominal"]["success"] for r in rs])
        rl = np.median([r["robust"]["mean_loss"] for r in rs])
        rsu = np.mean([r["robust"]["success_rate"] for r in rs])
        ro = np.mean([t["rollouts"] for t in train.get(a, [])]) if a in train else 0
        wa = np.mean([t["wall_s"] for t in train.get(a, [])]) if a in train else 0
        print(f"{a:10s} {len(rs):3d} | {nl:21.4f} {ns:8.2f} | {rl:20.4f} {rsu:14.2f} | {ro:14.0f} {wa:9.0f}s")
    # paired comparison against hard (same trials)
    by = {(r["arm"], r["trial"]): r for r in rows}
    for a in ["fo", "zo", "zo_anneal"]:
        pairs = [(by[("hard", k)], by[(a, k)]) for k in range(25) if ("hard", k) in by and (a, k) in by]
        if not pairs:
            continue
        better = np.mean([b["nominal"]["loss"] < h["nominal"]["loss"] for h, b in pairs])
        rbetter = np.mean([b["robust"]["mean_loss"] < h["robust"]["mean_loss"] for h, b in pairs])
        print(f"{a:9s} vs hard, paired over {len(pairs)} trials: lower nominal loss in {better:.0%}, "
              f"lower robust loss in {rbetter:.0%}")


if __name__ == "__main__":
    if MODE == "grade":
        grade(int(sys.argv[2]), int(sys.argv[3]))
    else:
        summary()
