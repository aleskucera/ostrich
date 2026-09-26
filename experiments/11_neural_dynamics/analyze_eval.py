"""Summarize eval_models.py output (<grid>/eval.json) for one or more grids.

One-step: 1 - R^2 against the model's own target (smoothed: minus the MC floor).
Rollouts: median-over-trajectories errors at a few steps against the own
reference rollout and against the hard simulator (averaged over seeds), and the
fraction of diverged trajectories at the last step.

    python analyze_eval.py results/grid1 results/hist10
"""
import json
import pathlib
import re
import sys
from collections import defaultdict

import numpy as np

ARMS = ("hard", "smooth1", "smooth2", "single1", "single2")
STEPS = (25, 50, 100)
METRICS = ("pos", "rot", "omega", "vel")


def own(arm):
    return "hard" if arm == "hard" else f"smooth_{arm[-1]}.0"


def ms(v, fmt="{:.4f}"):
    v = np.asarray(v)
    return f"{fmt.format(v.mean())}±{fmt.format(v.std())}"


def main(grids):
    for grid in grids:
        r = json.loads(pathlib.Path(grid, "eval.json").read_text())
        runs = defaultdict(lambda: defaultdict(list))
        for name, v in r["runs"].items():
            m = re.match(r"(\w+?)_n(\d+)_s(\d+)", name)
            runs[m.group(1)][int(m.group(2))].append(v)
        arms = [a for a in ARMS if a in runs]
        sizes = sorted({n for a in arms for n in runs[a]})
        print(f"===== {grid}")
        print("reference gaps (median), pos [m] / rot [rad] / omega [rad/s] / vel [m/s] at steps", STEPS)
        for k, v in r["reference_gaps"].items():
            print(f"  {k:20s} " + "  ".join(f"{m} " + ",".join(f"{v[m + '_median'][t]:.3f}" for t in STEPS) for m in METRICS))
        print("one-step 1-R^2 vs own target")
        for a in arms:
            print(f"  {a:8s} " + "  ".join(f"n={n}: " + ms([x["one_step"][own(a)]["all"] for x in runs[a][n]])
                                          for n in sizes if n in runs[a]))
        for ref in ("own", "hard"):
            print(f"rollout vs {ref} reference, at steps {STEPS}")
            for a in arms:
                for n in sizes:
                    if n not in runs[a]:
                        continue
                    rr = own(a) if ref == "own" else "hard"
                    cells = [f"{m} " + ",".join(f"{np.mean([x['rollout'][rr][m + '_median'][t] for x in runs[a][n]]):.3f}"
                                                for t in STEPS) for m in METRICS]
                    div = np.mean([x["rollout"][rr]["diverged"][STEPS[-1]] for x in runs[a][n]])
                    print(f"  {a:8s} n={n:6d}  " + "  ".join(cells) + f"  diverged {div:.2f}")


if __name__ == "__main__":
    main(sys.argv[1:])
