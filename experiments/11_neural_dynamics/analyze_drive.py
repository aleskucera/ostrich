"""Summarize the driving grid (runs/drive/<name>_s<seed>, eval.json): one-step 1 - R^2 on
the driving test set and 10 s rollouts against the hard simulator (median over the
test trajectories, averaged over seeds; diverged = position error above 5 m).

    python analyze_drive.py results/drive
"""
import json
import pathlib
import re
import sys
from collections import defaultdict

import numpy as np

STEPS = (50, 100, 250, 500)
ORDER = ("iid-nerd", "iid-large", "terrain30-nerd", "drive-nerd", "drive-large", "drive-large-200k", "mix-large")


def main(grid):
    r = json.loads(pathlib.Path(grid, "eval.json").read_text())
    runs = defaultdict(list)
    for name, v in r["runs"].items():
        runs[re.match(r"(.+)_s\d+$", name).group(1)].append(v)
    names = [n for n in ORDER if n in runs] + sorted(set(runs) - set(ORDER))
    steps = [t for t in STEPS if t < len(next(iter(runs.values()))[0]["rollout"]["hard"]["pos_median"])]
    print("one-step 1-R^2 vs the hard labels (mean over seeds)")
    for n in names:
        v = [x["one_step"]["hard"]["all"] for x in runs[n]]
        print(f"  {n:18s} {np.mean(v):.4f} +- {np.std(v):.4f}")
    for m, unit in (("pos", "m"), ("rot", "rad"), ("vel", "m/s")):
        print(f"\nrollout median {m} error [{unit}] vs the hard simulator at steps {steps} (x 0.02 s)")
        for n in names:
            cells = "  ".join(f"{np.mean([x['rollout']['hard'][m + '_median'][t] for x in runs[n]]):7.3f}" for t in steps)
            div = np.mean([x["rollout"]["hard"]["diverged"][steps[-1]] for x in runs[n]])
            print(f"  {n:18s} {cells}   diverged {div:.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
