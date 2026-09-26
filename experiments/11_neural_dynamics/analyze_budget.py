"""Summarize the budget-matched grid (runs/budget/<arm>_B<budget>_s<seed>, eval.json from
eval_models.py). Rows: how the simulator budget was spent (hard labels, single noisy
copies, K-copy smoothed labels); columns: the budget in simulator steps.

Tables (mean +- sd over seeds):
    1 - R^2 vs the smoothed test labels (scale 1, minus the MC floor)
    1 - R^2 vs the hard test labels
    median position error at step 100 of the rollout, vs the smoothed and the hard reference

    python analyze_budget.py results/budget
"""
import json
import pathlib
import re
import sys
from collections import defaultdict

import numpy as np

ARMS = ("hard", "single", "K4", "K16", "K64", "K256")


def main(grid):
    r = json.loads(pathlib.Path(grid, "eval.json").read_text())
    runs = defaultdict(lambda: defaultdict(list))
    for name, v in r["runs"].items():
        m = re.match(r"(\w+?)_B(\d+)_s(\d+)", name)
        runs[m.group(1)][int(m.group(2))].append(v)
    budgets = sorted({b for a in runs for b in runs[a]})
    tables = {
        "one-step 1-R^2 vs SMOOTHED test labels": lambda x: x["one_step"]["smooth_1.0"]["all"],
        "one-step 1-R^2 vs HARD test labels": lambda x: x["one_step"]["hard"]["all"],
        "rollout median position error at step 100 [m] vs SMOOTHED reference": lambda x: x["rollout"]["smooth_1.0"]["pos_median"][100],
        "rollout median position error at step 100 [m] vs HARD reference": lambda x: x["rollout"]["hard"]["pos_median"][100],
    }
    for title, f in tables.items():
        print(f"\n{title}")
        print(f"  {'budget':8s} " + " ".join(f"{b:>16,d}" for b in budgets))
        for a in ARMS:
            if a in runs:
                cells = [f"{np.mean(v):8.4f}±{np.std(v):6.4f}" if (v := [f(x) for x in runs[a].get(b, [])]) else f"{'-':>16s}"
                         for b in budgets]
                print(f"  {a:8s} " + " ".join(cells))


if __name__ == "__main__":
    main(sys.argv[1])
