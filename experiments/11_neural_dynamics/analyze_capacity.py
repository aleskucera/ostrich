"""Summarize the capacity grid (runs/capacity/<arm>_<size>_s<seed>, eval.json): at a fixed
4M-step budget, one-step 1 - R^2 of each arm against its own target, the smoothed
labels and the hard labels, per MLP size (mean +- sd over seeds).

    python analyze_capacity.py results/capacity
"""
import json
import pathlib
import re
import sys
from collections import defaultdict

import numpy as np

ARMS = ("hard", "single", "K4")
SIZES = ("tiny", "small", "nerd", "large")


def main(grid):
    r = json.loads(pathlib.Path(grid, "eval.json").read_text())
    runs = defaultdict(lambda: defaultdict(list))
    for name, v in r["runs"].items():
        m = re.match(r"(\w+?)_([a-z]+)_s(\d+)", name)
        runs[m.group(1)][m.group(2)].append(v)
    tables = {
        "vs OWN target": lambda a, x: x["one_step"]["hard" if a == "hard" else "smooth_1.0"]["all"],
        "vs SMOOTHED test labels": lambda a, x: x["one_step"]["smooth_1.0"]["all"],
        "vs HARD test labels": lambda a, x: x["one_step"]["hard"]["all"],
    }
    for title, f in tables.items():
        print(f"\none-step 1-R^2 {title}")
        print(f"  {'size':8s} " + " ".join(f"{s:>16s}" for s in SIZES))
        for a in ARMS:
            cells = [f"{np.mean(v):8.4f}±{np.std(v):6.4f}" if (v := [f(a, x) for x in runs[a].get(s, [])]) else f"{'-':>16s}"
                     for s in SIZES]
            print(f"  {a:8s} " + " ".join(cells))


if __name__ == "__main__":
    main(sys.argv[1])
