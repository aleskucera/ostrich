"""Learning curves from a train.py grid (runs/<grid>/<arm>_n<N>_s<seed>/result.json).

Error of each arm against its OWN target, normalized by the hard test targets'
spread (squared, averaged over components):
    hard        vs the hard test labels
    smoothS     vs the smoothed test labels (scale S), minus their Monte Carlo floor
    singleS     vs the same smoothed labels (it should learn the average), minus the floor
Also shown: every arm against the hard labels, and the per-group errors at the
largest training size.

    python analyze_grid.py runs/grid1
"""
import json
import pathlib
import re
import sys
from collections import defaultdict

import numpy as np

GROUPS = ["dp", "dq", "dangle", "domega", "dv", "drate"]


def own_ref(arm):
    if arm == "hard":
        return "hard", None
    s = arm[-1] + ".0"
    return f"smooth_{s}", f"mc_floor_{s}"


def main(grid):
    rows = defaultdict(lambda: defaultdict(list))        # arm -> n -> list of final test dicts
    for p in sorted(pathlib.Path(grid).glob("*/result.json")):
        m = re.match(r"(\w+?)_n(\d+)_s(\d+)", p.parent.name)
        rows[m.group(1)][int(m.group(2))].append(json.loads(p.read_text())["final"])
    arms = [a for a in ("hard", "smooth1", "smooth2", "single1", "single2") if a in rows]
    sizes = sorted({n for a in arms for n in rows[a]})

    def err(test, arm, group="all"):
        ref, floor = own_ref(arm)
        e = test[ref][group] - (test[floor][group] if floor else 0.0)
        return e

    print("normalized MSE vs OWN target (smoothed: minus MC floor), mean +- sd over seeds")
    print(f"{'arm':9s} " + " ".join(f"{'n=' + str(n):>17s}" for n in sizes))
    for a in arms:
        cells = []
        for n in sizes:
            v = [err(t, a) for t in rows[a].get(n, [])]
            cells.append(f"{np.mean(v):8.4f} +-{np.std(v):6.4f}" if v else f"{'-':>17s}")
        print(f"{a:9s} " + " ".join(cells))

    print("\nnormalized MSE vs the HARD test labels")
    for a in arms:
        cells = [f"{np.mean([t['hard']['all'] for t in rows[a][n]]):17.4f}" if n in rows[a] else f"{'-':>17s}" for n in sizes]
        print(f"{a:9s} " + " ".join(cells))

    nmax = sizes[-1]
    print(f"\nper group at n={nmax}, vs own target (smoothed minus floor)")
    print(f"{'arm':9s} " + " ".join(f"{g:>9s}" for g in GROUPS))
    for a in arms:
        if nmax in rows[a]:
            print(f"{a:9s} " + " ".join(f"{np.mean([err(t, a, g) for t in rows[a][nmax]]):9.4f}" for g in GROUPS))
    print(f"\nMC floor of the smoothed test labels: " +
          ", ".join(f"scale {s}: {rows[arms[0]][nmax][0][f'mc_floor_{s}.0']['all']:.4f}" for s in ("1", "2")
                    if f"mc_floor_{s}.0" in rows[arms[0]][nmax][0]))


if __name__ == "__main__":
    main(sys.argv[1])
