"""In-engine PCR iterations at the production budget (cap 16).

Left: median PCR iterations per Newton linear solve over the Newton solves of the last 80%
of steps. Right: median PCR iterations per simulation time step, i.e. summed over the
step's Newton solves (so it also reflects how many Newton iterations a solver needs).
Grouped by solver: Jacobi PCR, and DPCR on the joint/control rows, alone or plus the 8
contact rows with the largest strength of connection, each with E⁻¹ applied explicitly
or by triangular solves with the Cholesky factor; one bar per scene. "n/a": triangular
E⁻¹ does not apply (marv, k = 312, has no tile kernel). The dashed line is the cap. The
experiment itself is test_scripts/deflation/engine_dpcr.py (forward_budget); scenes:
engine_scenes.py.

Needs the CUDA device. Takes about 1 minute on an RTX 3090.

Run:
    python docs/deflation-study/latex-theory/figure_scripts/engine_iterations.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))   # repo root, for test_scripts

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import warp as wp
from _common import save_fig, variant_tick

from test_scripts.deflation.engine_dpcr import VARIANTS, forward_budget
from test_scripts.deflation.engine_scenes import SCENES

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#00b894", "#2b2b29", "#8a8980", "#e4e3dd"
CAP = 16


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def _panel(ax, results, key, fmt, rotation=0):
    x, w = np.arange(len(VARIANTS)), 0.26
    for k, (scene, color) in enumerate(zip(SCENES, (BLUE, ORANGE, AQUA))):
        for xi, v in zip(x + (k - 1) * (w + 0.02), VARIANTS):
            r = results[scene][v]
            if r is None:
                ax.text(xi, 0, "n/a", ha="center", va="bottom", rotation=90, fontsize=5.5, color=MUTED)
                continue
            ax.bar(xi, r[key], width=w, color=color, zorder=2,
                   label=SCENES[scene].label if v == next(iter(VARIANTS)) else None)
            ax.text(xi, r[key], fmt(r[key]), ha="center", va="bottom", fontsize=5.5, color=INK, rotation=rotation)
    ax.set_xticks(x, [variant_tick(v) for v in VARIANTS], fontsize=6.5)
    _style(ax)


def main():
    with wp.ScopedDevice("cuda:0"):
        results = {name: forward_budget(name) for name in SCENES}
    for scene, rows in results.items():
        for variant, r in rows.items():
            print(f"{scene:8s} {variant:26s} " + ("n/a" if r is None else
                  f"iters_p50 {r['iters_p50']:.3g}  at_cap {r['at_cap']:.3g}  step_iters_p50 "
                  f"{r['step_iters_p50']:.3g}  step_iters_mean {r['step_iters_mean']:.3g}  newton {r['newton_mean']:.3g}"))
    assert all(VARIANTS[v].max_iters == CAP for v in VARIANTS)

    plt.rcParams.update({"font.family": "serif", "font.size": 8})
    fig, (ax_solve, ax_step) = plt.subplots(1, 2, figsize=(6.3, 2.8))
    _panel(ax_solve, results, "iters_p50", lambda v: f"{v:g}")
    ax_solve.axhline(CAP, color=MUTED, lw=0.8, ls="--", zorder=1)
    ax_solve.text(len(VARIANTS) - 0.5, CAP + 0.3, f"cap {CAP}", ha="right", va="bottom", fontsize=6.5, color=MUTED)
    ax_solve.set_ylim(0, CAP + 3)
    ax_solve.set_yticks(range(0, CAP + 1, 4))
    ax_solve.set_ylabel("PCR iterations (median)")
    ax_solve.set_title("per Newton solve", fontsize=8)
    _panel(ax_step, results, "step_iters_p50", lambda v: f"{v:.0f}", rotation=90)
    ax_step.margins(y=0.12)
    ax_step.set_title("per time step (sum over its Newton solves)", fontsize=8)
    handles, labels = ax_solve.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    print(save_fig(fig, __file__))


if __name__ == "__main__":
    main()
