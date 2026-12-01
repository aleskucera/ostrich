"""In-engine GPU time per Newton iteration and per time step (engine analogue of Figure 3).

For one world, median over five states along the rollout. Stacked: the PCR solve and the
preconditioner phase (for DPCR: row selection, A Z, Cholesky factor of A_SS, L⁻¹ and, for
explicit E⁻¹, E⁻¹ itself, diag(A_F)), from the engine's per-component profiler, counting
only the Newton iterations the production step (with early exit) runs. Top row: per Newton
iteration (averaged over those iterations). Bottom row: per time step (summed over them);
the black tick is the whole engine.step (also linear system assembly, line search, ...),
timed as a CUDA graph of the production step; the numbers are setup + solve (top) and
the whole step (bottom). Variants as in engine_iterations.py; "n/a":
triangular E⁻¹ does not apply (marv). Each graph gets as many warm-up replays as timed
ones. (W = 64 was dropped on 2026-12-01: with the tracked MARV, k = 312 rows on the
per-column loop factorization, it took more than 12 minutes.) The experiment itself is
test_scripts/deflation/engine_dpcr.py (forward_time); scenes: engine_scenes.py.

Needs the CUDA device, with no other GPU job running. Takes about 8 minutes on an RTX 3090.

Run:
    python docs/deflation-study/latex-theory/figure_scripts/engine_time.py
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

from test_scripts.deflation.engine_dpcr import VARIANTS, forward_time
from test_scripts.deflation.engine_scenes import SCENES

BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#2b2b29", "#8a8980", "#e4e3dd"
ROWS = (("it", "ms per Newton iteration"), ("step", "ms per time step"))


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def main():
    with wp.ScopedDevice("cuda:0"):
        results = {name: forward_time(name) for name in SCENES}
    for scene, rows in results.items():
        for variant, r in rows.items():
            print(f"{scene:8s} {variant:26s} " + ("n/a" if r is None else
                  "  ".join(f"{k} {v:.3g}" for k, v in r.items())))

    plt.rcParams.update({"font.family": "serif", "font.size": 8})
    fig, axes = plt.subplots(len(ROWS), len(SCENES), figsize=(6.3, 4.6), squeeze=False)
    x = np.arange(len(VARIANTS))
    for row, (prefix, ylabel) in enumerate(ROWS):
        for col, scene in enumerate(SCENES):
            ax = axes[row, col]
            for xi, v in zip(x, VARIANTS):
                r = results[scene][v]
                if r is None:
                    ax.text(xi, 0, "n/a", ha="center", va="bottom", fontsize=6, color=MUTED)
                    continue
                solve, setup = r[f"{prefix}_cr_solve"], r[f"{prefix}_preconditioner"]
                ax.bar(xi, solve, width=0.6, color=BLUE, zorder=2)
                ax.bar(xi, setup, width=0.6, bottom=solve, color=ORANGE, zorder=2)
                label_y, label = solve + setup, solve + setup
                if prefix == "step":
                    ax.hlines(r["step_total"], xi - 0.35, xi + 0.35, color=INK, lw=1.2, zorder=3)
                    label_y, label = r["step_total"], r["step_total"]
                ax.text(xi, label_y, f"{label:.2f}", ha="center", va="bottom", fontsize=5.5, color=INK)
            ax.set_title(SCENES[scene].label, fontsize=8)
            ax.set_xticks(x, [variant_tick(v) for v in VARIANTS], fontsize=5.5)
            ax.margins(y=0.15)
            _style(ax)
        axes[row, 0].set_ylabel(ylabel)
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE),
               plt.Line2D([], [], color=INK, lw=1.2)]
    labels = ["PCR solve", "preconditioner / deflation setup", "whole engine step"]
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    print(save_fig(fig, __file__))


if __name__ == "__main__":
    main()
