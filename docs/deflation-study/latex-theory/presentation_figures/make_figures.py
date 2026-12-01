"""Presentation versions of the engine figures (Figs 4, 5, 6, 8 of main.tex), one plot per file.

Reads only data.json (next to this script): the numbers of the figure_scripts runs of
2026-12-01, see its "provenance". Nothing is measured here. Writes NAME.pdf and NAME.png:

    iterations_<scene>   median PCR iterations per Newton solve, cap 16 dashed
    time_<scene>         ms per time step: PCR solve, preconditioner/deflation setup, rest of
                         the step (assembly, line search, ...), stacked
    residual_<scene>     median relative residual ‖b − A x‖/‖b‖, PCR tolerance dashed
    adjoint_<scene>      median relative gradient error vs. dense adjoint solves
    adjoint_chain_fd     12-link chain, median gradient error vs. finite differences [%]

"n/a": triangular E⁻¹ does not apply (MARV, k = 312).

Run (from the repo root):
    .venv/bin/python docs/deflation-study/latex-theory/presentation_figures/make_figures.py
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "figure_scripts"))
from _common import variant_tick  # noqa: E402

BLUE, ORANGE, GREEN, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#9fd8a4", "#2b2b29", "#8a8980", "#e4e3dd"
SCENES = {"terrain": "Helhest, terrain", "chain": "12-link chain", "marv": "MARV, boulders"}
# Background of the frame around the plot area, one per scene: sand, lavender, light teal.
FRAME = {"terrain": "#f5e6c4", "chain": "#e2ddf3", "marv": "#d3ecec"}
FRAME_PAD = 0.2                # inches of frame added around the figure when saving
CAP, TOL = 16, 1e-5            # linear.max_iters and linear.tol of every variant (engine_dpcr.VARIANTS)
FIGSIZE = (4.2, 3.0)


def _axes(title, scene):
    plt.rcParams.update({"font.family": "serif", "font.size": 9})
    fig, ax = plt.subplots(figsize=FIGSIZE)
    fig.patch.set_facecolor(FRAME[scene])
    ax.set_facecolor("white")
    ax.set_title(title, fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    return fig, ax


def _ticks(ax, names):
    ax.set_xticks(np.arange(len(names)), [variant_tick(n) for n in names], fontsize=7.5)


def _na(ax, x):
    ax.text(x, 0.5, "n/a", ha="center", va="center", fontsize=8, color=MUTED, transform=ax.get_xaxis_transform())


def _save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        kwargs = {"metadata": {"Subject": "presentation_figures/make_figures.py from data.json"}} if ext == "pdf" else {"dpi": 200}
        fig.savefig(HERE / f"{name}.{ext}", facecolor=fig.get_facecolor(), bbox_inches="tight",
                    pad_inches=FRAME_PAD, **kwargs)
    plt.close(fig)
    print(HERE / f"{name}.png")


def iterations(scene, rows):
    fig, ax = _axes(SCENES[scene], scene)
    for x, (name, r) in enumerate(rows.items()):
        if r is None:
            _na(ax, x)
            continue
        ax.bar(x, r["iters_p50"], width=0.6, color=BLUE, zorder=2)
        ax.text(x, r["iters_p50"], f"{r['iters_p50']:g}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.axhline(CAP, color=MUTED, lw=0.8, ls="--", zorder=1)
    ax.text(len(rows) - 0.5, CAP + 0.3, f"cap {CAP}", ha="right", va="bottom", fontsize=7.5, color=MUTED)
    ax.set_ylim(0, CAP + 3)
    ax.set_yticks(range(0, CAP + 1, 4))
    ax.set_ylabel("PCR iterations per Newton solve\n(median)")
    _ticks(ax, list(rows))
    _save(fig, f"iterations_{scene}")


def time_per_step(scene, rows):
    fig, ax = _axes(SCENES[scene], scene)
    for x, (name, r) in enumerate(rows.items()):
        if r is None:
            _na(ax, x)
            continue
        solve, setup = r["step_cr_solve"], r["step_preconditioner"]
        rest = max(r["step_total"] - solve - setup, 0.0)
        ax.bar(x, solve, width=0.6, color=BLUE, zorder=2, label="PCR solve" if x == 0 else None)
        ax.bar(x, setup, width=0.6, bottom=solve, color=ORANGE, zorder=2,
               label="preconditioner / deflation setup" if x == 0 else None)
        ax.bar(x, rest, width=0.6, bottom=solve + setup, color=GREEN, zorder=2,
               label="rest of the time step" if x == 0 else None)
        ax.text(x, r["step_total"], f"{r['step_total']:.3g}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.margins(y=0.4)                                   # headroom for the legend
    ax.set_ylabel("ms per time step")
    _ticks(ax, list(rows))
    ax.legend(loc="upper right", frameon=False, fontsize=7)
    _save(fig, f"time_{scene}")


def residual(scene, rows):
    fig, ax = _axes(SCENES[scene], scene)
    for x, (name, r) in enumerate(rows.items()):
        if r is None:
            _na(ax, x)
            continue
        ax.bar(x, r["res_p50"], width=0.6, color=BLUE, zorder=2)
        ax.text(x, r["res_p50"], f"{r['res_p50']:.1e}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.axhline(TOL, color=MUTED, lw=0.8, ls="--", zorder=1, label="PCR tolerance 1e-5")
    ax.legend(loc="upper right", frameon=False, fontsize=7.5)
    ax.set_yscale("log")
    ax.set_ylim(1e-7, 1.0)
    ax.set_ylabel(r"relative residual $\|b - Ax\|/\|b\|$" + "\n(median)")
    _ticks(ax, list(rows))
    _save(fig, f"residual_{scene}")


def _median_bars(ax, names, med, fmt):
    for xi, v in enumerate(med):
        if v is None:
            _na(ax, xi)
            continue
        ax.bar(xi, v, width=0.6, color=BLUE, zorder=2)
        ax.text(xi, v, fmt(v), ha="center", va="bottom", fontsize=7.5, color=INK)
    _ticks(ax, names)


def adjoint(scene, rows):
    fig, ax = _axes(f"{SCENES[scene]}: vs. exact adjoint", scene)
    names = list(rows)
    med = [rows[n] and rows[n]["p50"] for n in names]
    _median_bars(ax, names, med, lambda v: f"{v:.0e}")
    ax.set_yscale("log")
    values = [v for v in med if v is not None]
    # whole decades, one more on top for the labels
    ax.set_ylim(10 ** np.floor(np.log10(min(values))), 10 ** (np.ceil(np.log10(max(values))) + 1))
    ax.set_ylabel("relative gradient error\n(median)")
    _save(fig, f"adjoint_{scene}")


def adjoint_chain_fd(rows):
    fig, ax = _axes(f"{SCENES['chain']}: vs. finite differences", "chain")
    names = list(rows)
    _median_bars(ax, names, [100 * rows[n]["p50"] for n in names], lambda v: f"{v:.1f}")
    ax.margins(y=0.12)
    ax.set_ylabel("relative gradient error [%]\n(median)")
    _save(fig, "adjoint_chain_fd")


def main():
    data = json.loads((HERE / "data.json").read_text())
    for scene in SCENES:
        iterations(scene, data["iterations"][scene])
        time_per_step(scene, data["time"][scene])
        residual(scene, data["residual"][scene])
        adjoint(scene, data["adjoint"][scene])
    adjoint_chain_fd(data["chain_fd"])


if __name__ == "__main__":
    main()
