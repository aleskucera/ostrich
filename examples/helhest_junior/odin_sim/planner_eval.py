"""Score helhest_stack's planner with OSTRICH as the ground-truth robot.

`demos/eval.py` in helhest_stack drives a `WarpDriver` -- the planner's own
forward model, B=1. That measures the planner against the physics it already
believes, so it cannot show a plan->real gap. This swaps in the ostrich engine
as the executed vehicle and leaves everything else identical.

Identical is the point: this module IMPORTS eval.evaluate and rebinds only the
name `WarpDriver` inside it. MPPI, the cost-to-go routing, the terminal dock,
the goal test, the frame budget and the scoring all stay byte-for-byte the code
that produced the WarpDriver baseline, so the two numbers are comparable and a
difference is attributable to the vehicle rather than to the harness.

    python -m examples.helhest_junior.odin_sim.planner_eval --stress
    python -m examples.helhest_junior.odin_sim.planner_eval --world pocket

TWO DELIBERATE DIFFERENCES, both reported rather than hidden:

1. `clear` is redefined. WarpDriver's clear comes out of its own settle solve.
   Ostrich has no equivalent scalar, and the contact buffers CANNOT be read --
   touching rigid_contact_count segfaults once the step is replayed from a CUDA
   graph (see contact_probe.py). So clear here is the analytic distance from the
   chassis footprint to the world's obstacle boxes: negative means the hull is
   inside a wall. The eval loop's `clear < 0.05` therefore counts frames within
   5 cm of a wall. Same spirit, different scale -- do not compare the `contacts`
   column across drivers without reading this note.

2. Geometry is the solid-obstacle build, not the rasterised heightmap: ostrich
   gets ground_only(hm) + boxes, which is what the sim is tuned for and what
   tests/test_world_obstacles.py proves matches the planner's grid.
"""

from __future__ import annotations

import argparse
import importlib.util
import pathlib
import sys
from types import SimpleNamespace

import numpy as np

STACK = pathlib.Path("/local/kuceral4/projects/helhest_stack")

# helhest's control timestep. The driver must advance exactly this much per step().
from helhest import dynamics  # noqa: E402
from helhest import worlds as W  # noqa: E402
from helhest.model import euler_zyx  # noqa: E402

from examples.helhest_junior.odin_sim.footprint import clearance  # noqa: E402
from examples.helhest_junior.odin_sim.sim import build_sim  # noqa: E402

OSTRICH_DT = 0.02  # divides DT=0.1 exactly -> 5 substeps per control frame

class OstrichDriver:
    """WarpDriver's interface, backed by the ostrich engine.

    Only three members are used by eval.evaluate: `step`, `render_state`, `clear`.
    """

    def __init__(self, hm, mu, init_pose=(0.0, 0.0, 0.0), device="cuda", **_ignored):
        world = _CURRENT_WORLD
        if world is None:
            raise RuntimeError("set_world() must be called before constructing OstrichDriver")
        self.boxes = W.OBSTACLES[world]

        self.sim = build_sim(
            world=world,
            dt=OSTRICH_DT,
            terrain_mu=float(np.mean(np.asarray(mu.H))),
            viewer=_VIEWER,
            use_cuda_graph=True,
        )
        self._t = 0.0  # sim clock, for the viewer only
        # The sim spawns at the world's own start; eval passes the same tuple.
        sx, sy, syaw = self.sim.start
        assert np.allclose([sx, sy, syaw], np.asarray(init_pose, float), atol=1e-9), (
            f"init_pose {init_pose} != sim start {self.sim.start}"
        )

        self.substeps = int(round(dynamics.DT / OSTRICH_DT))
        assert abs(self.substeps * OSTRICH_DT - dynamics.DT) < 1e-12

        # Settle at rest, as WarpDriver does on frame 0.
        self.sim.set_wheel_command(np.zeros(3, np.float32))
        self.sim.step_many(int(round(1.0 / OSTRICH_DT)))
        self.resid = 0.0
        self._refresh()

    def _refresh(self):
        st = self.sim.read_state()
        q = st.body_q[0]
        self.pos = np.asarray(q[:3], np.float64)
        x, y, z, w = (float(v) for v in q[3:7])
        self.yaw = float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
        self.pitch = float(np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
        self.roll = float(np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))

        # clear = how far the chassis hull is from the nearest obstacle box.
        self.clear = clearance(self.pos[0], self.pos[1], self.yaw, self.boxes)
        self.alpha = 1.0

    def step(self, target_wheel_omega):
        self.sim.set_wheel_command(np.asarray(target_wheel_omega, np.float32).reshape(3))
        self.sim.step_many(self.substeps)
        self._t += dynamics.DT
        if _VIEWER:
            # step_many does not draw; OdinSim keeps rendering a separate call.
            self.sim.render(self._t)
        self._refresh()

    def render_state(self):
        return SimpleNamespace(
            x=float(self.pos[0]),
            y=float(self.pos[1]),
            yaw=self.yaw,
            alpha=self.alpha,
            valid=bool(self.clear >= 0.0 and np.isfinite(self.pos).all()),
            place={
                "z": float(self.pos[2]),
                "R": euler_zyx(self.yaw, self.pitch, self.roll),
                "pitch": self.pitch,
                "roll": self.roll,
            },
        )


_CURRENT_WORLD: str | None = None
_VIEWER = False


def _load_eval_module():
    """Import helhest_stack's demos/eval.py by path (it is a script, not a package)."""
    path = STACK / "demos" / "eval.py"
    if not path.is_file():
        sys.exit(f"ERROR: cannot find {path}")
    spec = importlib.util.spec_from_file_location("_helhest_eval", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _summarise(worlds, runs, n_repeat):
    """Aggregate `n_repeat` passes into a per-world mean +- sd, and a noise floor.

    The spread here is NOT planner variance: MPPI is seeded at 0 and every repeat
    rebuilds the identical scene, so this is ostrich's own run-to-run scatter
    (non-deterministic GPU reductions in the contact solve). That makes it exactly
    the resolution limit of the benchmark -- a change smaller than the spread
    cannot be distinguished from a re-run of the same code.
    """
    print(
        f"\n{'world':9}{'reach':8}{'frames':22}{'closest':9}{'contacts':9}"
    )
    print("-" * 66)
    totals = np.zeros(n_repeat)
    all_reached = 0
    for name in worlds:
        rs = runs[name]
        frames = np.array([r["frames"] for r in rs], float)
        totals += frames
        reached = sum(bool(r["reached"]) for r in rs)
        all_reached += reached
        sd = frames.std(ddof=1) if n_repeat > 1 else 0.0
        cell = f"{frames.mean():7.1f} +- {sd:4.1f}" if n_repeat > 1 else f"{frames.mean():7.0f}"
        print(
            f"{name:9}{reached}/{n_repeat:<6}{cell:22}"
            f"{np.mean([r['closest'] for r in rs]):<9.2f}"
            f"{np.mean([r['contacts'] for r in rs]):<9.1f}"
        )
    print("-" * 66)
    tsd = totals.std(ddof=1) if n_repeat > 1 else 0.0
    tcell = f"{totals.mean():7.1f} +- {tsd:4.1f}" if n_repeat > 1 else f"{totals.mean():7.0f}"
    print(f"{'TOTAL':9}{all_reached}/{n_repeat * len(worlds):<6}{tcell:22}")
    if n_repeat > 1:
        print(
            f"\nnoise floor: 1 sd = {tsd:.1f} frames on {totals.mean():.0f} "
            f"({100 * tsd / totals.mean():.2f}%). A change below ~{2 * tsd:.0f} frames (2 sd) is "
            f"not resolvable at --repeat {n_repeat}; raise it or widen the change."
        )
    else:
        print("\nsingle run -- ostrich is not bit-deterministic; use --repeat 3 before "
              "believing a small difference.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--world", default=None, choices=list(W.WORLDS))
    ap.add_argument("--stress", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="run the whole set N times and report mean +- sd. Ostrich is not bit-reproducible "
        "(unlike the WarpDriver harness), so a single run cannot resolve small changes.",
    )
    ap.add_argument(
        "--viewer",
        action="store_true",
        help="open ostrich's GL window and watch the planner drive. Needs a display; on dasenka "
        "run it under the :77 virtual display (see vnc-dasenka). Scores are unaffected.",
    )
    args = ap.parse_args()
    if args.repeat < 1:
        sys.exit("--repeat must be >= 1")

    global _VIEWER
    _VIEWER = args.viewer

    ev = _load_eval_module()
    ev.WarpDriver = OstrichDriver  # the ONLY thing that changes

    global _CURRENT_WORLD
    worlds = list(W.WORLDS) if args.stress or args.world is None else [args.world]
    runs = {name: [] for name in worlds}

    for rep in range(args.repeat):
        if args.repeat > 1:
            print(f"--- pass {rep + 1}/{args.repeat} ---", flush=True)
        for name in worlds:
            _CURRENT_WORLD = name
            r = ev.evaluate(name, device=args.device)
            runs[name].append(r)
            print(
                f"  {name:9}{str(r['reached']):7}{r['frames']:<8}{r['closest']:<9.2f}"
                f"{r['contacts']:<9}",
                flush=True,
            )

    _summarise(worlds, runs, args.repeat)


if __name__ == "__main__":
    main()
