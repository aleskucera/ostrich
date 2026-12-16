"""Multi-world comparison of three linear solvers on the 9 wheeled scenes.

Solvers (variants of time_wheeled.py, all with examples/conf/engine/ostrich.yaml):

    Jacobi PCR           plain PCR
    DPCR + 8 rho rows    joint/control rows + the 8 contact rows with the largest rho
    Cholesky, refine 0   float64 Cholesky of each world's active rows

Scenes: helhest, taros6, jackal x flat, surface, stairs (dt 0.02, 100 steps), for
W = 1, 4, 16, 64 worlds. The worlds differ in start pose and drive speed
(time_wheeled.world_variation); world 0 is the nominal one-world run and each batch is the
first W worlds of the larger ones.

One linear solve runs until the slowest world has converged (or to the cap), and so does the
Newton loop. The results therefore hold both what the batch ran (iters_*, newton_mean) and
what the worlds needed by themselves (world_iters_mean, world_newton_mean), and the accuracy
reached (world_res_*: linear solves, step_res_*: accepted Newton iterate), since a solver
that stops at the cap is fast but not accurate. Each solver runs its own rollout.

Keys: engine_dpcr.py, forward_budget and forward_time. The main time is rollout_ms_p50: ms of
engine.step for all W worlds, median over the steps of the rollout.

Run (from the repo root, on cuda:0):
    PYTHONPATH=. .venv/bin/python test_scripts/deflation/time_multiworld.py
    ... --robot jackal --map stairs --worlds 1 64
Output: data/baselines/multiworld_timing.json, {scene: {W: {solver: {...}}}}, written after
every (scene, W) and merged into an existing file; and a table on stdout.
"""

import argparse
import gc
import json
import pathlib
import sys

import warp as wp

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import test_scripts.deflation.dump_wheeled_systems as W  # noqa: E402
import test_scripts.deflation.engine_dpcr as E  # noqa: E402
from test_scripts.deflation.engine_scenes import SCENES  # noqa: E402
from test_scripts.deflation.time_wheeled import variants, wheeled_scene  # noqa: E402

SOLVERS = ("Jacobi PCR", "DPCR + 8 rho rows", "Cholesky, refine 0")
COLS = {"rollout_ms_p50": "ms/step", "it_preconditioner": "setup ms/it", "it_cr_solve": "solve ms/it",
        "newton_mean": "newton", "world_newton_mean": "newton/world", "iters_mean": "lin.it",
        "world_iters_mean": "lin.it/world", "at_cap": "at cap", "world_res_p90": "lin.res p90",
        "step_res_p90": "step res p90", "factor_failures": "fact.fail", "nonfinite_worlds": "nonfinite"}


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--robot", choices=[*W.ROBOTS, "all"], default="all")
    ap.add_argument("--map", choices=[*W.MAPS, "all"], default="all")
    ap.add_argument("--worlds", type=int, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--samples", type=int, default=5, help="states for the per-phase times")
    ap.add_argument("--replays", type=int, default=20, help="graph replays per state (and as many for warm-up)")
    ap.add_argument("--out", type=pathlib.Path, default=REPO_ROOT / "data/baselines/multiworld_timing.json")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    robots = list(W.ROBOTS) if args.robot == "all" else [args.robot]
    maps = list(W.MAPS) if args.map == "all" else [args.map]
    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    with wp.ScopedDevice(args.device):
        for robot in robots:
            for map_name in maps:
                for num_worlds in args.worlds:
                    scene, base = wheeled_scene(robot, map_name, num_worlds)
                    SCENES[scene.name] = scene
                    E.VARIANTS.clear()
                    E.VARIANTS.update({k: v for k, v in variants(base).items() if k in SOLVERS})
                    budget = E.forward_budget(scene.name, num_worlds)
                    timing = E.forward_time(scene.name, num_worlds, args.samples, args.replays, args.replays)
                    rows = {v: {**budget[v], **timing[v]} for v in SOLVERS}
                    results.setdefault(scene.name, {})[str(num_worlds)] = rows
                    args.out.write_text(json.dumps(results, indent=1))
                    print(f"\n{scene.label}, W = {num_worlds}\n{'':20s}" + "".join(f"{c:>13s}" for c in COLS.values()))
                    for v, row in rows.items():
                        print(f"  {v:18s}" + "".join(f"{row[c]:13.3g}" for c in COLS), flush=True)
                    del scene, SCENES[f"{robot}_{map_name}"]
                    gc.collect()              # the recorder and its engine reference each other


if __name__ == "__main__":
    main()
