"""Scaling of the linear solvers with the size of the robot: trains of 1 to 7 Jackals.

Solvers (examples/conf/engine/ostrich.yaml, only linear.* differs):

    Jacobi PCR           the yaml as is (PCR cap 26, tol = atol = 1e-3)
    DPCR, triangular     the k joint and control rows eliminated by a float32 Cholesky, PCR
                         on the contact rows; no extra rows. The factor is applied by
                         triangular solves
    DPCR, explicit       the same, but applied as a dense inverse: faster, less robust if the
                         joint/control block is ill-conditioned
    Cholesky             float64 Cholesky of all n active rows, no refinement (k = n)

Scene: the train of examples/jackal_train on the surface map, one world, dt 0.02, 100 steps
(2 s), front Jackal at (1.5, 0), straight ahead at 1 m/s with the Jackal's acceleration limit
and the demo's steering, which reads the state at every step. Contacts as in the 9 wheeled
scenes, but contacts.max_per_world is 512 instead of 256 for every length.

With k > 157 (6 and 7 Jackals) the k x k factor does not fit into the RTX 3090's shared
memory: DPCR then factors (and, if triangular, solves) in blocks from global memory.

Each solver runs its own rollouts. Everything is repeated --repeats times; the results hold
the median over the repeats and, as <key>_range, [min, max]. Keys: engine_dpcr.py,
forward_budget and forward_time (the last 80% of the steps). The main time is rollout_ms_p50.

Run (from the repo root, on cuda:0):
    PYTHONPATH=. .venv/bin/python test_scripts/deflation/time_jackal_train.py [--jackals 1 2 ...]
Output: data/baselines/jackal_train_timing.json, {num_jackals: {solver: {...}}}, written after
every length and merged into an existing file; and a table on stdout.
"""

import argparse
import dataclasses
import gc
import json
import pathlib
import sys

import hydra
import newton
import numpy as np
import warp as wp
from omegaconf import OmegaConf

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import test_scripts.deflation.dump_wheeled_systems as W  # noqa: E402
import test_scripts.deflation.engine_dpcr as E  # noqa: E402
from examples.jackal.common import JackalConfig  # noqa: E402
from examples.jackal.control import DRIVE_SPEED, MAX_ACCEL  # noqa: E402
from examples.jackal_train.common import JackalTrainConfig, create_jackal_train_model, train_target_vel  # noqa: E402
from ostrich.core.model_builder import OstrichModelBuilder  # noqa: E402
from test_scripts.deflation.engine_scenes import SCENES, Scene  # noqa: E402

DT, STEPS, START_X = 0.02, 100, 1.5
COLS = {"n_p50": "n", "k": "k", "rollout_ms_p50": "ms/step", "it_preconditioner": "setup ms/it",
        "it_cr_solve": "solve ms/it", "newton_mean": "newton", "iters_mean": "lin.it", "at_cap": "at cap",
        "step_iters_mean": "lin.it/step", "res_p50": "lin.res p50", "res_p90": "lin.res p90",
        "step_res_p50": "step res p50", "step_res_p90": "step res p90", "factor_failures": "fact.fail",
        "nonfinite_worlds": "nonfinite"}


def variants(base):
    return {
        "Jacobi PCR": base,
        "DPCR, triangular": dataclasses.replace(base, deflation="joint_control", deflation_einv="triangular"),
        "DPCR, explicit": dataclasses.replace(base, deflation="joint_control", deflation_einv="explicit"),
        "Cholesky": dataclasses.replace(base, solver="cholesky", cholesky_refine_steps=0),
    }


def train_scene(num_jackals):
    """The Scene of one train, and the yaml's linear config."""
    ex_cfg = W.example_config("jackal")
    friction = float(ex_cfg.friction_coeff)
    eng = hydra.utils.instantiate(OmegaConf.load(W.CONF_DIR / "engine/ostrich.yaml"))
    overrides = {f.name: getattr(eng, f.name) for f in dataclasses.fields(eng) if f.name not in ("linear", "profiling")}
    overrides["contacts"] = dataclasses.replace(eng.contacts, max_per_world=512)

    builder = OstrichModelBuilder()
    builder.rigid_gap = 0.05
    ground = W.ground_cfg("jackal", friction)
    builder.add_ground_plane(cfg=ground)
    pts, idx = W.surface_mesh()
    terrain = newton.ModelBuilder()
    terrain.add_shape_mesh(body=-1, mesh=newton.Mesh(pts, idx), cfg=ground)
    rear_x = START_X - (num_jackals - 1) * JackalTrainConfig.SPACING
    under = (pts[:, 0] > rear_x - 0.3) & (pts[:, 0] < START_X + 0.3) & (np.abs(pts[:, 1]) < 0.3)
    z = float(pts[under, 2].max()) + JackalConfig.REST_HEIGHT + 0.02
    chassis = create_jackal_train_model(
        builder, num_jackals, xform=wp.transform((START_X, 0.0, z), wp.quat_identity()), is_visible=False,
        k_p=float(ex_cfg.control.k_p), k_d=float(ex_cfg.control.k_d), friction=friction)
    model = builder.finalize_replicated(num_worlds=1, gravity=-9.81, global_builder=terrain)
    model.collide(model.state(), collision_pipeline=newton.CollisionPipeline(
        model, broad_phase="explicit", rigid_contact_max=2048, max_triangle_pairs=1_000_000))

    def targets(step, num_dofs, state):
        v = min(DRIVE_SPEED, MAX_ACCEL * DT * (step + 1))
        return train_target_vel(v, 0.0, state.body_q.numpy()[chassis]).astype(np.float32)

    scene = Scene(f"jackal_train_{num_jackals}", f"{num_jackals} Jackals", lambda n: model, DT, STEPS,
                  "joint_target_vel", targets, grad_dofs=(), engine_overrides=overrides, feedback=True)
    return scene, eng.linear


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--jackals", type=int, nargs="+", default=list(range(1, JackalTrainConfig.MAX_JACKALS + 1)))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--samples", type=int, default=3, help="states for the per-phase times")
    ap.add_argument("--replays", type=int, default=10, help="graph replays per state (and as many for warm-up)")
    ap.add_argument("--out", type=pathlib.Path, default=REPO_ROOT / "data/baselines/jackal_train_timing.json")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    with wp.ScopedDevice(args.device):
        for num_jackals in args.jackals:
            scene, base = train_scene(num_jackals)
            SCENES[scene.name] = scene
            E.VARIANTS.clear()
            E.VARIANTS.update(variants(base))
            runs = []
            for _ in range(args.repeats):
                budget = E.forward_budget(scene.name)
                timing = E.forward_time(scene.name, 1, args.samples, args.replays, args.replays)
                runs.append({v: {**budget[v], **timing[v]} for v in E.VARIANTS})
                gc.collect()                  # the recorder and its engine reference each other
            rows = {}
            for v in E.VARIANTS:
                rows[v] = {}
                for key in runs[0][v]:
                    values = [r[v][key] for r in runs]
                    if values[0] is None:
                        rows[v][key] = None
                        continue
                    rows[v][key] = float(np.median(values))
                    rows[v][f"{key}_range"] = [float(min(values)), float(max(values))]
            rows["Cholesky"]["k"] = rows["Cholesky"]["n_p50"]      # it factors all n rows
            results[str(num_jackals)] = rows
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(results, indent=1))
            print(f"\n{scene.label}\n{'':20s}" + "".join(f"{c:>13s}" for c in COLS.values()))
            for v, row in rows.items():
                print(f"  {v:18s}" + "".join(f"{'-':>13s}" if row[c] is None else f"{row[c]:13.3g}" for c in COLS),
                      flush=True)
            del SCENES[scene.name], scene


if __name__ == "__main__":
    main()
