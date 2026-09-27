"""Export learned-model rollouts next to the ground truth for the 3D replay page.

For each scene (flat, terrain) and the first `--trajectories` test trajectories:
the hard simulator (dataset), the smoothed simulator (reference_rollouts.py) and
several trained networks rolled out from the same start with the same controls.
Each series stores the chassis pose and wheel angles per step, (T+1, 10) =
[p, quat xyzw, 3 wheel angles]; diverged values are clipped to 1e6. Also the
robot geometry (chassis boxes, wheel cylinders) and, for terrain, a
downsampled heightfield.

    PYTHONPATH=src python export_viz.py --out runs/viz.json
"""
import argparse
import json
import pathlib
import sys

import h5py
import newton
import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import robot  # noqa: E402
from eval_models import load_model, rollout  # noqa: E402
from train import file_terrain, load  # noqa: E402

SCENES = {
    "flat": {"test": "data/flat_dt0.02_test.h5", "refs": "data/flat_dt0.02_test_rollouts.npz",
             "models": [("NN hard, 4M transitions", "runs/budget/hard_B4000000_s0"),
                        ("NN smoothed K4, 1M transitions", "runs/budget/K4_B4000000_s0"),
                        ("NN hard, 8k transitions", "runs/grid1/hard_n8000_s0"),
                        ("NN single noisy copy, 8k", "runs/grid1/single1_n8000_s0")]},
    "terrain": {"test": "data/terrain_dt0.02_test.h5", "refs": "data/terrain_dt0.02_test_rollouts.npz",
                "models": [("NN hard, 64k transitions", "runs/gridT/hard_n64000_s0"),
                           ("NN smoothed s1, 64k transitions", "runs/gridT/smooth1_n64000_s0"),
                           ("NN hard, 2k transitions", "runs/gridT/hard_n2000_s0")]},
}


def compact(states, n):
    """(T+1, N, 19) -> list over the first n trajectories of (T+1, 10) rounded lists."""
    x = np.asarray(states)[:, :n, :10].transpose(1, 0, 2)
    x = np.where(np.isfinite(x) & (np.abs(x) < 1e6), x, 1e6)
    return np.round(x, 4).tolist()


def geometry():
    m = robot.build_model(1)
    types, scales = m.shape_type.numpy(), m.shape_scale.numpy()
    xf, body = m.shape_transform.numpy(), m.shape_body.numpy()
    boxes, wheels = [], []
    for s in range(m.shape_count):
        if types[s] == newton.GeoType.BOX and body[s] == 0:
            boxes.append({"half": scales[s][:3].tolist(), "pos": xf[s][:3].tolist(), "quat": xf[s][3:].tolist()})
        elif types[s] == newton.GeoType.CYLINDER and body[s] > 0:
            wheels.append({"radius": float(scales[s][0]), "half_height": float(scales[s][1]),
                           "pos": xf[s][:3].tolist(), "quat": xf[s][3:].tolist()})
    return {"boxes": boxes, "wheels": wheels, "wheel_offsets": robot.wheel_offsets(m).tolist(),
            "wheel_axis": robot.WHEEL_AXIS.tolist()}


def terrain_grid(t, half=11.0, cell=0.1):
    """Heights on a regular grid over [-half, half]^2 (exact facet heights)."""
    import representation as R
    xs = torch.arange(-half, half + 1e-9, cell, dtype=torch.float64)
    Y, X = torch.meshgrid(xs, xs, indexing="ij")
    z, _ = R.height_normal(t, X, Y)
    return {"x0": -half, "cell": cell, "n": len(xs), "H": np.round(z.numpy(), 3).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--trajectories", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device)
    n = a.trajectories
    out = {"robot": geometry(), "scenes": {}}
    for name, sc in SCENES.items():
        with h5py.File(sc["test"]) as h:
            d = h["data"]
            s0 = torch.tensor(d["states"][0], dtype=torch.float64, device=dev)
            controls = torch.tensor(d["controls"][:], dtype=torch.float64, device=dev)
            gains = torch.tensor(d["gains"][:], dtype=torch.float64, device=dev)
            at = dict(d.attrs)
            terrain = file_terrain(d, dev)
            dt = json.loads(at["config"])["dt"]
        t64 = lambda x: torch.tensor(np.asarray(x), dtype=torch.float64, device=dev)
        rb = {"offsets": t64(at["wheel_offsets"]), "axis": t64([0.0, 1.0, 0.0]), "com": t64(at["chassis_com"]),
              "slots": (torch.tensor(at["slot_body"], device=dev), t64(at["slot_point0"]), t64(at["slot_thickness"])),
              "terrain": terrain}
        inputs, _, _, _ = load([sc["test"]])
        dims = {k: v.shape[-1] for k, v in inputs.items()}
        refs = np.load(sc["refs"])
        series = [{"label": "ground truth (hard simulator)", "kind": "gt", "data": compact(refs["hard_data"], n)},
                  {"label": "smoothed simulator (K=256, scale 1)", "kind": "ref", "data": compact(refs["smooth_1.0"], n)}]
        for label, run in sc["models"]:
            ck = torch.load(pathlib.Path(run, "model.pt"), map_location=dev)
            model = load_model(ck, dims, dev)
            series.append({"label": label, "kind": "nn",
                           "data": compact(rollout(model, s0, controls, gains, rb).cpu().numpy(), n)})
            print(name, label, flush=True)
        out["scenes"][name] = {"dt": dt, "series": series,
                               "terrain": None if terrain is None else terrain_grid({k: (v.cpu() if torch.is_tensor(v) else v) for k, v in terrain.items()})}
    pathlib.Path(a.out).write_text(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
