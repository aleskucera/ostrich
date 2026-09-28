"""Evaluate every trained model of a grid (runs/<grid>/<arm>_n<N>_s<seed>/model.pt):

1. One-step error normalized by the spread of the target it is compared to
   (fraction of unexplained variance, 1 - R^2), against the hard labels and
   each smoothed label set, minus the Monte Carlo floor for the smoothed ones.
2. Rollouts: the model iterated from the test initial states with the test
   controls, compared per step with the reference rollouts of
   reference_rollouts.py (position, orientation angle, base angular and linear
   velocity, wheel rates; mean over trajectories).

Writes <grid>/eval.json.

    PYTHONPATH=src python eval_models.py runs/grid1 --test data/flat_dt0.02_test.h5 \\
        --refs data/flat_dt0.02_test_rollouts.npz
"""
import argparse
import json
import pathlib
import sys

import h5py
import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import representation as R  # noqa: E402
from nerd_port import NeRDMLP  # noqa: E402
from train import GROUPS, INPUT_KEYS, file_terrain, layer_sizes, load  # noqa: E402


def load_model(ck, dims, dev):
    m = NeRDMLP(dims, INPUT_KEYS, R.PRED_DIM, *layer_sizes(ck["config"]), device=dev)
    m.load_state_dict(ck["model"])
    for k, v in ck["rms"]["input"].items():
        m.input_rms[k].load_state_dict(v)
    m.output_rms.load_state_dict(ck["rms"]["output"])
    return m.float().eval()                      # trained in float32, whatever the default dtype


@torch.no_grad()
def one_step(model, inputs, labels, scales, k_copies):
    pred = model(inputs)
    out = {}
    for ref in ["hard"] + [f"smooth_{s}" for s in scales if f"smooth_{s}" in labels]:
        var = labels[ref].var(0).clamp(min=1e-12)
        e = (pred - labels[ref]).square().mean(0) / var
        if ref != "hard":
            e = e - (labels[f"smooth_sd_{ref[7:]}"].square() / k_copies).mean(0) / var
        out[ref] = {g: float(e[sl].mean()) for g, sl in GROUPS.items()} | {"all": float(e.mean())}
    return out


@torch.no_grad()
def rollout(model, s0, controls, gains, rb, history=1):
    """(N, 19) float64 -> (T+1, N, 19); the model sees float32 inputs."""
    out, past = [s0], []
    for t in range(len(controls)):
        s = out[-1]
        bq, _ = R.bodies_from_generalized(s, rb["offsets"], rb["axis"], rb["com"])
        past.append(R.model_inputs(s, *R.contact_features(bq, *rb["slots"], rb["terrain"]), controls[t], gains[t]))
        window = [past[max(t - j, 0)] for j in range(history - 1, -1, -1)]
        inp = {k: torch.cat([w[k] for w in window], -1) for k in INPUT_KEYS}
        pred = model({k: v.float() for k, v in inp.items()}).double()
        out.append(R.prediction_to_state(s, pred))
    return torch.stack(out)


def state_errors(a, b):
    """Per-step physical errors between (T+1, N, 19) rollouts over the trajectories: the mean
    (key <metric>), the median (<metric>_median), and the fraction diverged (position error
    above 5 m or non-finite)."""
    q = R.quat_mul(R.quat_inv(a[..., 3:7]), b[..., 3:7])
    ang = 2 * torch.atan2(q[..., :3].norm(dim=-1), q[..., 3].abs())
    err = {"pos": (a[..., :3] - b[..., :3]).norm(dim=-1), "rot": ang,
           "omega": (a[..., 10:13] - b[..., 10:13]).norm(dim=-1), "vel": (a[..., 13:16] - b[..., 13:16]).norm(dim=-1),
           "rate": (a[..., 16:19] - b[..., 16:19]).norm(dim=-1) / np.sqrt(3)}
    err = {k: v.nan_to_num(nan=1e6, posinf=1e6) for k, v in err.items()}
    return ({k: v.mean(1).tolist() for k, v in err.items()} | {f"{k}_median": v.median(1).values.tolist() for k, v in err.items()}
            | {"diverged": (err["pos"] > 5.0).double().mean(1).tolist()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid")
    ap.add_argument("--test", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device)
    test = {}

    def test_set(history):
        if history not in test:
            inputs, labels, scales, k_copies = load([a.test], history)
            test[history] = ({k: v.to(dev) for k, v in inputs.items()}, {k: v.to(dev) for k, v in labels.items()},
                             scales, k_copies)
        return test[history]
    _, _, scales, _ = test_set(1)
    with h5py.File(a.test) as h:
        d = h["data"]
        s0 = torch.tensor(d["states"][0], dtype=torch.float64, device=dev)
        controls = torch.tensor(d["controls"][:], dtype=torch.float64, device=dev)
        gains = torch.tensor(d["gains"][:], dtype=torch.float64, device=dev)
        at = dict(d.attrs)
        terrain = file_terrain(d, dev)
    t64 = lambda x: torch.tensor(np.asarray(x), dtype=torch.float64, device=dev)
    rb = {"offsets": t64(at["wheel_offsets"]), "axis": t64([0.0, 1.0, 0.0]), "com": t64(at["chassis_com"]),
          "slots": (torch.tensor(at["slot_body"], device=dev), t64(at["slot_point0"]), t64(at["slot_thickness"])),
          "terrain": terrain}
    refs = {k: torch.tensor(v, device=dev) for k, v in np.load(a.refs).items() if k not in ("dt", "k")}

    res = {"reference_gaps": {f"{x}_vs_{y}": state_errors(refs[x], refs[y])
                              for x, y in [("hard", "hard_data")] + [("hard", f"smooth_{s}") for s in scales]
                              if y in refs},
           "runs": {}}
    for p in sorted(pathlib.Path(a.grid).glob("*/model.pt")):
        ck = torch.load(p, map_location=dev)
        history = ck["config"].get("history", 1)
        inputs, labels, scales, k_copies = test_set(history)
        model = load_model(ck, {k: v.shape[-1] for k, v in inputs.items()}, dev)
        roll = rollout(model, s0, controls, gains, rb, history)
        res["runs"][p.parent.name] = {"one_step": one_step(model, inputs, labels, scales, k_copies),
                                      "rollout": {r: state_errors(roll, refs[r]) for r in refs}}
        print(p.parent.name, flush=True)
    pathlib.Path(a.grid, "eval.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main()
