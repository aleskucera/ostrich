"""Reference rollouts for the test trajectories: the hard simulator and the
smoothed dynamics f_sigma iterated from the same initial states with the same
controls and gains.

    hard_data    the dataset trajectory (states, then the last next_state)
    hard         the simulator iterated from generalized states (K = 1, no noise);
                 differs from hard_data only by the joint-consistent reconstruction
    smooth_S     s_{t+1} = s_t (+) mean over K noisy copies of the one-step target

Every step goes through the generalized state (bodies_from_generalized), as a
learned model's rollout does. Output: npz with (T+1, N, 19) arrays.

    PYTHONPATH=src python reference_rollouts.py --test data/flat_dt0.02_test.h5 --out data/flat_dt0.02_test_rollouts.npz
"""
import argparse
import json
import pathlib
import sys
import time

import h5py
import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import generate as G  # noqa: E402
import representation as R  # noqa: E402
import terrain as TR  # noqa: E402


def rollout(s0, controls, gains, rb, stepper, K, scale, sd_base, gen):
    """Iterate the (smoothed, if K > 1) simulator: (N, 19) -> (T+1, N, 19)."""
    out = [s0]
    for t in range(len(controls)):
        s = out[-1]
        bq, bqd = R.bodies_from_generalized(s, rb.offsets, rb.axis, rb.com)
        flat = {"body_q": bq, "body_qd": bqd, "controls": controls[t], "gains": gains[t]}
        mean, _ = G.smooth_labels(flat, s, rb, stepper, K, [scale], sd_base, gen, log=lambda *a: None)
        out.append(R.prediction_to_state(s, mean[0]))
    return torch.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=256, help="copies per smoothed step; 0 = hard references only")
    ap.add_argument("--worlds", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    with h5py.File(a.test) as h:
        d = h["data"]
        cfg = json.loads(d.attrs["config"])
        states = torch.tensor(d["states"][:], dtype=torch.float64)
        last = torch.tensor(d["next_states"][-1:], dtype=torch.float64)
        controls = torch.tensor(d["controls"][:], dtype=torch.float64)
        gains = torch.tensor(d["gains"][:], dtype=torch.float64)
        terrain = None
        if "terrain_H" in d:
            terrain = TR.Terrain(d["terrain_H"][:], *map(float, d.attrs["terrain_origin"]), float(d.attrs["terrain_cell"]))
    T, N = controls.shape[:2]
    gen = torch.Generator().manual_seed(a.seed)
    rb = G.Robot(G.robot.build_model(1), "cpu", terrain)
    sd_base = torch.tensor([cfg["sigma_omega"]] * 3 + [cfg["sigma_v"]] * 3 + [cfg["sigma_rate"]] * 3, dtype=torch.float64)
    res = {"hard_data": torch.cat([states, last]).numpy()}
    t0 = time.perf_counter()
    res["hard"] = rollout(states[0], controls, gains, rb, G.Stepper(N, cfg["dt"], terrain), 1, 0.0, sd_base, gen).numpy()
    print(f"hard: {time.perf_counter() - t0:.0f}s", flush=True)
    stepper = G.Stepper((a.worlds // a.k) * a.k, cfg["dt"], terrain) if a.k > 0 else None
    for s in (cfg["sigma_scales"] if a.k > 0 else []):                  # --k 0: hard references only
        res[f"smooth_{s}"] = rollout(states[0], controls, gains, rb, stepper, a.k, s, sd_base, gen).numpy()
        print(f"smooth {s}: {time.perf_counter() - t0:.0f}s", flush=True)
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **res, dt=cfg["dt"], k=a.k)


if __name__ == "__main__":
    main()
