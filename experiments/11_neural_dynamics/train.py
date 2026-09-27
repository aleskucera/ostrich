"""Train NeRD's MLP (nerd_port.NeRDMLP, Ant mlp.yaml settings) on hard, smoothed or
single-noisy-sample one-step targets, and evaluate it on held-out data.

Training follows NeRD's VanillaTrainer: Adam, lr linear 1e-3 -> 1e-4,
batch 512, grad-norm clip 1.0, loss = MSE in normalized target space,
normalization statistics from the training set (after preprocessing,
including masked zeros). The lr decays per iteration here rather than per
epoch.

Evaluation: error per target group, normalized by the spread of the HARD
test targets (the same scale for every arm), against the hard labels and
the smoothed labels at each noise scale. The smoothed test labels carry
Monte Carlo noise (sd^2 / K), reported as the floor.

    PYTHONPATH=src python train.py --train data/a.h5 data/b.h5 --test data/test.h5 \\
        --target smooth --scale 1.0 --n-train 16000 --out runs/smooth1_16k
"""
import argparse
import dataclasses
import json
import pathlib
import sys
import time
from dataclasses import dataclass

import h5py
import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import representation as R  # noqa: E402
from nerd_port import NeRDMLP  # noqa: E402

INPUT_KEYS = ["states", "contact_normals", "contact_points_1", "contact_depths", "controls", "gravity_dir"]
GROUPS = {"dp": slice(0, 3), "dq": slice(3, 7), "dangle": slice(7, 10), "domega": slice(10, 13),
          "dv": slice(13, 16), "drate": slice(16, 19)}


@dataclass
class TrainConfig:
    train_files: tuple
    test_file: str
    out: str
    target: str = "hard"          # hard | smooth | single
    scale: float = 1.0            # noise scale of the smooth/single target
    n_train: int = 0              # training transitions (0 = all)
    iterations: int = 20000
    batch_size: int = 512
    lr_start: float = 1e-3
    lr_end: float = 1e-4
    grad_norm: float = 1.0
    eval_every: int = 1000
    history: int = 1              # input = the per-step inputs of the last `history` steps
    encoder: str = "512,256,128"  # MLP layer sizes (NeRD Ant mlp.yaml)
    head: str = "64"
    seed: int = 0
    device: str = "cuda"


def layer_sizes(cfg):
    """(encoder_sizes, head_sizes) from a TrainConfig or its dict."""
    get = cfg.get if isinstance(cfg, dict) else lambda k, default: getattr(cfg, k)
    return (tuple(int(x) for x in get("encoder", "512,256,128").split(",")),
            tuple(int(x) for x in get("head", "64").split(",")))


def file_terrain(d, device="cpu"):
    """The terrain of an HDF5 data group as representation.height_normal's dict, or None (flat)."""
    if "terrain_H" not in d:
        return None
    return {"H": torch.tensor(d["terrain_H"][:], dtype=torch.float64, device=device),
            "origin": torch.tensor(np.asarray(d.attrs["terrain_origin"]), dtype=torch.float64, device=device),
            "cell": float(d.attrs["terrain_cell"])}


def stack_history(x, history):
    """(T, N, dim) per-step inputs -> (T, N, history * dim): steps t-history+1 .. t, oldest
    first, each in its own base frame (NeRD's sequence input); the first step repeats before t = 0."""
    T = x.shape[0]
    lags = [x[torch.clamp(torch.arange(T) - j, min=0)] for j in range(history - 1, -1, -1)]
    return torch.cat(lags, -1)


def load(files, history=1):
    """All transitions of the given HDF5 files: inputs (dict of float32), labels, noise info."""
    inputs, labels, attrs = {k: [] for k in INPUT_KEYS}, {}, None
    for f in files:
        with h5py.File(f) as h:
            d = h["data"]
            attrs = dict(d.attrs)
            bq = torch.tensor(d["body_q"][:], dtype=torch.float64).flatten(0, 1)
            st = torch.tensor(d["states"][:]).flatten(0, 1)
            slot = (torch.tensor(attrs["slot_body"]), torch.tensor(attrs["slot_point0"]), torch.tensor(attrs["slot_thickness"]))
            inp = R.model_inputs(st, *R.contact_features(bq, *slot, file_terrain(d)),
                                 torch.tensor(d["controls"][:], dtype=torch.float64).flatten(0, 1),
                                 torch.tensor(d["gains"][:], dtype=torch.float64).flatten(0, 1))
            T, N = d["states"].shape[:2]
            for k in INPUT_KEYS:
                inputs[k].append(stack_history(inp[k].float().reshape(T, N, -1), history).flatten(0, 1))
            scales = list(np.asarray(attrs["sigma_scales"]).tolist())
            new = {"hard": torch.tensor(d["target_hard"][:]).flatten(0, 1)}
            for si, s in enumerate(scales):
                if "target_smooth" in d:
                    new[f"smooth_{s}"] = torch.tensor(d["target_smooth"][si]).flatten(0, 1)
                    new[f"smooth_sd_{s}"] = torch.tensor(d["target_smooth_sd"][si]).flatten(0, 1)
                if "target_single" in d:
                    new[f"single_{s}"] = torch.tensor(d["target_single"][si]).flatten(0, 1)
            for k, v in new.items():
                labels.setdefault(k, []).append(v.float())
    k_copies = json.loads(attrs["config"])["k_copies"]
    return ({k: torch.cat(v) for k, v in inputs.items()}, {k: torch.cat(v) for k, v in labels.items()}, scales, k_copies)


@torch.no_grad()
def evaluate(model, inputs, labels, scales, k_copies, sd_hard, batch=8192):
    pred = torch.cat([model({k: v[i:i + batch] for k, v in inputs.items()}) for i in range(0, len(labels["hard"]), batch)])
    out = {}
    refs = ["hard"] + [f"smooth_{s}" for s in scales if f"smooth_{s}" in labels]     # hard-only test sets
    for ref in refs:
        e = ((pred - labels[ref]) / sd_hard).square().mean(0)
        out[ref] = {g: float(e[sl].mean()) for g, sl in GROUPS.items()} | {"all": float(e.mean())}
    for s in (s for s in scales if f"smooth_{s}" in labels):
        floor = ((labels[f"smooth_sd_{s}"].square() / k_copies) / sd_hard.square()).mean(0)
        out[f"mc_floor_{s}"] = {g: float(floor[sl].mean()) for g, sl in GROUPS.items()} | {"all": float(floor.mean())}
    return out


def train(cfg: TrainConfig, log=print):
    torch.manual_seed(cfg.seed)
    dev = torch.device(cfg.device)
    tr_in, tr_lab, _, _ = load(cfg.train_files, cfg.history)
    te_in, te_lab, scales, k_copies = load([cfg.test_file], cfg.history)      # the test labels' K sets the MC floor
    key = "hard" if cfg.target == "hard" else f"{cfg.target}_{cfg.scale}"
    y = tr_lab[key]
    n_all = len(y)
    idx = torch.randperm(n_all, generator=torch.Generator().manual_seed(cfg.seed))
    if cfg.n_train:
        idx = idx[: cfg.n_train]
    tr_in = {k: v[idx].to(dev) for k, v in tr_in.items()}
    y = y[idx].to(dev)
    te_in = {k: v.to(dev) for k, v in te_in.items()}
    te_lab = {k: v.to(dev) for k, v in te_lab.items()}
    sd_hard = te_lab["hard"].std(0).clamp(min=1e-8)

    model = NeRDMLP({k: v.shape[-1] for k, v in tr_in.items()}, INPUT_KEYS, R.PRED_DIM, *layer_sizes(cfg), device=dev)
    for k in INPUT_KEYS:                                    # statistics from the training set
        model.input_rms[k].update(tr_in[k])
    model.output_rms.update(y)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr_start)
    gen = torch.Generator(device=dev).manual_seed(cfg.seed)
    curve, t0, running = [], time.perf_counter(), []
    for it in range(1, cfg.iterations + 1):
        lr = cfg.lr_start + (cfg.lr_end - cfg.lr_start) * (it - 1) / max(cfg.iterations - 1, 1)
        for g in opt.param_groups:
            g["lr"] = lr
        b = torch.randint(0, len(y), (cfg.batch_size,), device=dev, generator=gen)
        loss = model.loss({k: v[b] for k, v in tr_in.items()}, y[b])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_norm)
        opt.step()
        running.append(float(loss))
        if it % cfg.eval_every == 0 or it == cfg.iterations:
            ev = evaluate(model, te_in, te_lab, scales, k_copies, sd_hard)
            curve.append({"iter": it, "train_loss": float(np.mean(running)), "lr": lr, "test": ev})
            running = []
            own = "hard" if cfg.target == "hard" else f"smooth_{cfg.scale}"
            log(f"  iter {it:6d} train {curve[-1]['train_loss']:.4f}  test vs hard {ev['hard']['all']:.4f}  "
                f"vs {own} {ev[own]['all']:.4f}  ({time.perf_counter() - t0:.0f}s)")
    out = pathlib.Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps({"config": dataclasses.asdict(cfg), "n_train": len(y),
                                                 "n_train_available": n_all, "curve": curve,
                                                 "final": curve[-1]["test"]}, indent=1))
    torch.save({"model": model.state_dict(), "rms": model.rms_state(), "config": dataclasses.asdict(cfg)}, out / "model.pt")
    return curve[-1]["test"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    for f in dataclasses.fields(TrainConfig):
        if f.name in ("train_files", "test_file", "out"):
            continue
        ap.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)
    a = ap.parse_args()
    cfg = TrainConfig(train_files=tuple(a.train), test_file=a.test, out=a.out,
                      **{f.name: getattr(a, f.name) for f in dataclasses.fields(TrainConfig)
                         if f.name not in ("train_files", "test_file", "out")})
    train(cfg)
