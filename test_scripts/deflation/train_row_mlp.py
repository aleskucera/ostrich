"""Can a small MLP reproduce the greedy Kaporin ranking of the contact rows (kaporin_teacher.py)?

The MLP gives every active contact row one score, in one pass, from cheap inputs: numbers of the row
itself and sums over the rows of the same kind on the same body, of the same body, and of the world
(INPUTS). It never sees a coupling between two rows or the system after the joint/control
elimination, which is what makes the teacher expensive.

Loss: Plackett-Luce ranking loss on the teacher's order, each pick weighted by its gain. Rows already
picked and near-copies of them are no alternatives at a pick (gnn_research.md, section 2).

Two models: "all" is trained on all robots, "no taros" on Helhest and Jackal only. Every 4th world is
held out for testing, for both; all systems of a world are on the same side.

Compared on the held-out worlds with rho (the engine's rule) and the teacher itself:
    order        share of row pairs in the teacher's order, among its picks with gain > MIN_GAIN
    top 8 / 16   share of those picks (the first 8 / 16) that are in the method's top 8 / 16
    log K        drop in log K with the method's top 8 rows / with the teacher's
    it. 8 / 16 / 32   iterations of the engine's float32 solver with the top 8 / 16 / 32 rows, mean / p90

Run (from the repo root, on cuda:0), after kaporin_teacher.py:
    PYTHONPATH=. .venv/bin/python test_scripts/deflation/train_row_mlp.py
Output: data/baselines/row_selection/row_mlp.pt (weights) and row_mlp_eval.npz (per test system)
"""

import argparse
import pathlib
import time

import numpy as np
import torch
import warp as wp

from test_scripts.deflation.kaporin_teacher import (DATA, NEVER, ROBOTS, SCENES, captured_gain, pack_rows,
                                                    reduced_system)
from test_scripts.deflation.row_selection_oracle import KEYS, Bench

INPUTS = ("log rho", "log diag / world mean", "friction", "second tangent", "rotational share", "log |b| share",
          *(f"{group}: {x}" for group in ("same kind on body", "body", "world")
            for x in ("log rows", "log stiff rows", "max log rho")))
HIDDEN = 32
MAX_PICKS = 32          # picks used in the loss
MIN_GAIN = 0.01         # picks below are ignored in "order" and "top 8 / 16"
BUDGETS = (8, 16, 32)    # rows eliminated in "it."
MODELS = {"all": ROBOTS, "no taros": ("helhest", "jackal")}


def row_inputs(d, idx, nf, offset_f, device):
    """INPUTS of the active contact rows of systems idx, (B, n, F); also valid, rows and rho."""
    def get(name):
        return torch.as_tensor(d[name][idx, 0], device=device)

    rows, valid = pack_rows(get("constr_active_mask") > 0, nf)
    B, n = rows.shape
    nb = d["body_inv_mass"].shape[-1]
    J = torch.gather(get("J_values").double(), 1, rows[..., None, None].expand(-1, -1, 2, 6))
    body = torch.gather(get("constr_body_idx").long(), 1, rows[..., None].expand(-1, -1, 2))
    on_body, slot = body >= 0, body.clamp(min=0)
    r = torch.arange(B, device=device)[:, None, None]
    lin = get("body_inv_mass").double()[r, slot] * (J[..., :3] ** 2).sum(-1)
    rot = torch.einsum("bnsi,bnsij,bnsj->bns", J[..., 3:], get("world_inv_inertia").double()[r, slot], J[..., 3:])
    lin, rot = (lin * on_body).sum(2), (rot * on_body).sum(2)
    c = torch.gather(get("C_values").double(), 1, rows) + float(d["regularization"][0])
    b = torch.gather(get("b").double(), 1, rows).abs() * valid
    diag, rho = lin + rot + c, (lin + rot) / c

    def log(x):
        return torch.log10(x.clamp(1e-12, 1e12))

    kind = torch.where(rows < offset_f, 0, 1 + (rows - offset_f) % 2)       # normal, first, second tangent
    x = [log(rho), log(diag / ((diag * valid).sum(1) / valid.sum(1))[:, None]), (kind > 0).double(),
         (kind == 2).double(), rot / (lin + rot).clamp(min=1e-30), log(b / b.norm(dim=1, keepdim=True).clamp(min=1e-30))]
    main_body = torch.where(on_body[..., 0], slot[..., 0], slot[..., 1])
    for group, size in ((main_body * 3 + kind, 3 * nb), (main_body, nb), (torch.zeros_like(rows), 1)):
        def pooled(v, reduce, empty):
            out = torch.full((B, size), empty, device=device, dtype=torch.float64)
            return out.scatter_reduce(1, group, torch.where(valid, v, empty), reduce).gather(1, group)
        x += [torch.log10(1 + pooled(torch.ones_like(rho), "sum", 0.0)),
              torch.log10(1 + pooled(rho / (1 + rho), "sum", 0.0)), pooled(log(rho), "amax", -12.0)]
    return torch.stack(x, -1).float() * valid[..., None], valid, rows, rho


def load(data, device):
    """Inputs and labels of all systems, padded to the same number of rows."""
    parts, raw = [], {}
    for robot in ROBOTS:
        for scene in SCENES:
            z = np.load(data / f"{robot}_{scene}.npz", allow_pickle=True)
            d = {k: z[k] for k in (*KEYS, "regularization", "world", "solver")}
            d["meta"], label = z["meta"][0], np.load(data / f"teacher_{robot}_{scene}.npz")
            nf = int(d["meta"]["offset_n"])
            x, valid, rows, rho = row_inputs(d, np.arange(len(d["b"])), nf, int(d["meta"]["offset_f"]), device)
            part = dict(x=x, valid=valid, rho=torch.where(valid, rho, -1.0))
            for name, empty in (("rank", -1), ("gain", 0.0), ("copy_step", NEVER)):
                a = torch.gather(torch.as_tensor(label[name], device=device), 1, rows - nf)
                part[name] = torch.where(valid, a, empty)
            raw[robot, scene] = d
            parts.append((robot, scene, part, d["world"] % 4 == 3))
    return parts, raw


def ranking_loss(score, rank, gain, copy_step, valid):
    """Gain-weighted mean over the teacher's picks t_j of -log softmax(score)[t_j] over the rows that
    are still alternatives at pick j."""
    step = torch.arange(MAX_PICKS, device=score.device)[None, :, None]
    is_pick = rank[:, None] == step                                                      # (B, picks, n)
    open_ = valid[:, None] & ((rank[:, None] < 0) | (rank[:, None] >= step)) & (copy_step[:, None] >= step) | is_pick
    log_total = torch.logsumexp(torch.where(open_, score[:, None], -torch.inf), 2)
    picked = (score[:, None] * is_pick).sum(2)
    weight = (gain[:, None] * is_pick).sum(2)
    used = weight > 0
    nll = torch.where(used, torch.where(used, log_total, 0.0) - picked, 0.0)
    return ((nll * weight).sum(1) / weight.sum(1)).mean()


def row_mlp():
    return torch.nn.Sequential(torch.nn.Linear(len(INPUTS), HIDDEN), torch.nn.ReLU(),
                               torch.nn.Linear(HIDDEN, HIDDEN), torch.nn.ReLU(), torch.nn.Linear(HIDDEN, 1))


def train(parts, robots, seed, epochs, device, build=row_mlp, keys=("x",), loss_of=ranking_loss):
    """build() makes the network; it is called with the entries keys of a part, the first standardised."""
    chosen = [(p, torch.as_tensor(~test, device=device) & (p["rank"] == 0).any(1))
              for robot, _, p, test in parts if robot in robots]
    n = max(p["valid"].shape[1] for p, _ in chosen)

    def stack(name, empty):
        return torch.cat([torch.nn.functional.pad(p[name][keep], (0, 0) * (p[name].dim() - 2) +
                                                  (0, n - p[name].shape[1]), value=empty) for p, keep in chosen])
    x, valid = stack(keys[0], 0.0), stack("valid", False)
    others = [stack(k, 0) for k in keys[1:]]
    labels = [stack("rank", -1), stack("gain", 0.0), stack("copy_step", NEVER)]
    torch.manual_seed(seed)
    model = build().to(device)
    mean, std = x[valid].mean(0), x[valid].std(0)
    batch, steps = 256, epochs * (len(x) // 256)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    losses = []
    for step in range(steps):
        if step % (len(x) // batch) == 0:
            order = torch.randperm(len(x), device=device)
        i = order[(step % (len(x) // batch)) * batch:][:batch]
        loss = loss_of(model((x[i] - mean) / std, *(a[i] for a in others))[..., 0], *(a[i] for a in labels), valid[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
        losses.append(loss.detach())
    losses = torch.stack(losses)
    print(f"  {len(x)} training systems, loss {losses[:20].mean():.3f} -> {losses[-100:].mean():.3f}", flush=True)
    return dict(model=model, mean=mean, std=std, keys=keys)


def scores_of(net, part):
    x, *others = (part[k] for k in net["keys"])
    with torch.no_grad():
        return torch.where(part["valid"], net["model"]((x - net["mean"]) / net["std"], *others)[..., 0], -torch.inf)


def agreement(score, rank, gain):
    """order and top 8 / 16 per system; NaN where the teacher has too few picks."""
    useful = (rank >= 0) & (gain > MIN_GAIN)
    pair = (rank[:, :, None] < rank[:, None, :]) & useful[:, :, None] & useful[:, None, :]
    right = (score[:, :, None] > score[:, None, :]).double() + 0.5 * (score[:, :, None] == score[:, None, :])
    out = [(right * pair).sum((1, 2)) / pair.sum((1, 2))]
    place = score.argsort(1, descending=True).argsort(1)
    for k in (8, 16):
        wanted = useful & (rank < k)
        out.append((wanted & (place < k)).sum(1) / wanted.sum(1))
    return [a.double().cpu().numpy() for a in out]


def evaluate(parts, raw, nets, device):
    """{method: {metric: (test systems,)}} plus robot, scene and solver of each test system."""
    methods = ["rho", *nets, "teacher"]
    out = {m: {k: [] for k in ("order", "top 8", "top 16", "log K", *(f"it. {k}" for k in BUDGETS))} for m in methods}
    info = {k: [] for k in ("robot", "scene", "solver", "world")}
    benches = {}
    for robot, scene, p, test in parts:
        d, idx = raw[robot, scene], np.nonzero(test)[0]
        nf = int(d["meta"]["offset_n"])
        n = int(p["valid"][idx].sum(1).max())
        p = {k: a[idx][:, :n] for k, a in p.items()}
        valid, rho, rank, gain = (p[k] for k in ("valid", "rho", "rank", "gain"))
        G, _, _, rows = reduced_system(d, idx, nf, device)
        for k in BUDGETS:
            if (robot, k) not in benches:
                benches[robot, k] = Bench(d, d["meta"], len(idx), k)
            assert benches[robot, k].W == len(idx)
            benches[robot, k].load(d, idx)
        teacher = torch.where(rank >= 0, -rank.double(), -torch.inf)
        best = captured_gain(G, valid, ranked_rows(teacher, 8))[:, -1]
        for m in methods:
            s = teacher if m == "teacher" else rho.masked_fill(~valid, -torch.inf) if m == "rho" else scores_of(nets[m], p)
            for name, a in zip(("order", "top 8", "top 16"), agreement(s, rank, gain)):
                out[m][name].append(a)
            ratio = captured_gain(G, valid, ranked_rows(s, 8))[:, -1] / best
            out[m]["log K"].append(torch.where(best > MIN_GAIN, ratio, torch.nan).cpu().numpy())
            for k in BUDGETS:
                pick = ranked_rows(s, k)
                pick = torch.where(pick >= 0, torch.gather(rows, 1, pick.clamp(min=0)), -1)
                out[m][f"it. {k}"].append(benches[robot, k].score(pick.cpu().numpy())[0])
        info["robot"] += [robot] * len(idx)
        info["scene"] += [scene] * len(idx)
        info["solver"] += list(d["solver"][idx])
        info["world"] += list(d["world"][idx])
    return ({m: {k: np.concatenate(v) for k, v in r.items()} for m, r in out.items()},
            {k: np.array(v) for k, v in info.items()})


def ranked_rows(score, k):
    """The k rows with the highest score in order, -1 for unused slots."""
    value, row = score.topk(min(k, score.shape[1]), dim=1)
    row = torch.where(torch.isfinite(value), row, -1)
    return torch.nn.functional.pad(row, (0, k - row.shape[1]), value=-1)


def report(result, groups):
    for title, chosen in groups:
        print(f"\n{title} ({chosen.sum()} test systems)")
        print(f"  {'':21s}   order   top 8  top 16   log K " + "".join(f"{f'it. {k}':>13s}" for k in BUDGETS))
        for m, r in result.items():
            share = "".join(f"{np.nanmean(r[k][chosen]):8.1%}" for k in ("order", "top 8", "top 16", "log K"))
            its = "".join(f"{r[k][chosen].mean():8.2f} /{np.percentile(r[k][chosen], 90):3.0f}" for k in (f"it. {b}" for b in BUDGETS))
            print(f"  {m:21s}{share} {its}")


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--data", type=pathlib.Path, default=DATA)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    t0 = time.time()
    parts, raw = load(args.data, args.device)
    print(f"loaded [{time.time() - t0:.0f} s]", flush=True)
    nets = {}
    for name, robots in MODELS.items():
        for seed in range(args.seeds):
            print(f"MLP '{name}', seed {seed}", flush=True)
            nets[f"{name} #{seed}"] = train(parts, robots, seed, args.epochs, args.device)
    print(f"trained [{time.time() - t0:.0f} s]", flush=True)
    torch.save({m: dict(state=n["model"].state_dict(), mean=n["mean"], std=n["std"], inputs=INPUTS)
                for m, n in nets.items()}, args.data / "row_mlp.pt")
    with wp.ScopedDevice(args.device):
        result, info = evaluate(parts, raw, nets, args.device)
    np.savez_compressed(args.data / "row_mlp_eval.npz", **info,
                        **{f"{m}|{k}": a for m, r in result.items() for k, a in r.items()})
    report(result, [("all robots", info["robot"] != ""), *((r, info["robot"] == r) for r in ROBOTS)])
    print(f"\n[{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()
