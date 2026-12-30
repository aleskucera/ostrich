"""Does a graph neural network (GNN) rank the contact rows better than the row MLP (train_row_mlp.py)?

Same teacher, data, split and training as the MLP, and also one score per row in one pass. The
difference: the rows exchange messages along row -> body -> body -> row, the structure of

    A_F = J_F Mh J_F^T + C,   Mh = M^-1 - M^-1 J_S^T A_SS^-1 J_S M^-1,   S = joint/control rows.

With u_r = J_r^T / sqrt((A_F)_rr), v_r = Mh u_r and a message phi_i from every row i,

    row -> body    T_b = sum of phi_i u_i u_i^T over the rows i on body b                 (6 x 6)
    body -> row    m_r = sum over the bodies b of v_rb^T T_b v_rb - own echo
                       = sum over i != r of s_ri^2 phi_i,

where s_ri = (A_F)_ri / sqrt((A_F)_rr (A_F)_ii) is the coupling in the teacher's gain. The exchange
between the bodies, sum_b' Mh_bb' T_b' Mh_b'b, is contained in v. A_F itself is never formed.
`load_graph` checks this identity against the pairwise couplings on some systems of every file and
prints the largest error.

Networks, each trained like the MLP ("all" and "no taros"):
    MLP        row MLP, 15 inputs per row
    control    the GNN without rounds, as wide as needed for the same number of weights
    GNN        17 inputs (those of the MLP + EXTRA_INPUTS), ROUNDS rounds
    pair GNN   the GNN with pair_loss instead of the MLP's ranking loss, and one more input: the place of
               the row when the rows are sorted by their total coupling, sum over i != r of s_ri^2
               (no gain of the teacher is used)

The report is that of train_row_mlp.py, plus iterations saved with 95% intervals. For these, whole
worlds are resampled, because the systems of one world are similar; both seeds are averaged first.

Run (from the repo root, on cuda:0), after kaporin_teacher.py:
    PYTHONPATH=. .venv/bin/python test_scripts/deflation/train_row_gnn.py
Output: data/baselines/row_selection/row_gnn.pt (weights) and row_gnn_eval.npz (per test system)
"""

import argparse
import pathlib
import time

import numpy as np
import torch
import warp as wp

from test_scripts.deflation.kaporin_teacher import DATA, ROBOTS, pack_rows, reduced_system, squared_couplings
from test_scripts.deflation.train_row_mlp import (BUDGETS, HIDDEN, INPUTS, MIN_GAIN, MODELS, evaluate, load,
                                                  ranking_loss, report, row_mlp, train)

EXTRA_INPUTS = ("log rho of A_F", "log diag of A_F / diag of A")
PLACE_INPUT = ("log place by total coupling",)
ROUNDS = 3
CONTROL_HIDDEN = 91     # gives the control as many weights as the GNN
GRAPH = ("valid", "body", "u", "v")
SOLVERS = {0: "Kaporin 8", 1: "rho 16", 2: "Jacobi PCR"}


def mlp(*sizes):
    layers = []
    for a, b in zip(sizes, sizes[1:]):
        layers += [torch.nn.Linear(a, b), torch.nn.ReLU()]
    return torch.nn.Sequential(*layers[:-1])


def body_factors(body, u, v):
    """R, Q (B, n, 36 nb), so that Q @ (R^T phi) is the message sum over all rows, own echo included."""
    on_body = torch.nn.functional.one_hot(body.long(), v.shape[2]).to(u.dtype)
    R = torch.einsum("bnx,bni,bnj->bnxij", on_body, u, u).flatten(2)
    Q = torch.einsum("bnxi,bnxj->bnxij", v, v).flatten(2)
    return R, Q


def deliver(R, Q, phi):
    """sum over i != r of s_ri^2 phi_i for every row r."""
    return Q @ (R.transpose(1, 2) @ phi) - (Q * R).sum(-1, keepdim=True) * phi


class RowGNN(torch.nn.Module):
    def __init__(self, hidden=HIDDEN, rounds=ROUNDS, inputs=INPUTS + EXTRA_INPUTS):
        super().__init__()
        self.encoder = mlp(len(inputs), hidden, hidden)
        self.message = torch.nn.ModuleList(torch.nn.Linear(hidden, hidden) for _ in range(rounds))
        self.update = torch.nn.ModuleList(mlp(3 * hidden + 1, hidden, hidden) for _ in range(rounds))
        self.readout = mlp(hidden, hidden, 1)

    def forward(self, x, valid, body, u, v):
        h = self.encoder(x)
        if self.message:
            R, Q = body_factors(body, u, v)
            mask = valid[..., None].to(h.dtype)
            total = deliver(R, Q, mask).clamp(min=0)
        for message, update in zip(self.message, self.update):
            m = deliver(R, Q, message(h) * mask) / (1 + total)
            mean = (h * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp(min=1)
            h = h + update(torch.cat([h, m, torch.log1p(total), mean.expand_as(h)], -1))
        return self.readout(h)


def pair_loss(score, rank, gain, copy_step, valid):
    """Logistic loss on pairs of rows: the row the teacher picks earlier should have the higher score.

    Mean over the pairs of useful picks (gain > MIN_GAIN), the pairs that "order" counts, plus the mean over
    the pairs of a useful pick and any other row. Near-copies count like all rows, so copy_step is not used."""
    useful = (rank >= 0) & (gain > MIN_GAIN)
    wrong = torch.nn.functional.softplus(score[:, None] - score[:, :, None])             # (B, earlier, later)
    both = useful[:, :, None] & useful[:, None] & (rank[:, :, None] < rank[:, None])
    rest = useful[:, :, None] & (valid & ~useful)[:, None]
    return sum(((wrong * p).sum((1, 2)) / p.sum((1, 2)).clamp(min=1)).mean() for p in (both, rest))


# network: how to build it, the entries of a part it gets, its loss, the names of its inputs
NETWORKS = {"MLP": (row_mlp, ("x",), ranking_loss, INPUTS),
            "control": (lambda: RowGNN(CONTROL_HIDDEN, 0), ("x_graph", *GRAPH), ranking_loss, INPUTS + EXTRA_INPUTS),
            "GNN": (RowGNN, ("x_graph", *GRAPH), ranking_loss, INPUTS + EXTRA_INPUTS),
            "pair GNN": (lambda: RowGNN(inputs=INPUTS + EXTRA_INPUTS + PLACE_INPUT), ("x_place", *GRAPH), pair_loss,
                         INPUTS + EXTRA_INPUTS + PLACE_INPUT)}


def row_graph(d, idx, nf, nb, device):
    """Graph of the active contact rows of systems idx, computed in float64, for nb >= N_b bodies.

    Returns body (B, n), u (B, n, 6), v (B, n, nb, 6) and EXTRA_INPUTS (B, n, 2)."""
    def get(name):
        return torch.as_tensor(d[name][idx, 0], device=device)

    mask, bodies = get("constr_active_mask") > 0, get("constr_body_idx").long()
    rows, valid = pack_rows(mask, nf)
    B, n, own_nb = *rows.shape, d["body_inv_mass"].shape[-1]
    J = get("J_values").double() * mask[..., None, None]
    c = torch.where(mask, get("C_values").double() + float(d["regularization"][0]), 1.0)

    JS = torch.zeros(B, nf, own_nb + 1, 6, device=device, dtype=torch.float64)           # last body = ground
    JS.scatter_add_(2, torch.where(bodies < 0, own_nb, bodies)[:, :nf, :, None].expand(-1, -1, -1, 6), J[:, :nf])
    JS = JS[:, :, :own_nb]
    inv_mass, inv_inertia = get("body_inv_mass").double(), get("world_inv_inertia").double()
    inv_inertia = (inv_inertia + inv_inertia.transpose(-1, -2)) / 2
    JSM = torch.cat([JS[..., :3] * inv_mass[:, None, :, None], torch.einsum("bkij,brkj->brki", inv_inertia, JS[..., 3:])],
                    -1).flatten(2)
    L = torch.linalg.cholesky(JSM @ JS.flatten(2).transpose(1, 2) + torch.diag_embed(c[:, :nf]))
    Y = torch.linalg.solve_triangular(L, JSM, upper=False)
    Mh = torch.zeros(B, own_nb, 6, own_nb, 6, device=device, dtype=torch.float64)
    k = torch.arange(own_nb, device=device)
    for i in range(3):
        Mh[:, k, i, k, i] = inv_mass
        for j in range(3):
            Mh[:, k, 3 + i, k, 3 + j] = inv_inertia[:, :, i, j]
    Mh = Mh - (Y.transpose(1, 2) @ Y).view_as(Mh)

    ends = torch.gather(bodies, 1, rows[..., None].expand(-1, -1, 2))
    assert not ((ends >= 0).all(-1) & valid).any(), "a contact row between two bodies is not supported"
    body = ends.amax(-1).clamp(min=0)
    J = torch.gather(J, 1, rows[..., None, None].expand(-1, -1, 2, 6))
    J = (J * (ends >= 0)[..., None]).sum(2)                                              # 0 for rows without a body
    MJ = torch.einsum("bnxij,bnj->bnxi", Mh[torch.arange(B, device=device)[:, None], :, :, body], J)
    c = torch.gather(c, 1, rows)
    stiff = (torch.gather(MJ, 2, body[..., None, None].expand(-1, -1, 1, 6))[:, :, 0] * J).sum(-1).clamp(min=0)
    root = (stiff + c).sqrt()
    v = torch.zeros(B, n, nb, 6, device=device, dtype=torch.float64)
    v[:, :, :own_nb] = MJ / root[..., None, None]
    diag = torch.gather(diagonal(d, idx, device), 1, rows)
    extra = torch.log10(torch.stack([stiff / c, (stiff + c) / diag], -1).clamp(1e-12, 1e12))
    return body, J / root[..., None], v, extra


def diagonal(d, idx, device):
    """diag(A) of systems idx, regularization included."""
    def get(name):
        return torch.as_tensor(d[name][idx, 0], device=device)

    J, body = get("J_values").double(), get("constr_body_idx").long()
    r, slot = torch.arange(len(idx), device=device)[:, None, None], body.clamp(min=0)
    terms = (get("body_inv_mass").double()[r, slot] * (J[..., :3] ** 2).sum(-1)
             + torch.einsum("bnsi,bnsij,bnsj->bns", J[..., 3:], get("world_inv_inertia").double()[r, slot], J[..., 3:]))
    return (terms * (body >= 0)).sum(2) + get("C_values").double() + float(d["regularization"][0])


def place_input(p, batch=560):
    """PLACE_INPUT (S, n, 1): ln(1 + place) of every row, 0 = largest total coupling."""
    out = []
    for s in range(0, len(p["valid"]), batch):
        valid, body, u, v = (p[k][s:s + batch] for k in GRAPH)
        total = deliver(*body_factors(body, u, v), valid[..., None].float())[..., 0].masked_fill(~valid, -torch.inf)
        order = torch.argsort(total, dim=1, descending=True, stable=True)
        out.append(torch.log1p(torch.argsort(order, dim=1).float()) * valid)
    return torch.cat(out)[..., None]


def load_graph(parts, raw, device, batch=560, checked=32):
    """Add the graph and the inputs x_graph and x_place to the parts of train_row_mlp.load."""
    nb = max(d["body_inv_mass"].shape[-1] for d in raw.values())
    error = 0.0
    for robot, scene, p, _ in parts:
        d, n = raw[robot, scene], p["valid"].shape[1]
        nf, S = int(d["meta"]["offset_n"]), len(d["b"])
        chunks = [row_graph(d, np.arange(s, min(s + batch, S)), nf, nb, device) for s in range(0, S, batch)]
        body, u, v, extra = (torch.cat([torch.nn.functional.pad(a, (0, 0) * (a.dim() - 2) + (0, n - a.shape[1]))
                                        .to(torch.int64 if a.dtype == torch.int64 else torch.float32)
                                        for a in column]) for column in zip(*chunks))
        keep = p["valid"][..., None]
        p |= dict(body=body, u=u * keep, v=v * keep[..., None], x_graph=torch.cat([p["x"], extra * keep], -1))
        p["x_place"] = torch.cat([p["x_graph"], place_input(p)], -1)

        idx = np.linspace(0, S - 1, checked).astype(int)
        # the recorded float32 inertia is asymmetric by 1e-7, which the elimination turns into up to 1e-4
        inertia = d["world_inv_inertia"].astype(np.float64)
        G, _, valid, _ = reduced_system(d | dict(world_inv_inertia=(inertia + inertia.swapaxes(-1, -2)) / 2), idx, nf, device)
        m = valid.shape[1]
        phi = torch.rand(checked, m, 4, device=device) * valid[..., None]
        message = deliver(*body_factors(p["body"][idx, :m], p["u"][idx, :m], p["v"][idx, :m]), phi)
        error = max(error, float((message - squared_couplings(G, valid) @ phi.double()).abs().max()))
    print(f"largest error of the messages against the pairwise couplings: {error:.1e}", flush=True)
    assert error < 1e-5


def saved(a, b, cluster, samples=10000):
    """Mean of b - a (iterations a saves over b) and its 95% interval, resampling whole clusters."""
    _, c = np.unique(cluster, return_inverse=True)
    total, count = np.bincount(c, b - a), np.bincount(c)
    pick = np.random.default_rng(0).multinomial(len(count), np.full(len(count), 1 / len(count)), samples)
    return (b - a).mean(), *np.percentile(pick @ total / (pick @ count), (2.5, 97.5))


def report_saved(result, info, groups, seeds):
    cluster = np.array([f"{a} {b} {c} {d}" for a, b, c, d in zip(*(info[k] for k in ("robot", "scene", "solver", "world")))])
    for title, chosen in groups:
        print(f"\nIterations saved, mean [95% interval]: {title} "
              f"({chosen.sum()} systems, {len(np.unique(cluster[chosen]))} worlds)")
        for model in MODELS:
            for k in BUDGETS:
                def its(name):
                    names = [f"{name} {model} #{s}" for s in range(seeds)] if name in NETWORKS else [name]
                    return np.mean([result[m][f"it. {k}"][chosen] for m in names], axis=0)
                for net, others in (("GNN", ("MLP", "control", "rho")), ("pair GNN", ("GNN", "MLP", "rho"))):
                    line = "".join("   over {} {:+.2f} [{:+.2f}, {:+.2f}]".format(
                        o, *saved(its(net), its(o), cluster[chosen])) for o in others)
                    print(f"  {model:9s} {k:2d} rows  {net:8s}{line}")


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--data", type=pathlib.Path, default=DATA)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    t0 = time.time()
    parts, raw = load(args.data, args.device)
    load_graph(parts, raw, args.device)
    print(f"loaded [{time.time() - t0:.0f} s]", flush=True)
    nets = {}
    for name, (build, keys, loss_of, _) in NETWORKS.items():
        print(f"{name}: {sum(w.numel() for w in build().parameters())} weights", flush=True)
        for model, robots in MODELS.items():
            for seed in range(args.seeds):
                nets[f"{name} {model} #{seed}"] = train(parts, robots, seed, args.epochs, args.device, build, keys,
                                                        loss_of)
    print(f"trained [{time.time() - t0:.0f} s]", flush=True)
    torch.save({m: dict(state=n["model"].state_dict(), mean=n["mean"], std=n["std"],
                        inputs=next(names for _, keys, _, names in NETWORKS.values() if keys == n["keys"]))
                for m, n in nets.items()}, args.data / "row_gnn.pt")
    with wp.ScopedDevice(args.device):
        result, info = evaluate(parts, raw, nets, args.device)
    np.savez_compressed(args.data / "row_gnn_eval.npz", **info,
                        **{f"{m}|{k}": a for m, r in result.items() for k, a in r.items()})
    groups = [("all robots", info["robot"] != ""), *((r, info["robot"] == r) for r in ROBOTS),
              *((f"driven by {name}", info["solver"] == s) for s, name in SOLVERS.items())]
    report(result, groups)
    report_saved(result, info, groups, args.seeds)
    print(f"\n[{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()
