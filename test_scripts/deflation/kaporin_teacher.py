"""Teacher for the row selection: greedy Kaporin ranking of all active contact rows.

For every system of record_row_dataset.py, in float64: eliminate the joint/control rows, score all
remaining contact rows by the drop in the Kaporin number that eliminating them would give, take the
best one, eliminate it, score again, and so on. Same rule as the engine's
deflation_row_score = "kaporin", but without a limit on the number of rows: it ends when no row with
diagonal >= (1 + MIN_RHO) c has a gain. Rows that are left then are not ranked.

Output: data/baselines/row_selection/teacher_{robot}_{scene}.npz, arrays (systems, contact rows)
aligned with rows offset_n: of the dataset:
    rank        0 = picked first; -1 = not ranked (inactive, or no gain left)
    gain        drop in log K when the row was picked, 0 if not ranked
    copy_step   rank of the first pick that the row is a near-copy of (squared coupling > COPY_S2
                before any contact row is eliminated); NEVER if there is none
The gains of a system add up to its total drop in log K; the largest error of that sum is printed.

Run (from the repo root, on cuda:0):
    PYTHONPATH=. .venv/bin/python test_scripts/deflation/kaporin_teacher.py
"""

import argparse
import pathlib
import time

import numpy as np
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = REPO_ROOT / "data/baselines/row_selection"
ROBOTS = ("helhest", "taros6", "jackal")
SCENES = ("flat", "surface", "stairs", "back", "tip", "ridge", "spike")
MIN_RHO = 1e-3          # KAPORIN_MIN_RHO of the engine
COPY_S2 = 0.9
NEVER = 32767


def pack_rows(mask, nf):
    """Active contact rows moved to the front: row indices (B, n) and which of them are real."""
    n = int(mask[:, nf:].sum(1).max())
    rows = torch.argsort((~mask[:, nf:]).int(), dim=1, stable=True)[:, :n] + nf
    return rows, torch.gather(mask, 1, rows)


def reduced_system(d, idx, nf, device):
    """A_F on the active contact rows of systems idx after eliminating the nf joint/control rows.

    Returns G = A_F (B, n, n), c = C + regularization (B, n), valid (B, n), rows (B, n)."""
    def get(name):
        return torch.as_tensor(d[name][idx, 0], device=device)

    mask = get("constr_active_mask") > 0
    contact, valid = pack_rows(mask, nf)
    B, nb = len(contact), d["body_inv_mass"].shape[-1]
    rows = torch.cat([torch.arange(nf, device=device).expand(B, nf), contact], 1)
    active = torch.gather(mask, 1, rows)
    body = torch.gather(get("constr_body_idx").long(), 1, rows[..., None].expand(-1, -1, 2))
    J2 = torch.gather(get("J_values").double(), 1, rows[..., None, None].expand(-1, -1, 2, 6)) * active[..., None, None]
    J = torch.zeros(*rows.shape, nb + 1, 6, device=device, dtype=torch.float64)      # last body = ground
    J.scatter_add_(2, torch.where(body < 0, nb, body)[..., None].expand(-1, -1, -1, 6), J2)
    J = J[:, :, :nb]
    MJ = torch.cat([J[..., :3] * get("body_inv_mass").double()[:, None, :, None],
                    torch.einsum("bkij,brkj->brki", get("world_inv_inertia").double(), J[..., 3:])], -1)
    c = torch.gather(get("C_values").double(), 1, rows) + float(d["regularization"][0])
    c = torch.where(active, c, 1.0)
    A = J.flatten(2) @ MJ.flatten(2).transpose(1, 2) + torch.diag_embed(c)
    L = torch.linalg.cholesky(A[:, :nf, :nf])
    Y = torch.linalg.solve_triangular(L, A[:, :nf, nf:], upper=False)
    G = A[:, nf:, nf:] - Y.transpose(1, 2) @ Y
    return (G + G.transpose(1, 2)) / 2, c[:, nf:], valid, contact


def squared_couplings(G, free):
    """s_ri^2 = G_ri^2 / (G_rr G_ii) between different free rows, 0 elsewhere."""
    d = torch.where(free, G.diagonal(dim1=1, dim2=2), 1.0)
    s2 = G ** 2 / (d[:, :, None] * d[:, None, :]) * (free[:, :, None] & free[:, None, :])
    s2.diagonal(dim1=1, dim2=2).zero_()
    return s2


def kaporin_gain(G, free):
    return -torch.log1p(-squared_couplings(G, free).clamp(max=1 - 1e-15)).sum(2)


def eliminate(G, free, p, live):
    """Eliminate row p[i] of the systems with live[i]; G and free are changed in place."""
    r = torch.arange(len(G), device=G.device)
    pivot = torch.where(live, G[r, p, p], 1.0)
    col = G[r, :, p] / pivot.sqrt()[:, None] * live[:, None] * free
    G -= col[:, :, None] * col[:, None, :]
    free[r[live], p[live]] = False


def greedy_kaporin(G, c, valid):
    """Picks (B, n) in order, -1 when nothing is left, and the gain of each."""
    G, free = G.clone(), valid.clone()
    picks = torch.full(valid.shape, -1, device=G.device)
    gain = torch.zeros(valid.shape, device=G.device, dtype=G.dtype)
    for m in range(valid.shape[1]):
        g = kaporin_gain(G, free)
        g = torch.where(free & (G.diagonal(dim1=1, dim2=2) >= (1 + MIN_RHO) * c), g, 0.0)
        best, p = g.max(1)
        live = best > 0
        if not live.any():
            break
        picks[live, m], gain[live, m] = p[live], best[live]
        eliminate(G, free, p, live)
    return picks, gain


def captured_gain(G, valid, picks):
    """Drop in log K after each of the given picks (B, k), in the given order; -1 = no pick."""
    G, free = G.clone(), valid.clone()
    out = torch.zeros(picks.shape, device=G.device, dtype=G.dtype)
    for m in range(picks.shape[1]):
        live, p = picks[:, m] >= 0, picks[:, m].clamp(min=0)
        out[:, m] = torch.gather(kaporin_gain(G, free), 1, p[:, None])[:, 0] * live
        eliminate(G, free, p, live)
    return out.cumsum(1)


def log_kaporin(G, free):
    """-log det of the free block of G scaled to a unit diagonal."""
    d = torch.where(free, G.diagonal(dim1=1, dim2=2), 1.0)
    B = G / (d[:, :, None] * d[:, None, :]).sqrt() * (free[:, :, None] & free[:, None, :])
    B.diagonal(dim1=1, dim2=2).fill_(1.0)
    return -2 * torch.linalg.cholesky(B).diagonal(dim1=1, dim2=2).log().sum(1)


def label(d, nf, device, batch=560):
    """rank, gain and copy_step for all systems of one file, and the largest error of the gain sum."""
    S, nc = d["constr_active_mask"].shape[0], d["constr_active_mask"].shape[-1] - nf
    out = dict(rank=np.full((S, nc), -1, np.int16), gain=np.zeros((S, nc), np.float32),
               copy_step=np.full((S, nc), NEVER, np.int16))
    error = 0.0
    for start in range(0, S, batch):
        idx = np.arange(start, min(start + batch, S))
        G, c, valid, rows = reduced_system(d, idx, nf, device)
        picks, gain = greedy_kaporin(G, c, valid)
        B, n = valid.shape
        i, m = torch.nonzero(picks >= 0, as_tuple=True)
        rank = torch.full((B, n), -1, device=device)
        rank[i, picks[i, m]] = m
        row_gain = torch.zeros((B, n), device=device, dtype=torch.float64)
        row_gain[i, picks[i, m]] = gain[i, m]
        near = squared_couplings(G, valid) > COPY_S2
        near_rank = torch.where(near & (rank[:, None, :] >= 0), rank[:, None, :], NEVER)
        copy_step = near_rank.min(2).values

        # check: the gains add up to log K before minus log K after all picks
        rest, free = G.clone(), valid.clone()
        for k in range(n):
            if not (picks[:, k] >= 0).any():
                break
            eliminate(rest, free, picks[:, k].clamp(min=0), picks[:, k] >= 0)
        batch_error = float((log_kaporin(G, valid) - log_kaporin(rest, free) - gain.sum(1)).abs().max())
        assert np.isfinite(batch_error)
        error = max(error, batch_error)

        s, col, ok = idx[:, None].repeat(n, 1), rows.cpu().numpy() - nf, valid.cpu().numpy()
        for name, a in (("rank", rank), ("gain", row_gain), ("copy_step", copy_step)):
            out[name][s[ok], col[ok]] = a.cpu().numpy()[ok]
    return out, error


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data", type=pathlib.Path, default=DATA)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    for robot in ROBOTS:
        for scene in SCENES:
            t0 = time.time()
            z = np.load(args.data / f"{robot}_{scene}.npz", allow_pickle=True)
            nf = int(z["meta"][0]["offset_n"])
            d = {n: z[n] for n in ("J_values", "constr_body_idx", "constr_active_mask", "C_values", "body_inv_mass",
                                   "world_inv_inertia", "regularization")}
            out, error = label(d, nf, args.device)
            np.savez_compressed(args.data / f"teacher_{robot}_{scene}.npz", **out)
            ranked = (out["rank"] >= 0).sum(1)
            useful = (out["gain"] > 0.01).sum(1)
            print(f"{robot:8s} {scene:8s} systems {len(ranked)}  active rows {(d['constr_active_mask'][:, 0, nf:] > 0).sum(1).mean():5.1f}"
                  f"  ranked {ranked.mean():4.1f}  with gain > 0.01 {useful.mean():4.1f}  unranked systems {(ranked == 0).sum():3d}"
                  f"  max error of the gain sum {error:.1e}  {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
