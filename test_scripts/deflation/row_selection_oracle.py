"""Go / no-go test: can any choice of 8 contact rows beat rho top-16 in the engine's solver?

For sampled systems of record_row_dataset.py this measures the iterations of the engine's own
float32 DeflatedPCRSolver (cap 26, tol = atol = 1e-3) with these rows after the joint/control
block:

    none                 joint/control rows only (plain DPCR); systems where it needs at least
                         HARD iterations are also reported on their own as "hard"
    rho k, kaporin k     the engine's rules, k = 8 and 16
    oracle k             the best rows found by a local search on the float32 iterations of
                         the system itself. It starts from rho, Kaporin and random mixtures of
                         both, then repeatedly swaps rows of the best sets.

The oracle sees the right-hand side, which no network would, so it bounds from above what a
network that picks k rows can reach. Picking the best of many sets also rewards lucky
rounding; the columns "perturbed" therefore repeat the solve with the same rows and the
right-hand side changed by 1% noise per row.

Every world of a batch is one (system, row set) pair. A world's iterations are read from the
residual history, so they do not depend on the other worlds. The score of a row set is its
iteration count plus the residual relative to the tolerance as a tie-break. A set whose factor
fails counts as the cap; for the engine's rho rule the fallback applies, as in the engine.

Run (from the repo root, on cuda:0):
    PYTHONPATH=. .venv/bin/python test_scripts/deflation/row_selection_oracle.py [--robot R]
Output: data/baselines/row_selection/oracle_{robot}.npz, and a table on stdout.
"""

import argparse
import pathlib
import time
from types import SimpleNamespace as NS

import numpy as np
import warp as wp
from ostrich.optim.deflation import DeflatedPCRSolver, DeflationPreconditioner, RowDeflation, _diag_kernel
from ostrich.optim.system_operator import SystemLinearData, SystemOperator

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = REPO_ROOT / "data/baselines/row_selection"
SCENES = ("flat", "surface", "stairs", "back", "tip", "ridge", "spike")
CAP, TOL = 26, 1e-3
HARD = 8
KEYS = ("J_values", "constr_body_idx", "constr_active_mask", "C_values", "body_inv_mass", "world_inv_inertia", "b")
DTYPES = dict(J_values=wp.spatial_vector, constr_body_idx=wp.int32, world_inv_inertia=wp.mat33)


class Bench:
    """The engine's DPCR on a batch of W recorded systems, with rows by rule or given."""

    def __init__(self, sample, meta, W, k, rule="rho"):
        nc, self.nf, self.W, self.k = int(meta["N_c"]), int(meta["offset_n"]), W, k
        dev = wp.get_device()
        reg = float(sample["regularization"][0])
        a = {n: wp.array(np.repeat(sample[n][:1, 0], W, axis=0), dtype=DTYPES.get(n, wp.float32)) for n in KEYS}
        kk = RowDeflation.padded_size(self.nf + k, dev)
        full = {n: NS(full=a[n]) for n in ("J_values", "constr_body_idx", "constr_active_mask", "C_values")}
        data = NS(**full, world_inv_inertia=a["world_inv_inertia"],
                  deflation_rows=wp.zeros((W, kk), dtype=wp.int32), deflation_L=wp.zeros((W, kk, kk), dtype=wp.float32))
        engine = NS(dims=NS(N_w=W, N_c=nc, N_b=int(meta["N_b"]), num_worlds=W, num_constraints=nc), device=dev,
                    data=data, ostrich_model=NS(body_inv_mass=a["body_inv_mass"]))
        self.a, self.engine = a, engine
        self.df = RowDeflation(engine, self.nf, k, reg, einv_mode="triangular", row_score=rule)
        self.op = SystemOperator(SystemLinearData.from_engine(engine), dev, reg)
        self.pc = DeflationPreconditioner(engine, reg, self.df, schur=True)
        self.solver = DeflatedPCRSolver(self.op, self.df, CAP, W, nc, dev)
        self.x = wp.zeros((W, nc), dtype=wp.float32)
        self.given = wp.zeros((W, kk), dtype=wp.int32)
        with wp.ScopedCapture() as c:
            self.pc.update()
        self._rule = c.graph
        with wp.ScopedCapture() as c:
            wp.launch(_diag_kernel, dim=(W, nc), inputs=[*self.df._system_inputs(), reg], outputs=[self.df.diag])
            wp.copy(self.df.rows, self.given)
            self.df._build_az()
            self.df._factor(True)
            self.df.schur_inv_diag(self.pc._P_inv_diag)
        self._given = c.graph
        with wp.ScopedCapture() as c:
            self.x.zero_()
            self.solver.solve(self.op, a["b"], self.x, self.pc, CAP, TOL, TOL, log=True)
        self._solve = c.graph

    def load(self, d, idx):
        for n in KEYS:
            self.a[n].assign(d[n][idx, 0])
        b = d["b"][idx, 0].astype(np.float64)
        self.tol_sq = np.maximum(TOL ** 2 * (b ** 2).sum(axis=1), TOL ** 2)

    def select(self):
        """Rows chosen by the rule, (W, k), -1 for unused slots."""
        wp.capture_launch(self._rule)
        return self.df.rows.numpy()[:, self.nf:self.nf + self.k]

    def score(self, picks=None):
        """(iterations, score) per world, with the rows of the last `select` or with `picks`."""
        failed = np.zeros(self.W, bool)
        if picks is not None:
            rows = np.full(self.given.shape, -1, dtype=np.int32)
            rows[:, :self.nf] = np.arange(self.nf)
            rows[:, self.nf:self.nf + self.k] = picks
            self.given.assign(rows)
            wp.capture_launch(self._given)
            failed = self.df.factor_failure.numpy() != 0
        wp.capture_launch(self._solve)
        h = self.solver.history_r_sq.numpy().astype(np.float64)[:int(self.solver.iter_count.numpy()[0]) + 1]
        h = np.where(np.isfinite(h), h, np.inf) / self.tol_sq
        ok = h <= 1.0
        its = np.where(ok.any(axis=0), ok.argmax(axis=0), CAP)
        its[failed] = CAP
        rel = np.sqrt(np.minimum(h[np.minimum(its, len(h) - 1), np.arange(self.W)], 1e12))
        return its, its + np.where(its < CAP, 0.5 * np.minimum(rel, 1.0), 0.0) + failed + (its >= CAP) * rel / 1e6


def propose(rng, best, contact, C, seeds=None):
    """C candidate row sets for one system: seeds first, then swaps of 1-3 rows of the best."""
    k = len(best)
    out = np.repeat(best[None], C, axis=0)
    first = 0
    if seeds is not None:
        out[:len(seeds)] = seeds
        first = len(seeds)
    pool = np.unique(np.concatenate(seeds)) if seeds is not None else None
    for c in range(first, C):
        if pool is not None and c % 2 == 0:              # mixture of the rules' rows
            p = pool[pool >= 0]
            pick = rng.permutation(p)[:k]
            out[c] = -1
            out[c, :len(pick)] = pick
            continue
        s = out[c]
        for slot in rng.choice(k, rng.integers(1, 4), replace=False):
            s[slot] = rng.choice(contact)
        u = np.unique(s[s >= 0])                         # no row twice
        s[:] = -1
        s[:len(u)] = u
    return out


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--robot", choices=["helhest", "taros6", "jackal"], default="jackal")
    ap.add_argument("--systems", type=int, default=16, help="per scene")
    ap.add_argument("--candidates", type=int, default=64, help="row sets per system and round")
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--ks", type=int, nargs="+", default=[8, 16])
    ap.add_argument("--data", type=pathlib.Path, default=DATA)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    t0, rng, C = time.time(), np.random.default_rng(0), args.candidates
    names = ["none"] + [f"{r} {k}" for k in args.ks for r in ("rho", "kaporin", "oracle")]
    res = {n: [] for n in names + [f"{n} perturbed" for n in names]}
    scene_of, curve, differ = [], {k: [] for k in args.ks}, {k: [] for k in args.ks}
    with wp.ScopedDevice(args.device):
        benches = {}
        for scene in SCENES:
            z = np.load(args.data / f"{args.robot}_{scene}.npz", allow_pickle=True)
            d, meta = {n: z[n] for n in (*KEYS, "regularization")}, z["meta"][0]
            nf, S = int(meta["offset_n"]), args.systems
            idx = np.sort(rng.choice(len(d["b"]), S, replace=False))
            noisy = {**d, "b": d["b"].copy()}
            noisy["b"][idx] *= 1.0 + 0.01 * rng.standard_normal(noisy["b"][idx].shape).astype(np.float32)
            contact = [np.nonzero(d["constr_active_mask"][i, 0, nf:] > 0)[0] + nf for i in idx]
            scene_of += [scene] * S
            for k in args.ks:
                if k not in benches:
                    benches[k] = {r: Bench(d, meta, S, k, r) for r in ("rho", "kaporin")}
                    benches[k]["search"] = Bench(d, meta, S * C, k)
                rows = {}
                for r in ("rho", "kaporin"):
                    B = benches[k][r]
                    B.load(d, idx)
                    rows[r] = B.select()
                    res[f"{r} {k}"].append(B.score()[0])
                    B.load(noisy, idx)
                    B.select()
                    res[f"{r} {k} perturbed"].append(B.score()[0])
                B = benches[k]["search"]
                if k == args.ks[0]:
                    for name, data in (("none", d), ("none perturbed", noisy)):
                        B.load(data, np.repeat(idx, C))
                        res[name].append(B.score(np.full((S * C, k), -1))[0].reshape(S, C)[:, 0])
                B.load(d, np.repeat(idx, C))
                best, best_score, best_its = rows["kaporin"].copy(), np.full(S, np.inf), np.full(S, CAP)
                hist = []
                for rnd in range(args.rounds):
                    cand = np.concatenate([
                        propose(rng, best[s], contact[s], C, [rows["rho"][s], rows["kaporin"][s]] if rnd == 0 else None)
                        for s in range(S)])
                    its, score = B.score(cand)
                    its, score = its.reshape(S, C), score.reshape(S, C)
                    j = score.argmin(axis=1)
                    better = score[np.arange(S), j] < best_score
                    best[better] = cand.reshape(S, C, k)[np.arange(S), j][better]
                    best_its[better], best_score[better] = its[np.arange(S), j][better], score[np.arange(S), j][better]
                    if rnd == 0:                         # the given-rows path must agree with the rules
                        for c, r in enumerate(("rho", "kaporin")):
                            differ[k].append(np.abs(its[:, c] - res[f"{r} {k}"][-1]))
                    hist.append(best_its.copy())
                curve[k].append(np.array(hist))
                res[f"oracle {k}"].append(best_its)
                B.load(noisy, np.repeat(idx, C))
                res[f"oracle {k} perturbed"].append(B.score(np.repeat(best, C, axis=0))[0].reshape(S, C)[:, 0])
            print(f"{args.robot} {scene} done [{time.time() - t0:.0f} s]", flush=True)
    res = {n: np.concatenate(v) for n, v in res.items()}
    scene_of = np.array(scene_of)
    np.savez(args.data / f"oracle_{args.robot}.npz", scene=scene_of, **res)
    print(f"\n{args.robot}: float32 iterations mean / p90, then (perturbed right-hand side)")
    print(f"{'':9s}" + "".join(f"{n:>21s}" for n in names))
    hard = res["none"] >= HARD
    for s, m in (*((s, scene_of == s) for s in SCENES), ("all", hard | True), (f"hard {hard.sum()}", hard)):
        print(f"{s:9s}" + "".join(f"{res[n][m].mean():7.2f} /{np.percentile(res[n][m], 90):3.0f}"
                                  f" ({res[n + ' perturbed'][m].mean():5.2f}) " for n in names))
    for k in args.ks:
        print(f"hard systems, {k} rows: share where the oracle saves at least 1 / 2 iterations over rho 16: " +
              " / ".join(f"{np.mean(res['rho 16 perturbed'][hard] - res[f'oracle {k} perturbed'][hard] >= v):.0%}" for v in (1, 2)))
        a = np.concatenate(differ[k])
        print(f"check, {k} rows: the rules' rows given explicitly need the same iterations in {np.mean(a == 0):.0%} "
              f"of the solves, within 1 in {np.mean(a <= 1):.0%}, max difference {a.max()}")
        c = np.concatenate(curve[k], axis=1).mean(axis=1)
        print(f"search, {k} rows: mean iterations after each round " + " ".join(f"{v:.2f}" for v in c))


if __name__ == "__main__":
    main()
