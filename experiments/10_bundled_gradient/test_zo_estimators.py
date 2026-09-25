"""Toy check of zo_estimators: x_t = sum_{s<t} (W theta)_s, loss = sum_t |x_t - r_t|^2
(time-structured like the terrain loss). Exact gradient by central differences
(the toy is quadratic, so they are exact up to round-off)."""
import pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "3_gradient_quality_box2"))
import zo_estimators as Z
from optimize_ostrich import make_interp_matrix
T, K, D, sigma = 125, 10, 3, 0.3
W, _ = make_interp_matrix(T, K)
rng = np.random.default_rng(0)
r = np.cumsum(rng.standard_normal((T + 1, D)), 0) * 0.1
theta = rng.standard_normal((K, D))
def step_losses(th):                      # th (n, K, D) -> (T+1, n)
    u = np.einsum("tk,nkd->tnd", W, th)
    x = np.concatenate([np.zeros((1, th.shape[0], D)), np.cumsum(u, 0) * 0.08], 0)
    return np.sum((x - r[:, None]) ** 2, -1)
g_true = np.zeros((K, D))
for k in range(K):
    for d in range(D):
        e = np.zeros((K, D)); e[k, d] = 1e-5
        g_true[k, d] = (step_losses((theta + e)[None]).sum() - step_losses((theta - e)[None]).sum()) / 2e-5
print(f"{'estimator':16s} " + "  ".join(f"N={n:2d} cos / rel err" for n in (4, 8, 16)))
for kind in ("iid", "orth"):
    for agg in ("plain", "causal", "regress"):
        cells = []
        for n in (4, 8, 16):
            cs, es = [], []
            for _ in range(300):
                eps = Z.directions(rng, n, K, D, kind)
                g = Z.estimate(step_losses(theta + sigma * eps), step_losses(theta - sigma * eps), eps, sigma, agg, W)
                cs.append(g.ravel() @ g_true.ravel() / (np.linalg.norm(g) * np.linalg.norm(g_true)))
                es.append(np.linalg.norm(g - g_true) / np.linalg.norm(g_true))
            cells.append(f"{np.mean(cs):+.2f} / {np.median(es):5.2f}   ")
        print(f"{kind + '+' + agg:16s} " + "  ".join(cells))
