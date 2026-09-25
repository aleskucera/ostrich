"""Zeroth-order gradient estimators for spline parameters theta (K, 3).

All take the per-timestep losses of antithetic rollouts, lt_plus / lt_minus
(T+1, n), and the directions eps (n, K, 3) with theta +- sigma * eps.

directions   iid    eps ~ N(0, I)
             orth   rows of a random orthogonal matrix scaled to norm sqrt(d)
                    (same second moment as iid, no overlap between directions)
aggregation  plain  g = 1/(2 n sigma) sum_j (L+_j - L-_j) eps_j
             causal knot k only sees loss from the first state its control
                    support can affect onwards ("reward-to-go")
             regress least-squares fit of the antithetic differences
                    (L+ - L-)/(2 sigma) ~ eps . g, minimum-norm for n < d
"""
import numpy as np


def directions(rng, n, K, D, kind):
    d = K * D
    if kind == "iid":
        return rng.standard_normal((n, K, D))
    if kind == "orth":
        out = []
        while len(out) < n:
            q, _ = np.linalg.qr(rng.standard_normal((d, d)))
            out.extend(q.T[: n - len(out)])
        return np.array(out).reshape(n, K, D) * np.sqrt(d)
    raise ValueError(kind)


def knot_starts(W):
    """First control step each knot influences; its control first affects state start+1."""
    return np.array([int(np.argmax(np.abs(W[:, k]) > 0)) for k in range(W.shape[1])])


def estimate(lt_plus, lt_minus, eps, sigma, agg, W=None):
    n = eps.shape[0]
    diff_t = lt_plus - lt_minus                                      # (T+1, n)
    if agg == "plain":
        return np.einsum("j,jkd->kd", diff_t.sum(0), eps) / (2 * n * sigma)
    if agg == "causal":
        starts = knot_starts(W) + 1
        rtg = np.cumsum(diff_t[::-1], 0)[::-1]                       # sum over t >= s
        per_knot = rtg[np.minimum(starts, len(rtg) - 1)]             # (K, n)
        return np.einsum("kj,jkd->kd", per_knot, eps) / (2 * n * sigma)
    if agg == "regress":
        y = diff_t.sum(0) / (2 * sigma)                              # directional derivative samples
        A = eps.reshape(n, -1)
        g, *_ = np.linalg.lstsq(A, y, rcond=None)
        return g.reshape(eps.shape[1:])
    raise ValueError(agg)
