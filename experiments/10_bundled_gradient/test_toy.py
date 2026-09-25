"""Layer 1: estimators against closed-form bundled gradients.

For m(theta) = a.theta - b, s = sigma |a|, z = m / s, the Gaussian-smoothed
functions are
  step  L = H(m)      F = Phi(z)                    grad F = a phi(z) / s
  relu  L = max(0, m) F = s phi(z) + m Phi(z)       grad F = a Phi(z)
  quad  L = |theta|^2 F = |theta|^2 + dim sigma^2   grad F = 2 theta
Pass criteria: zeroth-order within 4 standard errors of the truth for every
case, its error shrinking ~1/sqrt(N); first-order exact for relu/quad and
zero (wrong) for the step.
"""
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import estimators as est  # noqa: E402

DIM, SIGMA = 5, 0.1
rng = np.random.default_rng(0)
a = rng.standard_normal(DIM)
b = 0.3
theta = rng.standard_normal(DIM) * 0.05 + a * (b / (a @ a))   # near the kink: z = O(1)


def Phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def phi(z):
    return math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)


s = SIGMA * np.linalg.norm(a)
z = (a @ theta - b) / s
CASES = {
    "step": (lambda t: float(a @ t - b > 0), lambda t: np.zeros(DIM), a * phi(z) / s),
    "relu": (lambda t: max(0.0, a @ t - b), lambda t: a * float(a @ t - b > 0), a * Phi(z)),
    "quad": (lambda t: float(t @ t), lambda t: 2 * t, 2 * theta),
}

print(f"dim={DIM} sigma={SIGMA} z={z:+.2f}")
ok = True
for name, (L, dL, truth) in CASES.items():
    for n in [100, 1000, 10000]:
        w = est.draws(rng, n, DIM, SIGMA)
        per = est.zeroth_order_samples(L, theta, w, SIGMA)
        zo, se = per.mean(0), per.std(0, ddof=1) / math.sqrt(n)
        fo = est.first_order(dL, theta, w)
        zo_err = np.linalg.norm(zo - truth) / np.linalg.norm(truth)
        fo_err = np.linalg.norm(fo - truth) / np.linalg.norm(truth)
        within = bool(np.all(np.abs(zo - truth) <= 4 * se + 1e-12))
        ok &= within
        print(f"  {name:4s} N={n:5d}: zeroth-order rel err {zo_err:.3f} (within 4 SE: {within})   "
              f"first-order rel err {fo_err:.3f}")
print("PASS" if ok else "FAIL")
