"""Layer 2 analysis: exact bundled derivative along the scanned line vs the
estimators.

With L(u) and the adjoint slope a(u) on a fine grid, for noise s ~ N(0, sigma^2)
along the line:
  gold   F'(t)  = int L(u) (u - t)/sigma^2 phi_sigma(u - t) du   (jumps included)
  first  FO(t)  = int a(u) phi_sigma(u - t) du                    (mean exact slope)
  zeroth ZO_N(t): antithetic estimator with N draws, simulated from the scanned
         losses (nearest grid point, <= 2.5e-4 away), repeated to get its spread.
"""
import pathlib
import sys

import numpy as np

D = pathlib.Path(sys.argv[1])
ch = [np.load(f) for f in sorted(D.glob("chunk_*.npz"))]
assert all(np.allclose(c["d"], ch[0]["d"]) for c in ch), "workers disagree on d"
idx = np.concatenate([c["idx"] for c in ch]); order = np.argsort(idx)
u = np.concatenate([c["u"] for c in ch])[order]
L = np.concatenate([c["loss"] for c in ch])[order]
a = np.concatenate([c["slope"] for c in ch])[order]
du = u[1] - u[0]
i0 = int(np.argmin(np.abs(u)))

jumps = np.abs(np.diff(L))
big = jumps > 10 * np.median(jumps)
print(f"{len(u)} points, u in [{u[0]:.2f}, {u[-1]:.2f}], L in [{L.min():.4f}, {L.max():.4f}]")
print(f"roughness: median |dL| per 5e-4 step {np.median(jumps):.1e}, {big.sum()} jumps > 10x median "
      f"(largest {jumps.max():.1e}); hard adjoint slope at u=0: {a[i0]:+.4f}")
lo, hi = np.percentile(L, [1, 99])
fit = np.polyfit(u, L, 1)[0]
print(f"straight-line fit slope over the whole line: {fit:+.4f}")


def phi(x, s):
    return np.exp(-0.5 * (x / s) ** 2) / (s * np.sqrt(2 * np.pi))


rng = np.random.default_rng(0)
print("\n sigma |  gold F'(0) | first-order | rel err |  zeroth-order N=8 / 32 / 128 (mean, spread = sd/|gold|)")
for sigma in [0.005, 0.01, 0.02, 0.05, 0.1]:
    k = phi(u - u[i0], sigma)
    gold = np.sum(L * (u - u[i0]) / sigma**2 * k) * du
    fo = np.sum(a * k) * du
    zo = []
    for n in [8, 32, 128]:
        reps = []
        for _ in range(2000):
            s = rng.standard_normal(n) * sigma
            ip = np.clip(np.rint((u[i0] + s - u[0]) / du).astype(int), 0, len(u) - 1)
            im = np.clip(np.rint((u[i0] - s - u[0]) / du).astype(int), 0, len(u) - 1)
            reps.append(np.mean((L[ip] - L[im]) * s) / (2 * sigma**2))
        reps = np.array(reps)
        zo.append(f"{reps.mean():+.4f} ({reps.std() / abs(gold):.2f})")
    print(f" {sigma:5.3f} | {gold:+11.4f} | {fo:+11.4f} | {abs(fo - gold) / abs(gold):7.2f} | " + " / ".join(zo))

# first-order vs gold along the line (does the bias persist away from u=0?)
print("\n first-order vs gold across t in [-0.3, 0.3]:")
for sigma in [0.01, 0.02, 0.05, 0.1]:
    ts = np.arange(-0.3, 0.3001, 0.01)
    G, F = [], []
    for t in ts:
        k = phi(u - t, sigma)
        G.append(np.sum(L * (u - t) / sigma**2 * k) * du)
        F.append(np.sum(a * k) * du)
    G, F = np.array(G), np.array(F)
    print(f"  sigma={sigma:5.3f}: rel err ||FO - gold|| / ||gold|| = {np.linalg.norm(F - G) / np.linalg.norm(G):.2f}, "
          f"corr {np.corrcoef(F, G)[0, 1]:+.2f}, mean gold {G.mean():+.4f} vs mean FO {F.mean():+.4f}")
