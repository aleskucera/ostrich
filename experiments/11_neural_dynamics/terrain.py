"""A large shared terrain for the neural-dynamics datasets: one heightfield
(Newton's native collider, static, global to all worlds) and the matching
torch height/normal query for the contact features.

The surface is a sum of plane waves in random directions, in two bands:
    macro  wavelengths 2-10 m, each wave with max slope 0.02-0.08 (hills)
    micro  wavelengths 0.5-1.5 m, amplitudes 0.5-2 cm (wheel-scale bumps)
Heights are sampled on a regular grid with spacing `cell`; H[r, c] is the height
at x = x0 + c * cell, y = y0 + r * cell (Newton layout: rows along y).

Newton triangulates each cell (row, col) along the p00-p11 diagonal
(newton/_src/utils/heightfield.py):
    tri 0: (p00, p10, p11)   where u >= v
    tri 1: (p00, p11, p01)   where v >  u
with u, v the fractional cell coordinates along x, y. representation.height_normal
evaluates exactly these planes, so a slot's tangent plane is the facet under it.
"""
import math
from dataclasses import dataclass

import newton
import numpy as np
import torch
import warp as wp


@dataclass
class TerrainConfig:
    seed: int = 0
    extent: float = 30.0          # side length [m], centred on the origin
    cell: float = 0.05            # grid spacing [m]
    macro_waves: int = 6
    macro_wavelength: tuple = (2.0, 10.0)
    macro_slope: tuple = (0.02, 0.08)
    micro_waves: int = 6
    micro_wavelength: tuple = (0.5, 1.5)
    micro_amplitude: tuple = (0.005, 0.02)


@dataclass
class Terrain:
    H: np.ndarray                 # (nrow, ncol) float32 heights
    x0: float
    y0: float
    cell: float

    def tensors(self, device="cpu"):
        return {"H": torch.tensor(self.H, dtype=torch.float64, device=device),
                "origin": torch.tensor([self.x0, self.y0], dtype=torch.float64, device=device),
                "cell": self.cell}


def generate(cfg: TerrainConfig) -> Terrain:
    rng = np.random.default_rng(cfg.seed)
    n = int(round(cfg.extent / cfg.cell)) + 1
    x0 = -cfg.extent / 2
    xs = x0 + np.arange(n) * cfg.cell
    X, Y = np.meshgrid(xs, xs, indexing="xy")          # X[r, c] = xs[c], Y[r, c] = xs[r]
    H = np.zeros_like(X)

    def waves(count, wavelength, amplitude):
        nonlocal H
        for _ in range(count):
            lam = math.exp(rng.uniform(math.log(wavelength[0]), math.log(wavelength[1])))
            th, ph = rng.uniform(0, 2 * math.pi, 2)
            H = H + amplitude(lam) * np.sin(2 * math.pi * (X * math.cos(th) + Y * math.sin(th)) / lam + ph)

    waves(cfg.macro_waves, cfg.macro_wavelength, lambda lam: rng.uniform(*cfg.macro_slope) * lam / (2 * math.pi))
    waves(cfg.micro_waves, cfg.micro_wavelength, lambda lam: rng.uniform(*cfg.micro_amplitude))
    return Terrain(H.astype(np.float32), x0, x0, cfg.cell)


def add_to_builder(builder, terrain: Terrain):
    """The terrain as Newton's heightfield collider (static, shared by all worlds)."""
    nrow, ncol = terrain.H.shape
    hx, hy = (ncol - 1) * terrain.cell / 2, (nrow - 1) * terrain.cell / 2
    builder.add_shape_heightfield(
        xform=wp.transform(wp.vec3(terrain.x0 + hx, terrain.y0 + hy, 0.0), wp.quat_identity()),
        heightfield=newton.Heightfield(data=np.ascontiguousarray(terrain.H), nrow=nrow, ncol=ncol, hx=hx, hy=hy))


def coarsened(terrain: Terrain, cell: float) -> Terrain:
    """Every k-th grid sample (k = cell / terrain.cell), for drawing only."""
    k = max(1, int(round(cell / terrain.cell)))
    return Terrain(np.ascontiguousarray(terrain.H[::k, ::k]), terrain.x0, terrain.y0, terrain.cell * k)
