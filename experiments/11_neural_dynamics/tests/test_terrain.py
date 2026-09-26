"""Terrain: the heightfield contact features, and the simulator's terrain vs those features.

    PYTHONPATH=src python -m pytest -q experiments/11_neural_dynamics/tests/test_terrain.py
"""
import dataclasses
import pathlib
import sys

import numpy as np
import pytest
import torch

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import representation as R  # noqa: E402

torch.set_default_dtype(torch.float64)


def plane_terrain(a, b, c, n=41, cell=0.1):
    x0 = -(n - 1) * cell / 2
    xs = x0 + np.arange(n) * cell
    X, Y = np.meshgrid(xs, xs, indexing="xy")
    return {"H": torch.tensor(a * X + b * Y + c), "origin": torch.tensor([x0, x0]), "cell": cell}


def test_tilted_plane_features_are_exact():
    t = plane_terrain(0.2, -0.1, 0.05)
    gen = torch.Generator().manual_seed(0)
    p = (torch.rand(500, 3, generator=gen) - 0.5) * torch.tensor([3.0, 3.0, 1.0])
    z, n = R.height_normal(t, p[:, 0], p[:, 1])
    n_ref = torch.tensor([-0.2, 0.1, 1.0]) / np.sqrt(1.05)
    assert torch.allclose(z, 0.2 * p[:, 0] - 0.1 * p[:, 1] + 0.05, atol=1e-9)
    assert torch.allclose(n, n_ref.expand_as(n), atol=1e-9)
    # one body at the origin with the points as slots: depth = signed distance to the plane
    bq = torch.tensor([[[0.0, 0, 0, 0, 0, 0, 1]]])                          # (batch 1, body 1, 7)
    p1, normal, depth, _ = R.contact_features(bq, torch.zeros(500, dtype=torch.long), p, torch.zeros(500), t)
    assert torch.allclose(depth[0], (p @ n_ref) - 0.05 / np.sqrt(1.05), atol=1e-9)
    z1, _ = R.height_normal(t, p1[0, :, 0], p1[0, :, 1])
    assert torch.allclose(p1[0, :, 2], z1, atol=1e-9)                      # projection lies on the surface


def test_flat_heightfield_equals_ground_plane():
    t = plane_terrain(0.0, 0.0, 0.0)
    gen = torch.Generator().manual_seed(1)
    bq = torch.cat([torch.randn(4, 3, generator=gen), R.normalize(torch.randn(4, 4, generator=gen))], -1)[None]
    slot = (torch.tensor([0, 1, 2, 3, 3]), torch.randn(5, 3, generator=gen), torch.rand(5, generator=gen))
    for a, b in zip(R.contact_features(bq, *slot), R.contact_features(bq, *slot, t)):
        assert torch.equal(a, b) if a.dtype == torch.bool else torch.allclose(a, b, atol=1e-12)


def test_facets_follow_newton_diagonal():
    """A single raised corner p11: tri 0 (u >= v) and tri 1 (v > u) both contain it,
    p10 and p01 stay at zero, so the height at (u, v) is min(u, v)."""
    H = torch.zeros(2, 2)
    H[1, 1] = 1.0
    t = {"H": H, "origin": torch.zeros(2), "cell": 1.0}
    u, v = torch.tensor([0.7, 0.2, 0.5, 0.9]), torch.tensor([0.2, 0.7, 0.5, 0.1])
    z, _ = R.height_normal(t, u, v)
    assert torch.allclose(z, torch.minimum(u, v), atol=1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="terrain collision runs on the GPU")
def test_robot_rests_on_the_simulated_terrain():
    """Drop robots at random places on the generated terrain; after settling, each wheel's
    axle endpoints sit about one radius above the facet under them, and the lowest point
    is on the ground. Checks the heightfield placement and layout against the features."""
    import generate as G
    cfg = dataclasses.replace(G.GenConfig(), batch_worlds=16, terrain_seed=0, xy_range=9.0, clearance_max=0.05,
                              lin_vel_max=0.0, ang_vel_max=0.0, wheel_rate_max=0.0, tilt_max=0.0)
    terrain = G.make_terrain(cfg)
    st = G.Stepper(16, 0.02, terrain)
    rb = G.Robot(st.model, "cpu", terrain)
    st.set_gains(np.full((16, 3), 1000.0))
    bq, bqd = G.sample_initial(cfg, rb, 16, torch.Generator().manual_seed(0), "cpu")
    for _ in range(100):
        bq, bqd = st.step(bq, bqd, torch.zeros(16, 3))
    _, _, depth, _ = R.contact_features(bq, *rb.slots, rb.terrain)
    wheel_depth = depth[:, rb.is_wheel]
    assert bqd.abs().max() < 0.05, "not settled"
    assert (wheel_depth - 0.35).abs().max() < 0.02
    assert G.lowest_point(rb, bq).abs().max() < 0.02
