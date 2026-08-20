"""Simulated Manifold Odin-1 dTOF sensor: ray-cast the scene, return a cloud in the device frame.

The ray table is the one MEASURED from the real robot's recordings (mean unit direction per pixel
over 120 frames of `bags/in_speed_odin0`), so the 256x192 grid, the ~155 x 93 deg FOV and the
sensor's permanently dead edge pixels are the real device's, not a datasheet idealisation. Range
noise is +-3 cm at 1 sigma over a 0.2-30 m window, with the ~0.6% per-frame invalid fraction the
bags show beyond the dead pixels.

Adapted from examples/helhest/lidar_teleop.py, which stays the interactive/visual version. Two
differences matter here:

  * points come out in the SENSOR frame, not world. The stack treats `/odin1/cloud_raw` as already
    expressed in `odin1_base_link` (sensor TF identity), and since the rays start at the device
    origin a hit is simply `t * direction` -- no transform at all.
  * every shape is cast against, INCLUDING the robot's own wheels and chassis, exactly as on the
    real sensor. `elevation_node`'s self-filter box exists to cut those; leaving them in is what
    makes that filter testable.
"""

from __future__ import annotations

import pathlib

import numpy as np
import warp as wp
from newton._src.geometry.raycast import ray_intersect_geom
from newton._src.geometry.types import GeoType
from newton._src.utils.heightfield import HeightfieldData

# The measured per-pixel ray table lives with the original demo; one copy, not two.
ODIN_DIRS_FILE = pathlib.Path(__file__).parents[1].joinpath("..", "helhest", "odin_dirs.npy")

MIN_RANGE = 0.2
MAX_RANGE = 30.0
NOISE_SIGMA = 0.03  # constant +-3 cm 1-sigma over the whole window
DROPOUT = 0.006

_MISS = 1.0e10


@wp.kernel
def _scan_kernel(
    body_q: wp.array(dtype=wp.transform),
    shape_body: wp.array(dtype=int),
    shape_transform: wp.array(dtype=wp.transform),
    geom_type: wp.array(dtype=int),
    geom_size: wp.array(dtype=wp.vec3),
    shape_source_ptr: wp.array(dtype=wp.uint64),
    shape_heightfield_index: wp.array(dtype=wp.int32),
    heightfield_data: wp.array(dtype=HeightfieldData),
    heightfield_elevations: wp.array(dtype=wp.float32),
    chassis: int,
    mount: wp.vec3,
    dirs_local: wp.array(dtype=wp.vec3),
    min_range: float,
    max_range: float,
    dists: wp.array(dtype=float),
):
    """Closest hit per ray over ALL shapes; hits inside the minimum range are dropped."""
    ray, shape_idx = wp.tid()
    X_wc = body_q[chassis]
    origin = wp.transform_point(X_wc, mount)
    direction = wp.transform_vector(X_wc, dirs_local[ray])
    b = shape_body[shape_idx]
    X_wb = wp.transform_identity()
    if b >= 0:
        X_wb = body_q[b]
    geom_to_world = wp.mul(X_wb, shape_transform[shape_idx])
    geomtype = geom_type[shape_idx]
    mesh_id = wp.uint64(0)
    if geomtype == int(GeoType.MESH) or geomtype == int(GeoType.CONVEX_MESH):
        mesh_id = shape_source_ptr[shape_idx]
    t, _normal = ray_intersect_geom(
        geom_to_world,
        geom_size[shape_idx],
        geomtype,
        origin,
        direction,
        mesh_id,
        shape_idx,
        shape_heightfield_index,
        heightfield_data,
        heightfield_elevations,
    )
    if t >= min_range and t <= max_range:
        wp.atomic_min(dists, ray, t)


@wp.kernel
def _points_kernel(
    dirs_local: wp.array(dtype=wp.vec3),
    dists: wp.array(dtype=float),
    sigma: float,
    dropout: float,
    seed: int,
    points_local: wp.array(dtype=wp.vec3),
    valid: wp.array(dtype=wp.int32),
):
    """Hit distances -> points in the SENSOR frame, with the sensor's range noise and dropout.

    Noise perturbs the measurement, not the geometry test, so it is applied to the closest hit.
    """
    ray = wp.tid()
    t = dists[ray]
    rng = wp.rand_init(seed, ray)
    if t < _MISS and wp.randf(rng) >= dropout:
        t += sigma * wp.randn(rng)
        points_local[ray] = t * dirs_local[ray]
        valid[ray] = 1
    else:
        points_local[ray] = wp.vec3(0.0, 0.0, 0.0)
        valid[ray] = 0


@wp.kernel
def _viewer_points_kernel(
    body_q: wp.array(dtype=wp.transform),
    chassis: int,
    mount: wp.vec3,
    points_local: wp.array(dtype=wp.vec3),
    valid: wp.array(dtype=wp.int32),
    max_range: float,
    points_world: wp.array(dtype=wp.vec3),
    colors: wp.array(dtype=wp.vec3),
):
    """Device-frame hits -> world points + range colouring, for the GL viewer.

    Writes EVERY ray every frame -- misses are parked far below the world rather than dropped --
    so the arrays handed to the viewer never change length. See OdinSensor.viewer_arrays().
    """
    i = wp.tid()
    if valid[i] == 1:
        X_wc = body_q[chassis]
        points_world[i] = wp.transform_point(X_wc, mount + points_local[i])
        frac = wp.min(wp.length(points_local[i]) / max_range, 1.0)
        colors[i] = (1.0 - frac) * wp.vec3(1.0, 0.45, 0.1) + frac * wp.vec3(0.15, 0.45, 1.0)
    else:
        points_world[i] = wp.vec3(0.0, 0.0, -1.0e6)
        colors[i] = wp.vec3(0.0, 0.0, 0.0)


def load_ray_table() -> np.ndarray:
    """The measured per-pixel unit directions, dead pixels dropped -- shape [n_rays, 3]."""
    table = np.load(ODIN_DIRS_FILE.resolve()).reshape(-1, 3)
    live = np.linalg.norm(table, axis=1) > 0.5
    return np.ascontiguousarray(table[live], np.float32)


class OdinSensor:
    """Ray-casts an ostrich model each time `scan()` is called."""

    def __init__(self, model, chassis_body: int, mount_xyz, *, seed: int = 0):
        self.model = model
        self.chassis = chassis_body
        self.mount = wp.vec3(*mount_xyz)

        dirs = load_ray_table()
        self.n_rays = len(dirs)
        dev = model.device
        self._dirs = wp.array(dirs, dtype=wp.vec3, device=dev)
        self._dists = wp.zeros(self.n_rays, dtype=wp.float32, device=dev)
        self._points = wp.zeros(self.n_rays, dtype=wp.vec3, device=dev)
        self._valid = wp.zeros(self.n_rays, dtype=wp.int32, device=dev)
        self._seed = seed
        # Viewer buffers, allocated ONCE at full ray count and reused. Handing the viewer a
        # differently-sized array each frame (the published cloud is compacted to valid returns,
        # and that count swings as the robot drives) made ViewerGL write past the buffer it had
        # sized on the first frame -- CUDA error 719, reliably, once you started driving.
        self._view_points = None
        self._view_colors = None
        self._view_radii = None

    def scan(self, state) -> np.ndarray:
        """One frame -> [n_valid, 3] float32 points in the sensor frame."""
        self._dists.fill_(_MISS)
        m = self.model
        wp.launch(
            _scan_kernel,
            dim=(self.n_rays, m.shape_count),
            inputs=[
                state.body_q,
                m.shape_body,
                m.shape_transform,
                m.shape_type,
                m.shape_scale,
                m.shape_source_ptr,
                m.shape_heightfield_index,
                m.heightfield_data,
                m.heightfield_elevations,
                self.chassis,
                self.mount,
                self._dirs,
                MIN_RANGE,
                MAX_RANGE,
            ],
            outputs=[self._dists],
            device=m.device,
        )
        self._seed += 1  # decorrelate the noise frame to frame
        wp.launch(
            _points_kernel,
            dim=self.n_rays,
            inputs=[self._dirs, self._dists, NOISE_SIGMA, DROPOUT, self._seed],
            outputs=[self._points, self._valid],
            device=m.device,
        )
        # PointCloud2.data is a host buffer regardless, so the readback is not an extra cost.
        pts = self._points.numpy()
        return np.ascontiguousarray(pts[self._valid.numpy() == 1], np.float32)

    def viewer_arrays(self, state):
        """Fixed-length (points, radii, colors) in WORLD frame for the GL viewer.

        Always `n_rays` long, misses parked below the world -- exactly what lidar_teleop.py does.
        The published cloud stays compacted and sensor-frame; only this view is padded. Everything
        stays on device, so this costs nothing beyond one kernel.
        """
        dev = self.model.device
        if self._view_points is None:
            self._view_points = wp.zeros(self.n_rays, dtype=wp.vec3, device=dev)
            self._view_colors = wp.zeros(self.n_rays, dtype=wp.vec3, device=dev)
            # ViewerGL's point kernel needs a per-point radius; the scalar overload never reaches it.
            self._view_radii = wp.full(self.n_rays, 0.025, dtype=wp.float32, device=dev)
        wp.launch(
            _viewer_points_kernel,
            dim=self.n_rays,
            inputs=[
                state.body_q,
                self.chassis,
                self.mount,
                self._points,
                self._valid,
                MAX_RANGE,
            ],
            outputs=[self._view_points, self._view_colors],
            device=dev,
        )
        return self._view_points, self._view_radii, self._view_colors


def _selftest(world: str) -> None:
    """Scan a world and check the cloud is a sensor-frame Odin cloud, not something else."""
    from examples.helhest_junior.odin_sim.sim import build_sim
    from examples.helhest_junior.odin_sim.sim import ODIN_MOUNT_XYZ

    sim = build_sim(world=world)
    sensor = OdinSensor(sim.model, 0, ODIN_MOUNT_XYZ)
    for _ in range(10):  # let it settle so the ground is where the wheels put it
        sim.step_many(5)

    pts = sensor.scan(sim.current_state)
    rng = np.linalg.norm(pts, axis=1)
    hit_frac = len(pts) / sensor.n_rays
    print(
        f"world={world} rays={sensor.n_rays} returns={len(pts)} ({hit_frac:.1%}) "
        f"range=[{rng.min():.2f}, {rng.max():.2f}] m  "
        f"x=[{pts[:,0].min():+.2f},{pts[:,0].max():+.2f}] "
        f"y=[{pts[:,1].min():+.2f},{pts[:,1].max():+.2f}] "
        f"z=[{pts[:,2].min():+.2f},{pts[:,2].max():+.2f}]"
    )

    assert hit_frac > 0.3, f"only {hit_frac:.1%} of rays returned -- sensor is looking at nothing"
    assert rng.min() >= MIN_RANGE - 3 * NOISE_SIGMA, f"return inside min range: {rng.min():.3f}"
    assert rng.max() <= MAX_RANGE + 3 * NOISE_SIGMA, f"return past max range: {rng.max():.3f}"
    # Sensor frame, not world: the device sits ~0.45 m up and looks forward, so the ground it sees
    # must be BELOW it (negative z) and mostly ahead (+x). In world coordinates z would be >= 0.
    assert pts[:, 2].min() < -0.2, "no returns below the sensor -- cloud is probably in world frame"
    assert np.median(pts[:, 0]) > 0.0, "cloud is not centred ahead of the sensor"
    # Near returns must exist -- the robot's own wheels/chassis plus the ground right under the
    # device, as on the real sensor. That is the population the stack's self-filter box acts on.
    assert (rng < 1.0).any(), "no near returns at all; the self-filter would be untestable here"

    # Two scans from the SAME pose must decorrelate at the noise scale. Compare per RAY, via the
    # uncompacted buffers -- the returned clouds are compacted, and dropout removes a different
    # subset each scan, so their row i are not the same ray.
    sensor.scan(sim.current_state)
    r1, v1 = np.linalg.norm(sensor._points.numpy(), axis=1), sensor._valid.numpy().copy()
    sensor.scan(sim.current_state)
    r2, v2 = np.linalg.norm(sensor._points.numpy(), axis=1), sensor._valid.numpy().copy()
    both = (v1 == 1) & (v2 == 1)
    jitter = float(np.abs(r1[both] - r2[both]).mean())
    # Two independent N(0, sigma) draws differ by mean |.| = sigma * 2 / sqrt(pi) ~= 0.034 m.
    expected = NOISE_SIGMA * 2.0 / np.sqrt(np.pi)
    assert 0.5 * expected < jitter < 2.0 * expected, (
        f"scan-to-scan range jitter {jitter:.4f} m, expected ~{expected:.4f}"
    )
    print(
        f"sensor selftest OK (near returns <1 m: {int((rng < 1.0).sum())}, "
        f"jitter={jitter*100:.1f} cm)"
    )


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--world", default="pillars")
    _selftest(p.parse_args().world)


if __name__ == "__main__":
    main()
