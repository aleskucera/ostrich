"""Why does the robot jitter on the terrain but not on flat ground?

Drives straight over a PERFECTLY FLAT surface built three different ways and measures the vertical
motion that should not be there. Flat is the point: any bounce is an artefact of how the ground is
represented, not of the ground itself.

  plane   newton's analytic ground plane -- the reference. One contact normal everywhere.
  mesh    the flat heightmap triangulated, i.e. what world.py builds today.
  hfield  newton's native HFIELD collider on the same grid.

    python3 -m examples.helhest_junior.odin_sim.contact_probe
    python3 -m examples.helhest_junior.odin_sim.contact_probe --surfaces mesh --cell 0.12
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from typing import override

import newton
import numpy as np
import warp as wp

from examples.helhest_junior.common import create_helhest_junior_model
from examples.helhest_junior.common import HelhestJuniorConfig
from examples.helhest_junior.odin_sim import world as world_mod
from examples.helhest_junior.odin_sim.sim import default_engine_config
from examples.helhest_junior.odin_sim.sim import OdinSim
from ostrich import LoggingConfig
from ostrich import RenderingConfig
from ostrich import SimulationConfig

EXTENT = 24.0  # square flat patch, metres


class FlatProbe(OdinSim):
    """Helhest Junior on a flat patch of ground, with the representation swappable."""

    def __init__(self, *args, surface: str = "mesh", cell: float = 0.06, **kwargs):
        self.surface = surface
        self.cell = cell
        super().__init__(*args, **kwargs)

    @override
    def build_model(self) -> newton.Model:
        self.builder.rigid_gap = self.rigid_gap
        n = int(round(EXTENT / self.cell))
        flat = np.zeros((n, n), np.float64)

        cfg = newton.ModelBuilder.ShapeConfig(
            density=0.0, has_shape_collision=True, mu=self.terrain_mu, ke=150.0, kd=150.0, kf=500.0
        )
        create_helhest_junior_model(
            self.builder,
            xform=wp.transform(
                wp.vec3(-8.0, 0.0, HelhestJuniorConfig.WHEEL_RADIUS + 0.02), wp.quat_identity()
            ),
            control_mode="velocity",
            k_p=self.k_p,
            k_d=0.0,
            friction_left_right=self.friction_left_right,
            friction_rear=self.friction_rear,
        )

        if self.surface == "plane":
            self.builder.add_ground_plane(cfg=cfg)
        elif self.surface == "mesh":
            hm = _FlatHeightmap(flat, self.cell)
            self.builder.add_shape_mesh(body=-1, mesh=world_mod.heightmap_to_mesh(hm), cfg=cfg)
        elif self.surface == "hfield":
            hf = newton.Heightfield(
                data=flat.astype(np.float32),
                nrow=n,
                ncol=n,
                hx=EXTENT / 2.0,
                hy=EXTENT / 2.0,
                min_z=0.0,
                max_z=1.0,  # a zero range would be degenerate; the data is all zeros anyway
            )
            self.builder.add_shape_heightfield(heightfield=hf, cfg=cfg)
        else:
            raise ValueError(f"unknown surface {self.surface!r}")

        # Everything is referenced to z = 0, so start_/heightmap_ bookkeeping is unused here.
        self.heightmap, self.start, self.goal = _FlatHeightmap(flat, self.cell), (-8.0, 0.0, 0.0), (8.0, 0.0)
        return self.builder.finalize_replicated(num_worlds=1)


class _FlatHeightmap:
    """The bare minimum of helhest's Heightmap interface that world.heightmap_to_mesh needs."""

    def __init__(self, H, cell):
        self.H = H
        self.ny, self.nx = H.shape
        self.cell = cell
        self.x0 = -EXTENT / 2.0
        self.y0 = -EXTENT / 2.0

    def sample(self, x, y):
        return 0.0


def probe(
    surface: str,
    dt: float,
    cell: float,
    gap: float,
    seconds: float,
    speed: float,
    compliance: float | None = None,
) -> dict:
    engine = default_engine_config()
    if compliance is not None:
        engine = replace(engine, compliance=replace(engine.compliance, contact=compliance))
    sim = FlatProbe(
        SimulationConfig(
            duration_seconds=600.0, target_timestep_seconds=dt, num_worlds=1, use_cuda_graph=True
        ),
        RenderingConfig(vis_type="null"),
        engine,
        LoggingConfig(),
        surface=surface,
        cell=cell,
        rigid_gap=gap,
    )
    sim.set_wheel_command(np.array([speed, speed, speed], np.float32))

    zs, vzs, pitches = [], [], []
    chunk = 5
    for _ in range(int(seconds / dt) // chunk):
        sim.step_many(chunk)
        s = sim.read_state()
        q = s.body_q[0]
        zs.append(float(q[2]))
        vzs.append(float(sim.current_state.body_qd.numpy()[0][2]))
        # pitch from the chassis quaternion
        x, y, z, w = (float(v) for v in q[3:7])
        pitches.append(float(np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))))
        # NOTE: the contact count is deliberately NOT read here. Reading any Contacts buffer
        # (rigid_contact_count, or contact_counters directly) SEGFAULTS in warp 1.13 once the step
        # is replayed from a CUDA graph -- the Python that rebinds `contacts` runs only during
        # capture, so the handle left behind does not survive a readback. State arrays are fine
        # because `current_state` is a stable object.

    zs = np.array(zs)
    settle = len(zs) // 4  # ignore the initial drop onto the ground
    zs, vzs = zs[settle:], np.array(vzs[settle:])
    pitches = np.degrees(np.array(pitches[settle:]))
    return {
        "surface": surface,
        "z_mean": zs.mean(),
        "z_std_mm": zs.std() * 1e3,
        "z_ptp_mm": np.ptp(zs) * 1e3,
        "vz_max": np.abs(vzs).max(),
        "vz_rms": float(np.sqrt((vzs**2).mean())),
        "pitch_ptp_deg": np.ptp(pitches),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--surfaces", nargs="+", default=["plane", "mesh", "hfield"])
    p.add_argument("--dt", type=float, nargs="+", default=[0.05])
    p.add_argument("--cell", type=float, nargs="+", default=[0.06])
    p.add_argument("--gap", type=float, default=0.01)
    p.add_argument("--seconds", type=float, default=8.0)
    p.add_argument("--speed", type=float, default=5.0)
    p.add_argument(
        "--compliance",
        type=float,
        nargs="+",
        default=[None],
        help="contact compliance override(s); default keeps the engine config's 1e-10",
    )
    a = p.parse_args()

    wheel_speed = a.speed * HelhestJuniorConfig.WHEEL_RADIUS  # rad/s -> m/s
    print(
        f"flat ground, gap={a.gap} wheel={a.speed} rad/s ({wheel_speed:.2f} m/s)\n"
        f"{'surface':8s} {'dt':>6s} {'cell':>6s} {'compliance':>11s} {'adv/cell':>9s} "
        f"{'z std':>9s} {'z p-p':>9s} {'|vz|max':>8s} {'pitch p-p':>10s}"
    )
    for s in a.surfaces:
        for dt in a.dt:
            for cell in a.cell:
                for comp in a.compliance:
                    try:
                        r = probe(s, dt, cell, a.gap, a.seconds, a.speed, comp)
                    except Exception as e:
                        print(f"{s:8s} {dt:6.3f} {cell:6.3f} FAILED {type(e).__name__}: {e}")
                        continue
                    # How far the contact point travels per step, in cells: >1 means the wheel
                    # skips a whole triangle between steps.
                    adv = wheel_speed * dt / cell
                    label = "default" if comp is None else f"{comp:.0e}"
                    print(
                        f"{r['surface']:8s} {dt:6.3f} {cell:6.3f} {label:>11s} {adv:9.2f} "
                        f"{r['z_std_mm']:7.2f}mm {r['z_ptp_mm']:7.2f}mm "
                        f"{r['vz_max']:8.3f} {r['pitch_ptp_deg']:9.3f}d"
                    )


if __name__ == "__main__":
    main()
