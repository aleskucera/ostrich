"""Why does the robot jitter when it turns on flat ground?

contact_probe.py answered the straight-line version of this and found the ground
representation: a triangulated heightmap bounces where an analytic plane does
not. This asks the turning version, and deliberately removes that variable by
running on newton's analytic ground plane throughout -- one contact normal
everywhere, perfectly flat. Whatever is left is the turn.

A three-wheel skid-steer cannot rotate without sliding its wheels sideways, so
turning is where lateral friction, contact stiffness and the solver's ability to
converge all get tested at once. The candidates, and what would distinguish them:

  friction stick-slip   lateral mu resists the yaw until it breaks loose, over
                        and over. Shows up as high yaw ACCELERATION variance,
                        and should improve markedly with anisotropic wheels.
  contact chatter       compliance is very stiff (1e-10 by default), so contacts
                        oscillate. Should improve as compliance is relaxed, and
                        be roughly independent of friction.
  solver non-convergence too few Newton iterations for a contact+friction problem
                        that is hardest exactly while turning. Should improve
                        with more iterations and be worse at larger dt.
  timestep              dt too large for the contact stiffness. Improves with dt.

Metrics, over the measurement window after the spin has settled:

  yaw_rate   mean achieved yaw rate (rad/s) -- how well the turn tracks at all
  rate_std   std of yaw rate (rad/s); smooth rotation holds it near zero
  jerk_rms   rms yaw ACCELERATION (rad/s^2) -- the stick-slip signature
  drift      how far the chassis centre wanders (m); a clean spin stays put

    python3 -m examples.helhest_junior.odin_sim.turn_probe
    python3 -m examples.helhest_junior.odin_sim.turn_probe --only friction
"""

from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np

from examples.helhest_junior.odin_sim.contact_probe import FlatProbe
from examples.helhest_junior.odin_sim.sim import default_engine_config
from ostrich import LoggingConfig, RenderingConfig, SimulationConfig

TURN_SPEED = 3.0  # rad/s on the wheels, opposed -> spin in place
SETTLE_S = 1.5
MEASURE_S = 4.0


def _yaw(q):
    x, y, z, w = (float(v) for v in q[3:7])
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def probe(
    dt: float = 0.02,
    contact_compliance: float | None = None,
    newton_iters: int | None = None,
    lat: float = 0.8,
    lat_rear: float = 0.4,
    lon: float | None = None,
    lon_rear: float | None = None,
) -> dict:
    engine = default_engine_config()
    if contact_compliance is not None:
        engine = replace(engine, compliance=replace(engine.compliance, contact=contact_compliance))
    if newton_iters is not None:
        engine = replace(engine, nr=replace(engine.nr, max_iters=newton_iters))

    sim = FlatProbe(
        SimulationConfig(
            duration_seconds=600.0, target_timestep_seconds=dt, num_worlds=1, use_cuda_graph=True
        ),
        RenderingConfig(vis_type="null"),
        engine,
        LoggingConfig(),
        surface="plane",
        friction_left_right=lat,
        friction_rear=lat_rear,
        friction_long_left_right=lon,
        friction_long_rear=lon_rear,
    )

    spin = np.array([TURN_SPEED, -TURN_SPEED, 0.0], np.float32)
    sim.set_wheel_command(np.zeros(3, np.float32))
    sim.step_many(int(SETTLE_S / dt))

    sim.set_wheel_command(spin)
    yaws, xy = [], []
    chunk = 2
    for _ in range(int(MEASURE_S / dt) // chunk):
        sim.step_many(chunk)
        q = sim.read_state().body_q[0]
        yaws.append(_yaw(q))
        xy.append([float(q[0]), float(q[1])])

    yaws = np.unwrap(np.asarray(yaws))
    xy = np.asarray(xy)
    step = chunk * dt
    rate = np.diff(yaws) / step
    jerk = np.diff(rate) / step
    return {
        "yaw_rate": float(rate.mean()),
        "rate_std": float(rate.std()),
        "jerk_rms": float(np.sqrt((jerk**2).mean())),
        "drift": float(np.linalg.norm(xy[-1] - xy[0])),
    }


SUITES = {
    # isolate friction: same solver, vary only the wheels
    "friction": [
        ("isotropic 0.8/0.4 (default)", dict(lat=0.8, lat_rear=0.4)),
        ("isotropic 0.25/0.1", dict(lat=0.25, lat_rear=0.1)),
        ("aniso lat.25 lon.9", dict(lat=0.25, lat_rear=0.1, lon=0.9, lon_rear=0.6)),
        ("aniso lat.5 lon.9", dict(lat=0.5, lat_rear=0.2, lon=0.9, lon_rear=0.6)),
    ],
    # isolate contact stiffness: same wheels, vary compliance
    "compliance": [
        ("contact 1e-10 (default)", dict(contact_compliance=1e-10)),
        ("contact 1e-8", dict(contact_compliance=1e-8)),
        ("contact 1e-6", dict(contact_compliance=1e-6)),
    ],
    # isolate solver effort
    "solver": [
        ("newton_iters default", dict()),
        ("newton_iters 32", dict(newton_iters=32)),
        ("newton_iters 64", dict(newton_iters=64)),
    ],
    # isolate the timestep
    "timestep": [
        ("dt 0.02 (default)", dict(dt=0.02)),
        ("dt 0.01", dict(dt=0.01)),
        ("dt 0.005", dict(dt=0.005)),
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", choices=sorted(SUITES), default=None)
    args = ap.parse_args()
    suites = [args.only] if args.only else list(SUITES)

    for suite in suites:
        print(f"\n=== {suite} ===")
        print(f"{'configuration':30} {'yaw_rate':>9} {'rate_std':>9} {'jerk_rms':>9} {'drift_m':>8}")
        print("-" * 70)
        for name, kwargs in SUITES[suite]:
            try:
                r = probe(**kwargs)
                print(
                    f"{name:30} {r['yaw_rate']:9.3f} {r['rate_std']:9.3f} "
                    f"{r['jerk_rms']:9.1f} {r['drift']:8.3f}"
                )
            except Exception as exc:
                print(f"{name:30}   FAILED: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
