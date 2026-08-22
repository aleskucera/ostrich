"""Measure how wheel friction anisotropy affects turning and jitter.

A three-wheel skid-steer can only rotate by sliding its wheels sideways. With
isotropic friction the lateral grip that holds the robot on a straight line also
resists every turn, so the drive torque loads up against the ground and releases
-- stick-slip, which reads as jitter and as a yaw rate that will not track the
command.

Anisotropic friction separates the two: `mu` acts along the projected wheel spin
axis (lateral) and `mu_perp` perpendicular to it (longitudinal/rolling), so the
wheels can keep their traction while giving up lateral bite.

Reports, per configuration:

  yaw_rate    mean achieved yaw rate over the measurement window (rad/s)
  tracking    achieved / commanded -- 1.0 means the turn is not being resisted
  jitter      std of yaw ACCELERATION (rad/s^2); stick-slip shows up here as
              the wheels alternately grip and release
  drift       how far the body centre wanders during a turn-in-place (m); a
              clean spin holds position

    python -m examples.helhest_junior.odin_sim.friction_sweep
"""

from __future__ import annotations

import numpy as np
import warp as wp

from .sim import build_sim

TURN_CMD = 3.0  # rad/s on the wheels, opposed left/right -> spin in place
SETTLE_S = 1.0
MEASURE_S = 4.0


def _run(lat_lr, lat_rear, lon_lr, lon_rear, dt=0.02):
    sim = build_sim(
        world="pillars",
        dt=dt,
        viewer=False,
        friction_left_right=lat_lr,
        friction_rear=lat_rear,
        friction_long_left_right=lon_lr,
        friction_long_rear=lon_rear,
    )
    settle = int(SETTLE_S / dt)
    measure = int(MEASURE_S / dt)

    for _ in range(settle):
        sim.set_wheel_velocities(np.zeros(3, dtype=np.float32))
        sim.step()

    yaws, xy = [], []
    for _ in range(measure):
        # opposed wheels: left forward, right back, rear neutral -> spin in place
        sim.set_wheel_velocities(np.array([TURN_CMD, -TURN_CMD, 0.0], dtype=np.float32))
        sim.step()
        q = sim.body_pose()
        yaws.append(_yaw(q[3:7]))
        xy.append(q[:2])

    yaws = np.unwrap(np.asarray(yaws))
    xy = np.asarray(xy)
    rate = np.diff(yaws) / dt
    accel = np.diff(rate) / dt
    return {
        "yaw_rate": float(np.mean(rate)),
        "jitter": float(np.std(accel)),
        "drift": float(np.linalg.norm(xy[-1] - xy[0])),
    }


def _yaw(q):
    x, y, z, w = q
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


CONFIGS = [
    # name,                       lat_lr, lat_rear, lon_lr, lon_rear
    ("isotropic 0.8 (current)",      0.8,      0.8,   None,     None),
    ("isotropic 0.4",                0.4,      0.4,   None,     None),
    ("aniso mild   lat.5/lon.9",     0.5,      0.5,    0.9,      0.9),
    ("aniso strong lat.25/lon.9",   0.25,     0.25,    0.9,      0.9),
    ("aniso + free rear",           0.25,     0.10,    0.9,      0.6),
]


def main():
    print(f"{'configuration':28} {'yaw_rate':>9} {'jitter':>9} {'drift_m':>8}")
    print("-" * 58)
    for name, a, b, c, d in CONFIGS:
        try:
            r = _run(a, b, c, d)
            print(f"{name:28} {r['yaw_rate']:9.3f} {r['jitter']:9.2f} {r['drift']:8.3f}")
        except Exception as exc:  # keep the sweep going if one config fails
            print(f"{name:28}   FAILED: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
