"""The localization emulator: turn the sim's exact pose into a plausibly-wrong Odin SLAM pose.

On the Odin path the stack does no ICP -- `/odin1/odometry` is the on-device SLAM pose and the
pipeline trusts it outright (`icp_enable: false`). So this module IS the localization quality knob:
`drift` scales how fast the estimate walks away from truth, and everything downstream (map
consistency, the planner's robustness tube, `plan_robust_margin_m`) gets tested against it.

The error is a random WALK, not white noise on the absolute pose: each publish takes the true
incremental motion, corrupts it in the body frame, and integrates that. Real SLAM drift is
correlated over time and grows with distance travelled and with turning -- white noise on the
absolute pose would be both unrealistic and far easier for the pipeline to survive.

Only (x, y, yaw) drift. z / roll / pitch come from the terrain and a real device recovers them from
gravity, so they get small white noise instead of a walk.
"""

from __future__ import annotations

import numpy as np

# Base error rates at drift = 1.0, chosen to sit in the range reported for small-scale visual /
# lidar SLAM: roughly a percent of distance travelled, plus a heading error that grows with turning
# (the dominant term for a skid-steer, whose yaw is the least observable DOF).
SIGMA_XY_PER_M = 0.01  # [m] lateral+longitudinal error per metre driven
SIGMA_YAW_PER_M = 0.004  # [rad] heading error per metre driven
SIGMA_YAW_PER_RAD = 0.02  # [rad] heading error per radian turned
SIGMA_Z = 0.01  # [m] white noise on height
SIGMA_TILT = 0.004  # [rad] white noise on roll/pitch


class DriftingOdometry:
    """Accumulates a drifting SE(2) estimate from the true pose stream."""

    def __init__(self, drift: float = 1.0, seed: int = 0):
        self.drift = float(drift)
        self._rng = np.random.default_rng(seed)
        self._est = None  # (x, y, yaw) estimate
        self._prev_true = None  # (x, y, yaw) truth at the previous update

    def update(self, x: float, y: float, yaw: float) -> tuple[float, float, float]:
        """Feed the true planar pose, get the drifted estimate."""
        if self._est is None:
            # Bootstrapped ON truth: the stack sets its world frame from the first pose, so a
            # non-zero initial offset would only relabel the origin, not test anything.
            self._est = np.array([x, y, yaw], float)
            self._prev_true = np.array([x, y, yaw], float)
            return float(x), float(y), float(yaw)

        px, py, pyaw = self._prev_true
        dx, dy = x - px, y - py
        dyaw = _wrap(yaw - pyaw)
        # True increment expressed in the previous body frame.
        c, s = np.cos(-pyaw), np.sin(-pyaw)
        ds_x = c * dx - s * dy
        ds_y = s * dx + c * dy
        dist = float(np.hypot(ds_x, ds_y))

        if self.drift > 0.0:
            k = self.drift
            ds_x += self._rng.normal(0.0, SIGMA_XY_PER_M * k * np.sqrt(max(dist, 0.0)))
            ds_y += self._rng.normal(0.0, SIGMA_XY_PER_M * k * np.sqrt(max(dist, 0.0)))
            dyaw += self._rng.normal(
                0.0,
                np.sqrt(
                    (SIGMA_YAW_PER_M * k) ** 2 * dist
                    + (SIGMA_YAW_PER_RAD * k) ** 2 * abs(dyaw)
                ),
            )

        # Integrate the corrupted increment onto the estimate.
        ex, ey, eyaw = self._est
        c, s = np.cos(eyaw), np.sin(eyaw)
        self._est = np.array(
            [ex + c * ds_x - s * ds_y, ey + s * ds_x + c * ds_y, _wrap(eyaw + dyaw)], float
        )
        self._prev_true = np.array([x, y, yaw], float)
        return float(self._est[0]), float(self._est[1]), float(self._est[2])

    def noisy_vertical(self, z: float, roll: float, pitch: float) -> tuple[float, float, float]:
        """White noise on the gravity-observable DOFs (no walk -- a real device re-levels)."""
        if self.drift <= 0.0:
            return z, roll, pitch
        k = self.drift
        return (
            z + self._rng.normal(0.0, SIGMA_Z * k),
            roll + self._rng.normal(0.0, SIGMA_TILT * k),
            pitch + self._rng.normal(0.0, SIGMA_TILT * k),
        )


def _wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)
