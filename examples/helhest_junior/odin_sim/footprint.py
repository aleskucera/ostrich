"""Chassis footprint vs. the world's obstacle boxes -- pure numpy, no warp, no ROS.

Both eval paths need "how close is the robot to a wall", and neither can ask the
engine: reading any Contacts buffer faults the CUDA context in warp 1.13 once the
step is replayed from a graph (see contact_probe.py). So clearance is computed
analytically against the same `helhest.worlds.OBSTACLES` boxes the sim collides
with. Kept import-light so the ROS monitor can use it without pulling in ostrich.
"""

from __future__ import annotations

import numpy as np

# Chassis hull in body frame, from HelhestJuniorConfig.CHASSIS_BOXES:
# front box 0.48 x 0.56 at x=-0.13, rear box 0.48 x 0.24 at x=-0.61.
HULL = np.array(
    [
        [0.11, 0.28], [0.11, -0.28], [-0.37, 0.28], [-0.37, -0.28],
        [-0.37, 0.12], [-0.37, -0.12], [-0.85, 0.12], [-0.85, -0.12],
        [0.0, 0.0],
    ],
    np.float64,
)


def box_sdf(pts_xy: np.ndarray, box) -> np.ndarray:
    """Signed distance from world points to one yawed box; negative inside."""
    c, s = np.cos(-box.yaw), np.sin(-box.yaw)
    d = pts_xy - np.array([box.cx, box.cy])
    local = np.column_stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]])
    q = np.abs(local) - np.array([box.hx, box.hy])
    return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(np.max(q, axis=1), 0.0)


def clearance(x: float, y: float, yaw: float, boxes) -> float:
    """Distance from the chassis hull at (x, y, yaw) to the nearest obstacle box.

    Negative means the hull is inside a wall. Returns 1.0 when a world has no
    solid obstacles (bumpy), i.e. nothing to hit.
    """
    if not boxes:
        return 1.0
    c, s = np.cos(yaw), np.sin(yaw)
    pts = HULL @ np.array([[c, -s], [s, c]]).T + np.array([x, y])
    return float(min(box_sdf(pts, b).min() for b in boxes))
