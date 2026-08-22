"""Score ONE closed-loop run of the full ROS pipeline, against ground truth.

planner_eval.py hands the planner a perfect pose and the true heightmap. This
does not: the planner here sees only what the elevation node built from the
simulated Odin sweeps, localised by drifting odometry, at whatever rate the
pipeline actually achieves. That is the system, not the planner in isolation.

Run by ros_eval.sh, which brings up zenohd + the sim node + the elevation node
around it. This process only:

  * publishes the goal once TF is alive (PoseStamped on /goal_pose, `map` frame,
    which is the ESTIMATE's frame -- so under odom_drift the robot drives toward
    where it BELIEVES the goal is, and we score where it actually ended up),
  * watches world_gt -> base_gt, the true chassis pose,
  * exits on true-distance < reach_radius, or on a sim-time budget.

Prints one RESULT line of JSON. Everything is measured in SIM time, so a
real_time_factor > 1 changes only how long you wait.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time

import numpy as np
import rclpy
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

from helhest import worlds as W

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from footprint import clearance  # noqa: E402

WORLD_FRAME, BASE_GT = "world_gt", "base_gt"
# The estimate's DEVICE frame is odin1_base_link -- that is the like-for-like
# partner of odin_gt that the sim-demo drift pane diffs. `base_link` is not
# published on the Odin path, which is why the first version read null.
MAP_FRAME, BASE_EST = "map", "odin1_base_link"
GT_DEVICE = "odin_gt"   # true DEVICE pose, so drift is pure localisation error


class Monitor(Node):
    def __init__(self, world: str, budget_s: float, reach: float, contact_margin: float,
                 startup_s: float = 90.0):
        super().__init__("ros_eval_monitor")
        # Wall-clock, not sim time: before the first pose there IS no sim clock.
        self.startup_s, self._wall0 = startup_s, time.monotonic()
        self.world, self.budget, self.reach_r = world, budget_s, reach
        self.margin = contact_margin
        _, _, goal = W.WORLDS[world]
        self.goal = np.asarray(goal, float)
        self.boxes = W.OBSTACLES[world]
        # Terrain bounds. Off the heightfield the collider clamps to the edge but
        # the ray cast does not, so the robot drives on phantom ground with an
        # empty lidar -- measured once at y=121 m on a world that ends at y=5,
        # after which every downstream number is meaningless. Abort instead.
        hm = W.WORLDS[world][0]()
        self.bounds = (hm.x0, hm.x0 + hm.nx * hm.cell, hm.y0, hm.y0 + hm.ny * hm.cell)
        self.left_map = False

        self.buf = Buffer()
        TransformListener(self.buf, self)
        self.pub = self.create_publisher(PoseStamped, "/goal_pose", 10)
        # The map the planner actually routes on. `accumulated_map` is the
        # robot-centred rolling window (map_max_radius_m, 15 m by default), which
        # is the thing to check against a world whose goal is 15-17 m out.
        self.map_pts = None
        self.map_msgs = 0
        self.create_subscription(PointCloud2, "accumulated_map", self._on_map, 1)
        self.track = []  # (t, true_x, true_y, est_x, est_y, plan_end_x, plan_end_y)
        # What the planner INTENDS. If the robot leaves the world, this says
        # whether it was steered there deliberately or drifted off a good plan.
        self.plan_end = (None, None)
        self.create_subscription(Path, "planned_path", self._on_path, 1)

        self.t0 = None          # sim time of the first good pose
        self.closest = 1e9
        self.min_clear = 1e9
        self.contact_frames = 0
        self.samples = 0
        self.reached = False
        self.goal_sent = 0
        # The estimate is what the planner steers on. If it believes it arrived
        # while truth says otherwise, the failure is localisation, not planning.
        self.est_dist = None
        self.drift = None
        self.est_believes_reached = False
        self.stalled_at = None
        self._last_xy = None
        self._still_since = None
        self.create_timer(0.1, self._tick)

    def _on_path(self, msg):
        if msg.poses:
            q = msg.poses[-1].pose.position
            self.plan_end = (round(q.x, 2), round(q.y, 2))

    def _on_map(self, msg):
        self.map_msgs += 1
        pts = point_cloud2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True)
        self.map_pts = np.asarray(pts, np.float64)

    def _map_stats(self):
        """How good is the map the planner is routing on, against ground truth?

        Bins the accumulated cloud onto the world's OWN grid and asks three things:
        does it cover the route, does it see the walls, does it invent walls.
        """
        if self.map_pts is None or len(self.map_pts) == 0:
            return {}
        builder, _, _ = W.WORLDS[self.world]
        hm = builder()
        ix = np.floor((self.map_pts[:, 0] - hm.x0) / hm.cell).astype(int)
        iy = np.floor((self.map_pts[:, 1] - hm.y0) / hm.cell).astype(int)
        ok = (ix >= 0) & (ix < hm.nx) & (iy >= 0) & (iy < hm.ny)
        ix, iy, z = ix[ok], iy[ok], self.map_pts[ok, 2]

        seen = np.zeros((hm.ny, hm.nx), bool)
        zmax = np.full((hm.ny, hm.nx), -np.inf)
        seen[iy, ix] = True
        np.maximum.at(zmax, (iy, ix), z)

        truth_wall = hm.H >= 0.99
        map_wall = seen & (zmax >= 0.5)
        seen_wall = seen & truth_wall
        # The sim's bounding walls sit just outside the extent (world.perimeter),
        # so their mapped face lands in the outermost cells. They are real, but
        # absent from `truth`, which would score ~900 of them as phantom. Ignore
        # a border band when counting invented walls.
        b = int(np.ceil(0.30 / hm.cell))
        interior = np.zeros_like(seen)
        interior[b:-b, b:-b] = True
        try:  # for offline inspection: is the route actually blocked in the MAP?
            np.savez_compressed(
                f"/tmp/ros_eval_map_{self.world}.npz",
                zmax=np.where(seen, zmax, np.nan).astype(np.float32),
                seen=seen, truth=hm.H.astype(np.float32),
                x0=hm.x0, y0=hm.y0, cell=hm.cell,
            )
        except Exception:
            pass
        return dict(
            map_points=int(len(self.map_pts)),
            coverage=round(float(seen.mean()), 3),
            # Over ALL walls -- harsh: the robot only passes near some of them.
            wall_recall=round(float((map_wall & truth_wall).sum() / max(truth_wall.sum(), 1)), 3),
            wall_seen_frac=round(float(seen_wall.sum() / max(truth_wall.sum(), 1)), 3),
            # The meaningful one: of the wall cells it DID observe, how many read
            # as an obstacle? Anything below 1.0 is a wall the planner cannot see.
            wall_recall_observed=round(
                float((map_wall & truth_wall).sum() / max(seen_wall.sum(), 1)), 3
            ),
            false_wall_cells=int((map_wall & ~truth_wall & interior).sum()),
        )

    def _publish_goal(self):
        m = PoseStamped()
        m.header.frame_id = "map"
        m.header.stamp = self.get_clock().now().to_msg()
        m.pose.position.x, m.pose.position.y = float(self.goal[0]), float(self.goal[1])
        m.pose.orientation.w = 1.0
        self.pub.publish(m)
        self.goal_sent += 1

    def _tick(self):
        try:
            tf = self.buf.lookup_transform(WORLD_FRAME, BASE_GT, Time())
        except Exception:
            # tqdm hides itself on a non-tty, so a log-scraping readiness gate is
            # unreliable; the honest signal is whether ground truth ever arrives.
            if time.monotonic() - self._wall0 > self.startup_s:
                print(
                    "RESULT "
                    + json.dumps(dict(world=self.world, startup_fail=True, reached=False)),
                    flush=True,
                )
                raise SystemExit(0)
            return  # pipeline not up yet
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.t0 is None:
            self.t0 = now
        # Re-publish a few times: the node may subscribe after our first send.
        if self.goal_sent < 5:
            self._publish_goal()
            return

        t = tf.transform.translation
        q = tf.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))
        d = float(np.hypot(t.x - self.goal[0], t.y - self.goal[1]))
        self.closest = min(self.closest, d)
        c = clearance(t.x, t.y, yaw, self.boxes)
        self.min_clear = min(self.min_clear, c)
        self.contact_frames += c < self.margin
        self.samples += 1

        # Where does the PIPELINE think it is, and does it think it arrived?
        try:
            e = self.buf.lookup_transform(MAP_FRAME, BASE_EST, Time()).transform.translation
            g = self.buf.lookup_transform(WORLD_FRAME, GT_DEVICE, Time()).transform.translation
            self.est_dist = float(np.hypot(e.x - self.goal[0], e.y - self.goal[1]))
            self.drift = float(np.hypot(e.x - g.x, e.y - g.y))
            self.est_believes_reached |= self.est_dist < self.reach_r
        except Exception:
            if not getattr(self, "_frames_dumped", False):
                self._frames_dumped = True
                print(
                    f"WARN {MAP_FRAME}->{BASE_EST} unavailable; TF tree is:\n"
                    + self.buf.all_frames_as_string(),
                    file=sys.stderr,
                    flush=True,
                )

        self.track.append(
            (round(now - self.t0, 2), round(t.x, 3), round(t.y, 3),
             None if self.est_dist is None else round(float(e.x), 3),
             None if self.est_dist is None else round(float(e.y), 3),
             self.plan_end[0], self.plan_end[1])
        )

        # Has it simply stopped moving? (0.1 m over 10 s of sim time)
        xy = np.array([t.x, t.y])
        if self._last_xy is None or np.linalg.norm(xy - self._last_xy) > 0.1:
            self._last_xy, self._still_since = xy, now
        elif self.stalled_at is None and now - self._still_since > 10.0:
            self.stalled_at = round(float(d), 2)

        # Margin: ridge starts at y=-4 on a world ending at y=-5, so its own
        # hull overhangs the edge at rest. Only a real departure counts.
        m = 1.0
        x0, x1, y0, y1 = self.bounds
        if not (x0 - m <= t.x <= x1 + m and y0 - m <= t.y <= y1 + m):
            self.left_map = True
            self._finish(now)
        elif d < self.reach_r:
            self.reached = True
            self._finish(now)
        elif now - self.t0 > self.budget:
            self._finish(now)

    def _finish(self, now):
        print(
            "RESULT "
            + json.dumps(
                dict(
                    world=self.world,
                    reached=bool(self.reached),
                    sim_seconds=round(now - self.t0, 2),
                    closest=round(self.closest, 3),
                    min_clear=round(self.min_clear, 3),
                    contact_frames=int(self.contact_frames),
                    samples=int(self.samples),
                    est_dist=None if self.est_dist is None else round(self.est_dist, 2),
                    drift=None if self.drift is None else round(self.drift, 2),
                    est_believes_reached=bool(self.est_believes_reached),
                    stalled_at=self.stalled_at,
                    left_map=bool(self.left_map),
                    goal_xy=[float(self.goal[0]), float(self.goal[1])],
                    map_msgs=int(self.map_msgs),
                    **self._map_stats(),
                )
            ),
            flush=True,
        )
        try:
            np.save(f"/tmp/ros_eval_track_{self.world}.npy", np.array(self.track, dtype=object),
                    allow_pickle=True)
        except Exception:
            pass
        raise SystemExit(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--world", required=True, choices=list(W.WORLDS))
    ap.add_argument("--budget", type=float, default=150.0, help="sim-second budget")
    ap.add_argument("--reach", type=float, default=0.3, help="matches plan_reach_radius")
    ap.add_argument("--contact-margin", type=float, default=0.05)
    ap.add_argument("--startup", type=float, default=90.0,
                    help="wall seconds to wait for ground-truth TF before giving up")
    # rclpy.init() consumes `--ros-args ...` (that is how use_sim_time arrives);
    # argparse must not choke on the leftovers.
    rclpy.init(args=sys.argv)
    a, _ = ap.parse_known_args()
    node = Monitor(a.world, a.budget, a.reach, a.contact_margin, a.startup)
    try:
        rclpy.spin(node)
    except SystemExit:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
