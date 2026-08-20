"""ROS 2 node: stands in for the real Odin driver so helhest_stack's pipeline can run in sim.

Speaks exactly the interface `ros/odin/odin_driver.launch.py` provides and
`ros/odin/odin_elevation.params.yaml` consumes, so `elevation_node` cannot tell the difference:

  publishes  /odin1/cloud_raw   PointCloud2  in odin1_base_link (sensor TF is identity)
             /odin1/odometry    Odometry     odom_odin -> odin1_base_link, DRIFTED (see odom.py)
             /odin1/imu         Imu          in imu_link
             /joint_states      JointState   measured wheel velocities, all-positive-forward
             /clock             Clock        sim time
             /tf_static                      odin1_base_link -> imu_link, identity
  subscribes /cmd_joints        JointState   wheel velocity command, all-positive-forward

TIME. This node runs on system time and STAMPS everything with sim time, publishing /clock. Every
other node in the pipeline must therefore run with `use_sim_time:=true`. That is what makes a sim
slower than wall-clock still correct: the stack sees one consistent, slower clock instead of
timestamps that disagree with its own `now()`. Do not set use_sim_time on THIS node -- it would
wait for the clock it is itself supposed to produce.

  ros2 run ... (see README.md for the exec.sh + odin_env.sh incantation)
"""

from __future__ import annotations

import os
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu
from sensor_msgs.msg import JointState
from sensor_msgs.msg import PointCloud2
from sensor_msgs.msg import PointField
from tf2_ros import StaticTransformBroadcaster
from tf2_ros import TransformBroadcaster

from examples.helhest_junior.odin_sim import world as world_mod
from examples.helhest_junior.odin_sim.groundtruth import GroundTruthPublisher
from examples.helhest_junior.odin_sim.odom import DriftingOdometry
from examples.helhest_junior.odin_sim.sensor import OdinSensor
from examples.helhest_junior.odin_sim.sim import build_sim
from examples.helhest_junior.odin_sim.sim import ODIN_MOUNT_XYZ
from examples.helhest_junior.odin_sim.sim import WHEEL_JOINT_NAMES

def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").lower() not in ("", "0", "false")


BASE_FRAME = "odin1_base_link"
ODOM_FRAME = "odom_odin"
IMU_FRAME = "imu_link"

GYRO_NOISE = 0.004  # [rad/s] 1-sigma
ACCEL_NOISE = 0.05  # [m/s^2] 1-sigma
TWIST_NOISE = 0.01  # [m/s] 1-sigma on the reported body twist
VIEWER_FRAME_PERIOD = 1.0 / 30.0  # GL redraw rate; the tick rate is far higher than eyes need
SETTLE_TICKS = 20  # ticks to ignore before timing anything (graph capture, kernel compilation)
MAX_STRETCH = 3.0  # hard cap on how far the idle margin may stretch the tick period


class OdinSimNode(Node):
    def __init__(self):
        super().__init__("odin_sim")

        p = self._declare_params()
        self.dt = p["dt"]
        self.tick_period = 1.0 / p["tick_rate"]
        self.cloud_period = 1.0 / p["cloud_rate"]
        self.rtf = p["real_time_factor"]
        self.steps_per_tick = max(1, int(round(self.tick_period / self.dt)))
        # Sim time advances by whole physics steps, so the tick period is quantised to dt.
        self.tick_period = self.steps_per_tick * self.dt

        self.get_logger().info(
            f"building world={p['world']} dt={self.dt} "
            f"({self.steps_per_tick} steps/tick, tick {self.tick_period*1e3:.1f} ms)"
        )
        self.sim = build_sim(
            world=p["world"],
            dt=self.dt,
            terrain_mu=p["terrain_mu"],
            # Graphs OFF while the GL viewer is on. This is the only configuration measured
            # stable; see the block comment above main() for everything that was ruled out.
            # ODIN_FORCE_GRAPH=1 overrides it for anyone continuing the investigation.
            use_cuda_graph=(not p["viewer"]) or _env_flag("ODIN_FORCE_GRAPH"),
        )
        self.sensor = OdinSensor(self.sim.model, 0, ODIN_MOUNT_XYZ, seed=p["seed"])
        self.odom = DriftingOdometry(drift=p["odom_drift"], seed=p["seed"])
        self._rng = np.random.default_rng(p["seed"] + 1)

        self.get_logger().info(
            f"world start={self.sim.start} goal={self.sim.goal} "
            f"| {self.sensor.n_rays} live Odin rays | odom_drift={p['odom_drift']} "
            f"| ground_truth={'on' if p['ground_truth'] else 'off'} "
            f"viewer={'on' if p['viewer'] else 'off'}"
        )

        self.pub_cloud = self.create_publisher(
            PointCloud2, "/odin1/cloud_raw", qos_profile_sensor_data
        )
        self.pub_imu = self.create_publisher(Imu, "/odin1/imu", qos_profile_sensor_data)
        # elevation_node subscribes odom with default (reliable) QoS via message_filters.
        self.pub_odom = self.create_publisher(Odometry, "/odin1/odometry", 10)
        self.pub_joints = self.create_publisher(JointState, "/joint_states", 10)
        self.pub_clock = self.create_publisher(Clock, "/clock", 10)

        self.create_subscription(JointState, "/cmd_joints", self._on_cmd, 10)
        self._cmd = np.zeros(3, np.float32)  # [left, right, rear] rad/s
        self._warned_names = False

        self._static_tf = StaticTransformBroadcaster(self)
        self._publish_static_tf()

        self._gt = None
        if p["ground_truth"]:
            self._gt = GroundTruthPublisher(
                self, self.sim, self._static_tf, TransformBroadcaster(self)
            )

        self._viewer = bool(p["viewer"])
        if self._viewer:
            self.sim.enable_viewer()

        self._next_cloud = 0.0
        self._next_frame = 0.0
        self._clouds = 0

    def _declare_params(self) -> dict:
        d = self.declare_parameter
        d("world", "pillars")
        d("dt", 0.02)  # ~1.3x realtime; 0.05 rolls visibly (see contact_probe.py)
        d("tick_rate", 50.0)
        d("cloud_rate", 14.5)  # the real Odin's measured sweep rate
        d("real_time_factor", 1.0)
        d("odom_drift", 1.0)
        d("terrain_mu", 0.8)
        d("seed", 0)
        d("ground_truth", True)  # true pose + real terrain on a parallel TF branch, for RViz
        d("viewer", False)  # ostrich's own GL window showing physical reality
        out = {
            k: self.get_parameter(k).value
            for k in (
                "world",
                "dt",
                "tick_rate",
                "cloud_rate",
                "real_time_factor",
                "odom_drift",
                "terrain_mu",
                "seed",
                "ground_truth",
                "viewer",
            )
        }
        if out["world"] not in world_mod.WORLD_NAMES:
            raise ValueError(
                f"world must be one of {', '.join(world_mod.WORLD_NAMES)}, got {out['world']!r}"
            )
        return out

    # --- ROS I/O -------------------------------------------------------------------------

    def _on_cmd(self, msg: JointState) -> None:
        """/cmd_joints -> wheel targets, matched BY NAME so message ordering cannot bite.

        The stack's convention is forward = all wheels POSITIVE, and the Junior model's three
        revolute joints all share the +Y axis, so the command passes straight through unchanged.
        (The [-, -, +] convention in the bags is the LLC's /joint_setpoints echo -- not this.)
        """
        by_name = dict(zip(msg.name, msg.velocity))
        try:
            self._cmd = np.array([by_name[j] for j in WHEEL_JOINT_NAMES], np.float32)
        except KeyError:
            if not self._warned_names:
                self.get_logger().warn(
                    f"/cmd_joints lacks {WHEEL_JOINT_NAMES}; got {list(msg.name)} -- holding last"
                )
                self._warned_names = True

    def _publish_static_tf(self) -> None:
        """Identity odin1_base_link -> imu_link, as odin_driver.launch.py publishes on the robot."""
        tf = TransformStamped()
        tf.header.stamp = _stamp(0.0)
        tf.header.frame_id = BASE_FRAME
        tf.child_frame_id = IMU_FRAME
        tf.transform.rotation.w = 1.0
        self._static_tf.sendTransform(tf)

    def tick(self) -> float:
        """Advance one tick of physics and publish. Returns the sim time after the tick."""
        self.sim.set_wheel_command(self._cmd)
        self.sim.step_many(self.steps_per_tick)

        s = self.sim.read_state()
        stamp = _stamp(s.sim_time)

        self.pub_clock.publish(Clock(clock=stamp))
        self._publish_imu(s, stamp)
        self._publish_odom(s, stamp)
        self._publish_joints(s, stamp)
        if self._gt is not None:
            self._gt.publish(s, stamp)

        if s.sim_time >= self._next_cloud:
            self._publish_cloud(stamp)
            # Advance on the IDEAL grid, not from the current time. The tick is a whole number of
            # physics steps and the sweep period is 69 ms, so the two do not divide; a deadline set
            # from the overshoot loses the remainder every time and the sweep rate sags (measured
            # at a 20 ms tick: 12.5 Hz instead of 14.5).
            self._next_cloud += self.cloud_period
            if self._next_cloud <= s.sim_time:  # fell a whole period behind, e.g. graph capture
                self._next_cloud = s.sim_time + self.cloud_period
        if self._viewer and s.sim_time >= self._next_frame:
            # 30 Hz, not every tick. The window looks identical and each tick costs less, which is
            # what leaves the GPU the idle it needs (see the margin in main()).
            self.sim.render(s.sim_time)
            self._next_frame = s.sim_time + VIEWER_FRAME_PERIOD
        return s.sim_time

    def _publish_cloud(self, stamp: TimeMsg) -> None:
        pts = self.sensor.scan(self.sim.current_state)
        msg = PointCloud2()
        msg.header.stamp = stamp
        msg.header.frame_id = BASE_FRAME
        msg.height = 1
        msg.width = len(pts)
        msg.fields = [
            PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
            for i, n in enumerate(("x", "y", "z"))
        ]
        msg.is_bigendian = False
        msg.point_step = 12
        msg.row_step = 12 * len(pts)
        msg.data = pts.tobytes()
        msg.is_dense = True
        self.pub_cloud.publish(msg)
        self._clouds += 1

    def _publish_imu(self, s, stamp: TimeMsg) -> None:
        """Gyro + gravity. The accelerometer channel carries gravity ONLY.

        Nothing in the Odin pipeline integrates acceleration -- `plan_mu_adapt` reads gyro z and
        the (ICP-off) gravity anchor reads the gravity direction. Differencing this solver's
        velocity at 200 Hz would put the whole contact impulse into one sample and publish 30 g
        spikes on every pebble, which would be less realistic, not more.
        """
        msg = Imu()
        msg.header.stamp = stamp
        msg.header.frame_id = IMU_FRAME
        q = s.odin_quat
        msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w = (
            float(q[0]),
            float(q[1]),
            float(q[2]),
            float(q[3]),
        )
        w = s.odin_ang_vel + self._rng.normal(0.0, GYRO_NOISE, 3)
        msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = map(float, w)
        a = s.gravity_body + self._rng.normal(0.0, ACCEL_NOISE, 3)
        msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = map(
            float, a
        )
        self.pub_imu.publish(msg)

    def _publish_odom(self, s, stamp: TimeMsg) -> None:
        roll, pitch, yaw = _quat_to_rpy(s.odin_quat)
        ex, ey, eyaw = self.odom.update(float(s.odin_pos[0]), float(s.odin_pos[1]), yaw)
        ez, eroll, epitch = self.odom.noisy_vertical(float(s.odin_pos[2]), roll, pitch)

        msg = Odometry()
        msg.header.stamp = stamp
        msg.header.frame_id = ODOM_FRAME
        msg.child_frame_id = BASE_FRAME
        msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z = ex, ey, ez
        qx, qy, qz, qw = _rpy_to_quat(eroll, epitch, eyaw)
        msg.pose.pose.orientation.x = qx
        msg.pose.pose.orientation.y = qy
        msg.pose.pose.orientation.z = qz
        msg.pose.pose.orientation.w = qw
        # Twist is in child_frame_id -- that is what nav_utils/odom_twist_to_child_frame fixes up
        # on the real robot, so we publish it already correct.
        v = s.odin_lin_vel + self._rng.normal(0.0, TWIST_NOISE, 3)
        w = s.odin_ang_vel + self._rng.normal(0.0, GYRO_NOISE, 3)
        msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.linear.z = map(float, v)
        msg.twist.twist.angular.x, msg.twist.twist.angular.y, msg.twist.twist.angular.z = map(
            float, w
        )
        self.pub_odom.publish(msg)

    def _publish_joints(self, s, stamp: TimeMsg) -> None:
        msg = JointState()
        msg.header.stamp = stamp
        msg.name = list(WHEEL_JOINT_NAMES)
        msg.position = [float(v) for v in s.wheel_pos]
        msg.velocity = [float(v) for v in s.wheel_vel]
        self.pub_joints.publish(msg)


def _stamp(t: float) -> TimeMsg:
    sec = int(t)
    nsec = int(round((t - sec) * 1e9))
    if nsec >= 1_000_000_000:  # rounding can tip the fraction over a whole second
        sec += 1
        nsec -= 1_000_000_000
    return TimeMsg(sec=sec, nanosec=nsec)


def _quat_to_rpy(q: np.ndarray) -> tuple[float, float, float]:
    x, y, z, w = (float(v) for v in q)
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return float(roll), float(pitch), float(yaw)


def _rpy_to_quat(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return (
        float(sr * cp * cy - cr * sp * sy),
        float(cr * sp * cy + sr * cp * sy),
        float(cr * cp * sy - sr * sp * cy),
        float(cr * cp * cy + sr * sp * sy),
    )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = OdinSimNode()
    period = node.tick_period / max(node.rtf, 1e-6)
    next_due = time.perf_counter()
    last_report = time.perf_counter()
    last_sim = 0.0
    ticks = 0
    verify_at = int(os.environ.get("ODIN_VERIFY_CUDA", "0"))  # diagnostic; see below
    # Only the viewer needs the yield; headless the loop is not GPU-saturated and sleeping would
    # just throw away throughput.
    # GPU-idle guarantee, only needed when the GL viewer is drawing. A loop that never sleeps
    # keeps the GPU permanently busy, and sustained saturation plus ViewerGL's draws faults the
    # CUDA context (CUDA 719, inside the graph replay). Measured on this box: flat out -> dead in
    # 3-16 s; a flat 4 ms floor -> dead at 26 s; a period giving ~20-25% idle -> 90 s+ clean.
    #
    # So rather than a fixed sleep, track what a tick actually costs and never schedule them
    # closer than cost * IDLE_MARGIN. That self-tunes: on this laptop it settles near 0.75x, on a
    # GPU fast enough to do a tick in well under the budget it stays at the full rate.
    idle_margin = 1.3 if node._viewer else 0.0
    tick_cost = 0.0  # EMA of the wall time one tick takes
    try:
        while rclpy.ok() and node.sim.viewer_running:
            rclpy.spin_once(node, timeout_sec=0.0)  # service /cmd_joints
            if node.sim.viewer_paused:
                # Redraw but do not step. /clock stops with us, so the whole pipeline freezes
                # coherently instead of racing ahead of a stationary robot.
                node.sim.render(node.sim.sim_time)
                continue
            tick_t0 = time.perf_counter()
            sim_t = node.tick()
            ticks += 1
            if idle_margin and ticks > SETTLE_TICKS:
                # Skip the opening ticks: they carry graph capture and kernel compilation, and a
                # single multi-second sample would poison the average and pace the loop to a crawl.
                cost = time.perf_counter() - tick_t0
                tick_cost = cost if tick_cost == 0.0 else 0.9 * tick_cost + 0.1 * cost
            if verify_at and ticks == verify_at:
                # Diagnostic: warp checks the CUDA context after every launch, so a fault reports
                # at the launch that CAUSED it instead of at the next readback. Cannot be on during
                # graph capture, hence arming it a few ticks in, once the graph exists.
                import warp as wp

                wp.config.verify_cuda = True
                node.get_logger().warn(f"CUDA error verification ON from tick {ticks}")

            now = time.perf_counter()
            # Never schedule ticks closer than a tick actually costs plus the idle margin.
            # Capped, so a transient stall can never wedge the loop at a crawl.
            next_due += min(max(period, tick_cost * idle_margin), period * MAX_STRETCH)
            if now < next_due:
                time.sleep(next_due - now)
            else:
                # Overrun: resync instead of sprinting to catch up -- but STILL yield. A loop that
                # never sleeps keeps the GPU permanently busy, and sustained saturation is what
                # faults the CUDA context when the GL viewer is also drawing (CUDA 719). Measured:
                # flat out -> dead in 3-16 s; the same loop with a per-iteration sleep floor ->
                # 90 s clean. ostrich's own InteractiveSimulator never hits this because
                # _pace_real_time() sleeps between frames.
                next_due = now

            if now - last_report >= 5.0:
                achieved = (sim_t - last_sim) / (now - last_report)
                node.get_logger().info(
                    f"sim t={sim_t:7.2f}s  {achieved:5.2f}x realtime  clouds={node._clouds}"
                )
                last_report, last_sim = now, sim_t
    except KeyboardInterrupt:
        pass
    except Exception:
        # SIGTERM (how the test scripts and tmuxinator stop us) makes rclpy invalidate the context
        # underneath a tick that is mid-publish. That is a clean stop, not a failure -- but only if
        # the context really is gone; anything raised while ROS is still up is a genuine bug.
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
