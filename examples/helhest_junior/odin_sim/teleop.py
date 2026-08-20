"""Keyboard teleop for the Odin sim: IJKL straight onto /cmd_joints.

The same feel as examples/helhest/lidar_teleop.py -- drive the robot around by hand while the real
perception stack maps what it sees -- except the keys travel over ROS instead of into the GL
window, so `elevation_node` is live alongside.

Speeds, the rear-follower rule and the ramp are copied from examples/helhest_junior/control.py so a
hand-driven robot behaves like the one in that demo: base 5.0 rad/s, turn 3.0, rear = mean(L, R),
accel 10 rad/s^2 up and 20 down.

HOLD-TO-DRIVE. A terminal cannot see key RELEASES, only presses -- so a held key is inferred from
the terminal's own auto-repeat: each press refreshes a deadline `hold_time` in the future, and the
key counts as down until it lapses. Holding a key therefore drives continuously and letting go
coasts to a stop. `hold_time` defaults to 0.6 s to bridge the ~0.5 s delay most terminals leave
before auto-repeat starts; raise it if holding a key stutters, lower it for a crisper stop. With
key-repeat switched off entirely each tap still gives a 0.6 s pulse, so it stays drivable.

SAFETY: the planner publishes /cmd_joints too, and two publishers on it fight. Start the stack
with `-p plan_actuate:=false` (the sim-demo tmuxinator's `teleop` pane does this for you) or simply
never set a goal. Zeros are published on the way out, however this exits.

    python3 -m examples.helhest_junior.odin_sim.teleop
"""

from __future__ import annotations

import argparse
import select
import sys
import termios
import time
import tty

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

# /cmd_joints name order, matching helhest.control.command.JOINT_NAMES.
CMD_JOINT_NAMES = ("left_wheel_j", "rear_wheel_j", "right_wheel_j")

BASE_SPEED = 5.0  # [rad/s] wheel speed for straight driving
TURN_SPEED = 3.0  # [rad/s] differential added for a turn
MAX_ACCEL = 10.0  # [rad/s^2] speeding up:  0 -> 5.0 in 0.5 s
MAX_DECEL = 20.0  # [rad/s^2] stopping:   5.0 -> 0   in 0.25 s

HELP = """
  i / k    forward / back        j / l    turn left / right
  space    stop now              + / -    speed scale
  q        quit (publishes zeros)
"""


class Teleop(Node):
    def __init__(self, rate: float, hold_time: float):
        super().__init__("odin_teleop")
        self.pub = self.create_publisher(JointState, "/cmd_joints", 10)
        self.period = 1.0 / rate
        self.hold_time = hold_time
        self.scale = 1.0
        self._held: dict[str, float] = {}  # key -> deadline after which it counts as released
        self._cmd = np.zeros(3, np.float32)  # [left, right, rear], ramped

    def _key_down(self, key: str, now: float) -> bool:
        return self._held.get(key, 0.0) > now

    def handle_key(self, ch: str, now: float) -> bool:
        """Returns False to quit."""
        if ch in "ijkl":
            self._held[ch] = now + self.hold_time
        elif ch == " ":
            self._held.clear()
            self._cmd[:] = 0.0  # skip the ramp: an emergency stop should be immediate
        elif ch in "+=":
            self.scale = min(self.scale + 0.1, 2.0)
        elif ch in "-_":
            self.scale = max(self.scale - 0.1, 0.1)
        elif ch in ("q", "\x03"):  # q or Ctrl-C
            return False
        return True

    def step(self, now: float, dt: float) -> None:
        """Ramp toward what the keys ask for and publish it."""
        left = right = 0.0
        if self._key_down("i", now):
            left += BASE_SPEED * self.scale
            right += BASE_SPEED * self.scale
        if self._key_down("k", now):
            left -= BASE_SPEED * self.scale
            right -= BASE_SPEED * self.scale
        if self._key_down("j", now):
            left -= TURN_SPEED * self.scale
            right += TURN_SPEED * self.scale
        if self._key_down("l", now):
            left += TURN_SPEED * self.scale
            right -= TURN_SPEED * self.scale

        target = np.array([left, right, (left + right) / 2.0], np.float32)
        # Accel limit while the magnitude grows, decel limit while it shrinks -- so releasing a key
        # stops harder than pressing one accelerates, exactly as in the GL demo.
        accelerating = np.abs(target) >= np.abs(self._cmd)
        max_delta = np.where(accelerating, MAX_ACCEL * dt, MAX_DECEL * dt).astype(np.float32)
        self._cmd = (self._cmd + np.clip(target - self._cmd, -max_delta, max_delta)).astype(
            np.float32
        )
        self.publish(self._cmd)

    def publish(self, cmd) -> None:
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(CMD_JOINT_NAMES)
        # /cmd_joints is ordered [left, rear, right]; the internal command is [left, right, rear].
        msg.velocity = [float(cmd[0]), float(cmd[2]), float(cmd[1])]
        self.pub.publish(msg)

    def status(self) -> str:
        keys = "".join(k.upper() if self._key_down(k, time.monotonic()) else "." for k in "ijkl")
        return (
            f"\r[{keys}] scale {self.scale:.1f}  "
            f"L {self._cmd[0]:+5.2f}  R {self._cmd[1]:+5.2f}  rear {self._cmd[2]:+5.2f} rad/s   "
        )


def main(args=None) -> None:
    parser = argparse.ArgumentParser(description="Keyboard teleop for the Odin sim.")
    parser.add_argument("--rate", type=float, default=20.0, help="publish rate [Hz]")
    parser.add_argument(
        "--hold-time",
        type=float,
        default=0.6,
        help="seconds a key counts as held after its last auto-repeat (default 0.6)",
    )
    # parse_known_args so any --ros-args pass through to rclpy, as traj_logger.py does.
    ns, ros_args = parser.parse_known_args()

    if not sys.stdin.isatty():
        print("ERROR: teleop needs a terminal (it reads raw keypresses).", file=sys.stderr)
        sys.exit(1)

    rclpy.init(args=ros_args or None)
    node = Teleop(ns.rate, ns.hold_time)
    print(f"odin teleop -> /cmd_joints   (hold-time {ns.hold_time:.2f} s)")
    print(HELP)

    old = termios.tcgetattr(sys.stdin)
    last = time.monotonic()
    try:
        tty.setcbreak(sys.stdin.fileno())
        while rclpy.ok():
            # Drain everything queued: auto-repeat delivers bursts, and reading one char per tick
            # would lag further and further behind the keyboard.
            while select.select([sys.stdin], [], [], 0.0)[0]:
                if not node.handle_key(sys.stdin.read(1), time.monotonic()):
                    return
            now = time.monotonic()
            dt = max(now - last, 1e-3)
            last = now
            node.step(now, dt)
            sys.stdout.write(node.status())
            sys.stdout.flush()
            rclpy.spin_once(node, timeout_sec=0.0)
            time.sleep(node.period)
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
        print()
        try:
            # However we got here, leave the wheels stopped rather than at the last command.
            for _ in range(3):
                node.publish(np.zeros(3, np.float32))
                time.sleep(0.02)
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
