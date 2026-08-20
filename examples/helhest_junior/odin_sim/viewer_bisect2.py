"""Bisection step 2: MY model and engine, driven by ostrich's own InteractiveSimulator.run().

viewer_bisect.py showed the fault survives with no ROS, no cloud, no contacts and a coarse mesh.
The one structural difference left from lidar_teleop.py -- which does NOT fault, even alongside
elevation_node and rviz -- is that it drives ViewerGL through InteractiveSimulator.run() while the
sim node drives it from a hand-written loop.

This runs the identical world, robot, engine config and viewer through InteractiveSimulator. If it
survives, the loop is the cause and the fix is to adopt that structure. If it faults, the cause is
in the model/engine and lidar_teleop differs somewhere else again.

    python3 -m examples.helhest_junior.odin_sim.viewer_bisect2
"""

from __future__ import annotations

import os

SCAN = os.environ.get("BISECT_SCAN", "1") not in ("", "0")

from typing import override

import newton
import numpy as np
import warp as wp
from ostrich import InteractiveSimulator
from ostrich import LoggingConfig
from ostrich import RenderingConfig
from ostrich import SimulationConfig

from examples.helhest_junior.common import create_helhest_junior_model
from examples.helhest_junior.common import HelhestJuniorConfig
from examples.helhest_junior.odin_sim import world as world_mod
from examples.helhest_junior.odin_sim.sim import _apply_wheel_velocity_kernel
from examples.helhest_junior.odin_sim.sim import default_engine_config
from examples.helhest_junior.odin_sim.sim import DOF_LEFT
from examples.helhest_junior.odin_sim.sim import DOF_REAR
from examples.helhest_junior.odin_sim.sim import DOF_RIGHT
from examples.helhest_junior.odin_sim.sim import ODIN_MOUNT_XYZ
from examples.helhest_junior.odin_sim.sensor import OdinSensor


class OdinInteractive(InteractiveSimulator):
    """Exactly OdinSim's scene, but stepped and rendered by ostrich's stock interactive loop."""

    def __init__(self, *args, **kwargs):
        self.world_name = "pillars"
        self.terrain_mu = 0.8
        super().__init__(*args, **kwargs)
        self._wheel_cmd = wp.zeros(3, dtype=wp.float32, device=self.model.device)
        self._cmd_host = wp.zeros(3, dtype=wp.float32, device="cpu")
        self._target_buffer = wp.zeros_like(self.model.joint_target_vel)
        self._cmd_host.assign(np.array([5.0, 1.0, 3.0], np.float32))  # drive and turn
        wp.copy(self._wheel_cmd, self._cmd_host)
        # SCAN, with no ROS anywhere in the process. This is the last two-way split: the good loop
        # survives without it, so if it faults here the ray-cast is the cause; if it survives,
        # rclpy is.
        self._sensor = OdinSensor(self.model, 0, ODIN_MOUNT_XYZ) if SCAN else None
        self._next_scan = 0.0

    @override
    def _render(self, segment_num: int):
        if self._sensor is not None:
            t = segment_num * self.steps_per_segment * self.clock.dt
            if t >= self._next_scan:
                self._sensor.scan(self.current_state)  # same 14.5 Hz the node uses
                self._next_scan = t + 1.0 / 14.5
        super()._render(segment_num)

    @override
    def build_model(self) -> newton.Model:
        self.builder.rigid_gap = 0.01
        hm, start, _goal = world_mod.load_world(self.world_name)
        sx, sy, syaw = start
        spawn_z = float(hm.sample(sx, sy)) + HelhestJuniorConfig.WHEEL_RADIUS + 0.02
        create_helhest_junior_model(
            self.builder,
            xform=wp.transform(
                wp.vec3(sx, sy, spawn_z), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), syaw)
            ),
            control_mode="velocity",
            k_p=250.0,
            k_d=0.0,
            friction_left_right=0.8,
            friction_rear=0.8,
        )
        world_mod.add_terrain(self.builder, hm, self.terrain_mu)
        return self.builder.finalize_replicated(num_worlds=1)

    @override
    def init_state_fn(self, current_state, next_state, contacts, dt):
        self.solver.integrate_bodies(self.model, current_state, next_state, dt)

    @override
    def control_policy(self, current_state: newton.State):
        wp.launch(
            kernel=_apply_wheel_velocity_kernel,
            dim=1,
            inputs=[self._wheel_cmd, self._target_buffer, DOF_LEFT, DOF_RIGHT, DOF_REAR],
            device=self.model.device,
        )
        wp.copy(self.control.joint_target_vel, self._target_buffer)


def main() -> None:
    sim = OdinInteractive(
        SimulationConfig(
            duration_seconds=600.0, target_timestep_seconds=0.02, num_worlds=1, use_cuda_graph=True
        ),
        # start_paused defaults to True, which is why a casual run of lidar_teleop shows
        # "Simulating: 0it" and never replays a graph at all. It must be off for this to be a
        # like-for-like comparison with the ROS node, which steps from its very first tick.
        RenderingConfig(vis_type="gl", target_fps=30, real_time=True, start_paused=False),
        default_engine_config(),
        LoggingConfig(),
    )
    print(f"InteractiveSimulator loop, graphs={sim.use_cuda_graph}. Close the window to stop.")
    sim.run()


if __name__ == "__main__":
    main()
