"""Drive the Clearpath Jackal with the keyboard.

i/k: forward/backward
j/l: turn left/right (in place if not driving)
"""

import os
import pathlib
from typing import override

import hydra
import newton
import numpy as np
import warp as wp
from omegaconf import DictConfig
from ostrich import EngineConfig
from ostrich import InteractiveSimulator
from ostrich import LoggingConfig
from ostrich import RenderingConfig
from ostrich import SimulationConfig

try:
    from examples.jackal.common import create_jackal_model
    from examples.jackal.common import JackalConfig
    from examples.jackal.common import wheel_speeds
except ImportError:
    from common import create_jackal_model
    from common import JackalConfig
    from common import wheel_speeds

os.environ["PYOPENGL_PLATFORM"] = "glx"

CONFIG_PATH = pathlib.Path(__file__).parent.parent.joinpath("conf")

# The real robot is limited to 2 m/s and 4 rad/s
DRIVE_SPEED = 1.0  # [m/s]
YAW_RATE = 1.5  # [rad/s]

# Acceleration limits of Clearpath's ROS 2 controller
MAX_ACCEL = 2.0  # [m/s^2]
MAX_YAW_ACCEL = 4.0  # [rad/s^2]


class JackalControlSimulator(InteractiveSimulator):
    def __init__(
        self,
        sim_config: SimulationConfig,
        render_config: RenderingConfig,
        engine_config: EngineConfig,
        logging_config: LoggingConfig,
        k_p: float,
        k_d: float,
        friction: float,
    ):
        self.k_p = k_p
        self.k_d = k_d
        self.friction = friction
        self.twist = np.zeros(2)  # acceleration-limited (v, yaw_rate)
        super().__init__(sim_config, render_config, engine_config, logging_config)

        self.joint_target_vel = wp.zeros_like(self.control.joint_target_vel)

    def desired_twist(self) -> tuple[float, float]:
        """Keyboard command as (v, yaw_rate)."""
        if not hasattr(self.viewer, "is_key_down"):
            return 0.0, 0.0
        key = self.viewer.is_key_down
        return DRIVE_SPEED * (key("i") - key("k")), YAW_RATE * (key("j") - key("l"))

    @override
    def _run_simulation_segment(self, segment_num: int):
        segment_dt = self.clock.steps_per_segment * self.clock.dt
        max_step = np.array([MAX_ACCEL, MAX_YAW_ACCEL]) * segment_dt
        self.twist += np.clip(self.desired_twist() - self.twist, -max_step, max_step)

        # DOFs: 6 for the base, then one for each wheel
        target_vel = np.concatenate([np.zeros(6), wheel_speeds(*self.twist)])
        self.joint_target_vel.assign(np.tile(target_vel, self.simulation_config.num_worlds))
        super()._run_simulation_segment(segment_num)

    @override
    def control_policy(self, current_state: newton.State):
        wp.copy(self.control.joint_target_vel, self.joint_target_vel)

    def build_model(self) -> newton.Model:
        self.builder.rigid_gap = 0.05
        # Contact friction is the average of both shapes, so use the same value for the ground
        ground_cfg = newton.ModelBuilder.ShapeConfig(mu=self.friction)
        self.builder.add_ground_plane(cfg=ground_cfg)

        # Ramp to the left: 1.5 m long, 0.3 m high
        ramp_angle = float(np.arctan2(0.3, 1.5))
        self.builder.add_shape_box(
            -1,
            wp.transform(
                wp.vec3(2.0, 1.2, 0.135),
                wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), -ramp_angle),
            ),
            hx=0.75,
            hy=0.5,
            hz=0.015,
            cfg=ground_cfg,
        )

        # Steps to the right: 5 x 3 cm
        for i in range(5):
            height = 0.03 * (i + 1)
            self.builder.add_shape_box(
                -1,
                wp.transform(wp.vec3(1.5 + 0.3 * i, -1.2, height / 2.0), wp.quat_identity()),
                hx=0.15,
                hy=0.5,
                hz=height / 2.0,
                cfg=ground_cfg,
            )

        create_jackal_model(
            self.builder,
            xform=wp.transform((0.0, 0.0, JackalConfig.REST_HEIGHT), wp.quat_identity()),
            k_p=self.k_p,
            k_d=self.k_d,
            friction=self.friction,
        )
        return self.builder.finalize_replicated(num_worlds=self.simulation_config.num_worlds)


@hydra.main(config_path=str(CONFIG_PATH), config_name="jackal", version_base=None)
def jackal_control_example(cfg: DictConfig):
    sim_config: SimulationConfig = hydra.utils.instantiate(cfg.simulation)
    render_config: RenderingConfig = hydra.utils.instantiate(cfg.rendering)
    engine_config: EngineConfig = hydra.utils.instantiate(cfg.engine)
    logging_config: LoggingConfig = hydra.utils.instantiate(cfg.logging)

    simulator = JackalControlSimulator(
        sim_config=sim_config,
        render_config=render_config,
        engine_config=engine_config,
        logging_config=logging_config,
        k_p=cfg.control.k_p,
        k_d=cfg.control.k_d,
        friction=cfg.friction_coeff,
    )

    simulator.run()


if __name__ == "__main__":
    jackal_control_example()
