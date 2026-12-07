"""Drive the TAROS 6x6 with the keyboard.

i/k: forward/backward
j/l: turn left/right while driving, spin in place otherwise
u/o: crab left/right while driving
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
    from examples.taros_6.common import create_taros6_model
    from examples.taros_6.common import Taros6Config
    from examples.taros_6.common import wheel_commands
except ImportError:
    from common import create_taros6_model
    from common import Taros6Config
    from common import wheel_commands

os.environ["PYOPENGL_PLATFORM"] = "glx"

CONFIG_PATH = pathlib.Path(__file__).parent.parent.joinpath("conf")

DRIVE_SPEED = 2.0  # [m/s]
CRAB_SPEED = 1.0  # sideways [m/s]
YAW_RATE = 0.8  # [rad/s], a 2.5 m turning radius at DRIVE_SPEED

MAX_STEER_RATE = 1.0  # [rad/s]
MAX_WHEEL_ACCEL = 8.0  # [rad/s^2]
REALIGN_ANGLE = np.deg2rad(30.0)  # wheels stop while further than this from their target angle


def step_towards(current: np.ndarray, target: np.ndarray, max_step: float) -> np.ndarray:
    """Moves all wheels proportionally, so that they reach their targets together."""
    delta = target - current
    largest = np.abs(delta).max()
    return target if largest <= max_step else current + delta * (max_step / largest)


class Taros6ControlSimulator(InteractiveSimulator):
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
        self.steer_angles = np.zeros(6)
        self.wheel_speeds = np.zeros(6)
        super().__init__(sim_config, render_config, engine_config, logging_config)

        self.joint_target_pos = wp.zeros_like(self.control.joint_target_pos)
        self.joint_target_vel = wp.zeros_like(self.control.joint_target_vel)

    def desired_twist(self) -> tuple[float, float, float]:
        """Keyboard command as (vx, vy, yaw_rate)."""
        if not hasattr(self.viewer, "is_key_down"):
            return 0.0, 0.0, 0.0
        key = self.viewer.is_key_down
        drive = key("i") - key("k")
        turn = key("j") - key("l")
        # Wheels cannot steer to 90 deg, so crabbing needs forward or backward motion
        crab = (key("u") - key("o")) * abs(drive)
        return DRIVE_SPEED * drive, CRAB_SPEED * crab, YAW_RATE * turn

    @override
    def _run_simulation_segment(self, segment_num: int):
        segment_dt = self.clock.steps_per_segment * self.clock.dt
        angles, speeds = wheel_commands(*self.desired_twist())
        if np.abs(angles - self.steer_angles).max() > REALIGN_ANGLE:
            speeds = np.zeros(6)
        self.steer_angles = step_towards(self.steer_angles, angles, MAX_STEER_RATE * segment_dt)
        self.wheel_speeds = step_towards(self.wheel_speeds, speeds, MAX_WHEEL_ACCEL * segment_dt)

        # DOFs: 6 for the base, then (steer, drive) for each wheel
        target_pos = np.zeros(18)
        target_vel = np.zeros(18)
        target_pos[6::2] = self.steer_angles
        target_vel[7::2] = self.wheel_speeds
        num_worlds = self.simulation_config.num_worlds
        self.joint_target_pos.assign(np.tile(target_pos, num_worlds))
        self.joint_target_vel.assign(np.tile(target_vel, num_worlds))
        super()._run_simulation_segment(segment_num)

    @override
    def control_policy(self, current_state: newton.State):
        wp.copy(self.control.joint_target_pos, self.joint_target_pos)
        wp.copy(self.control.joint_target_vel, self.joint_target_vel)

    def build_model(self) -> newton.Model:
        self.builder.rigid_gap = 0.2
        ground_cfg = newton.ModelBuilder.ShapeConfig(mu=0.3)
        self.builder.add_ground_plane(cfg=ground_cfg)

        # Ramp to the left: 5 m long, 1 m high
        ramp_angle = float(np.arctan2(1.0, 5.0))
        self.builder.add_shape_box(
            -1,
            wp.transform(
                wp.vec3(7.0, 4.0, 0.45),
                wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), -ramp_angle),
            ),
            hx=2.5,
            hy=2.0,
            hz=0.05,
            cfg=ground_cfg,
        )

        # Steps to the right: 6 x 8 cm
        for i in range(6):
            height = 0.08 * (i + 1)
            self.builder.add_shape_box(
                -1,
                wp.transform(wp.vec3(5.0 + 0.6 * i, -4.0, height / 2.0), wp.quat_identity()),
                hx=0.3,
                hy=2.0,
                hz=height / 2.0,
                cfg=ground_cfg,
            )

        create_taros6_model(
            self.builder,
            xform=wp.transform((0.0, 0.0, Taros6Config.WHEEL_RADIUS), wp.quat_identity()),
            k_p=self.k_p,
            k_d=self.k_d,
            friction=self.friction,
        )
        return self.builder.finalize_replicated(num_worlds=self.simulation_config.num_worlds)


@hydra.main(config_path=str(CONFIG_PATH), config_name="taros-6", version_base=None)
def taros6_control_example(cfg: DictConfig):
    sim_config: SimulationConfig = hydra.utils.instantiate(cfg.simulation)
    render_config: RenderingConfig = hydra.utils.instantiate(cfg.rendering)
    engine_config: EngineConfig = hydra.utils.instantiate(cfg.engine)
    logging_config: LoggingConfig = hydra.utils.instantiate(cfg.logging)

    simulator = Taros6ControlSimulator(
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
    taros6_control_example()
