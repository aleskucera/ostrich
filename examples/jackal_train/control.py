"""Drive a train of Clearpath Jackals over uneven terrain with the keyboard.

i/k: forward/backward
j/l: turn left/right while driving

You drive the first Jackal, and each of the others steers towards the one ahead of it (the last
one leads in reverse). Without this, the rear Jackals push the train until it jackknifes.

The number of Jackals (1 to 7, default 5) is set on the command line:
    python examples/jackal_train/control.py num_jackals=3
"""

import os
import pathlib
from typing import override

import hydra
import newton
import numpy as np
import openmesh
import warp as wp
from omegaconf import DictConfig
from ostrich import EngineConfig
from ostrich import InteractiveSimulator
from ostrich import LoggingConfig
from ostrich import RenderingConfig
from ostrich import SimulationConfig

try:
    from examples.jackal_train.common import create_jackal_train_model
    from examples.jackal_train.common import JackalTrainConfig
except ImportError:
    from common import create_jackal_train_model
    from common import JackalTrainConfig

# After common, which makes the examples package importable when run as a script
from examples.jackal.common import JackalConfig
from examples.jackal.common import wheel_speeds
from examples.jackal.control import DRIVE_SPEED
from examples.jackal.control import MAX_ACCEL
from examples.jackal.control import MAX_YAW_ACCEL

os.environ["PYOPENGL_PLATFORM"] = "glx"

CONFIG_PATH = pathlib.Path(__file__).parent.parent.joinpath("conf")
ASSETS_DIR = pathlib.Path(__file__).parent.parent.joinpath("assets")

YAW_RATE = 0.8  # [rad/s], a 1.25 m turning radius at DRIVE_SPEED
FOLLOW_GAIN = 2.0  # 1 is the yaw rate of an ideal trailer; more keeps the hitch angles smaller

START_X = 1.5  # first module; the train extends along -x


class JackalTrainControlSimulator(InteractiveSimulator):
    def __init__(
        self,
        sim_config: SimulationConfig,
        render_config: RenderingConfig,
        engine_config: EngineConfig,
        logging_config: LoggingConfig,
        num_jackals: int,
        k_p: float,
        k_d: float,
        friction: float,
    ):
        self.num_jackals = num_jackals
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

    def module_twists(self) -> np.ndarray:
        """(v, yaw_rate) of each module, shape (num_worlds, num_jackals, 2)."""
        num_worlds = self.simulation_config.num_worlds
        body_q = self.current_state.body_q.numpy().reshape(num_worlds, -1, 7)
        q = body_q[:, self.chassis_links]
        yaw = 2.0 * np.arctan2(q[..., 5], q[..., 6])

        twists = np.tile(self.twist, (num_worlds, self.num_jackals, 1))
        v = self.twist[0]
        # Angle at each hitch, from the rear to the front module, wrapped to [-pi, pi)
        hitch = (yaw[:, :-1] - yaw[:, 1:] + np.pi) % (2.0 * np.pi) - np.pi
        follow_rate = FOLLOW_GAIN * v / JackalTrainConfig.SPACING * hitch
        if v >= 0.0:
            twists[:, 1:, 1] = follow_rate  # the first module leads
        else:
            twists[:, :-1, 1] = follow_rate  # the last module leads
        return twists

    @override
    def _run_simulation_segment(self, segment_num: int):
        segment_dt = self.clock.steps_per_segment * self.clock.dt
        max_step = np.array([MAX_ACCEL, MAX_YAW_ACCEL]) * segment_dt
        self.twist += np.clip(self.desired_twist() - self.twist, -max_step, max_step)

        # DOFs: (6 base, 4 wheels) for the first module, (3 hitch, 4 wheels) for the others
        target_vel = []
        for world_twists in self.module_twists():
            for i, twist in enumerate(world_twists):
                target_vel += [np.zeros(6 if i == 0 else 3), wheel_speeds(*twist)]
        self.joint_target_vel.assign(np.concatenate(target_vel))
        super()._run_simulation_segment(segment_num)

    @override
    def control_policy(self, current_state: newton.State):
        wp.copy(self.control.joint_target_vel, self.joint_target_vel)

    def build_model(self) -> newton.Model:
        self.builder.rigid_gap = 0.05
        # Contact friction is the average of both shapes, so use the same value for the ground
        # (gap: as the terrain of test_scripts/deflation; a smaller gap gives fewer contacts)
        ground_cfg = newton.ModelBuilder.ShapeConfig(mu=self.friction, gap=0.1)

        surface = openmesh.read_trimesh(str(ASSETS_DIR.joinpath("surface.obj")))
        indices = np.array(surface.face_vertex_indices(), dtype=np.int32).flatten()
        points = np.array(surface.points()) * np.array([6.0, 6.0, 4.0])
        self.builder.add_shape_mesh(body=-1, mesh=newton.Mesh(points, indices), cfg=ground_cfg)

        # Start just above the highest point under the train
        x, y, z = points.T
        rear_x = START_X - (self.num_jackals - 1) * JackalTrainConfig.SPACING
        under = (x > rear_x - 0.3) & (x < START_X + 0.3) & (np.abs(y) < 0.3)
        start_z = float(z[under].max()) + JackalConfig.REST_HEIGHT + 0.02

        self.chassis_links = create_jackal_train_model(
            self.builder,
            self.num_jackals,
            xform=wp.transform((START_X, 0.0, start_z), wp.quat_identity()),
            k_p=self.k_p,
            k_d=self.k_d,
            friction=self.friction,
        )
        return self.builder.finalize_replicated(num_worlds=self.simulation_config.num_worlds)


@hydra.main(config_path=str(CONFIG_PATH), config_name="jackal-train", version_base=None)
def jackal_train_control_example(cfg: DictConfig):
    sim_config: SimulationConfig = hydra.utils.instantiate(cfg.simulation)
    render_config: RenderingConfig = hydra.utils.instantiate(cfg.rendering)
    engine_config: EngineConfig = hydra.utils.instantiate(cfg.engine)
    logging_config: LoggingConfig = hydra.utils.instantiate(cfg.logging)

    simulator = JackalTrainControlSimulator(
        sim_config=sim_config,
        render_config=render_config,
        engine_config=engine_config,
        logging_config=logging_config,
        num_jackals=cfg.num_jackals,
        k_p=cfg.control.k_p,
        k_d=cfg.control.k_d,
        friction=cfg.friction_coeff,
    )

    simulator.run()


if __name__ == "__main__":
    jackal_train_control_example()
