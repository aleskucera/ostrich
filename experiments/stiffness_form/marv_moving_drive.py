"""Interactive MARV with moving-shape tracks (marv_moving.py: the capsules are
shapes of the flipper bodies, moved along the track path each step) in the
examples/marv_tracked/control.py box scene, friction model C with contact
compliance 1e-5 and tangential compliance 1e-6.

Driven belts (default): the keys set the belt motors' target speed; each belt's
speed is solved with the robot (motor force capped at marv_moving.BELT_FORCE_CAP).
Pass +kinematic=true for belts that always run at the commanded speed.

Keys: i/k forward/back, j/l turn, m/n front flippers, u/o rear flippers.
Run (from the repo root):
  PYTHONPATH=src python experiments/stiffness_form/marv_moving_drive.py [simulation.target_timestep_seconds=0.05]
"""
import pathlib
import sys
from typing import override

import hydra
import newton
import numpy as np
import warp as wp
from omegaconf import DictConfig
from omegaconf import OmegaConf
from ostrich import InteractiveSimulator

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import marv_conveyor as V  # noqa: E402
import marv_moving as MV  # noqa: E402

CONFIG_PATH = V.ROOT / "examples/conf"
C_ENGINE = {
    "nr": {"friction_model": "fbsoc", "contact_gap": "linear", "atol": 1e-4},
    "linear": {"solver": "gmres_fused", "max_iters": 60, "tol": 1e-6, "atol": 1e-9},
    "compliance": {"contact": 1e-5},
    "relaxation": {"friction_load_gate": -1e30},
}


DRIVEN = True


class MarvMovingSimulator(InteractiveSimulator):
    def __init__(self, sim_config, render_config, engine_config, logging_config):
        self.info = None
        self.driven = DRIVEN
        super().__init__(sim_config, render_config, engine_config, logging_config)
        self.flipper_joints = self.info["flipper_joints"]
        self.solver.contact_model.cf_fbsoc = 1e-6
        self.tracks = MV.MovingTracks(self.model, self.info, self.solver, spin=1.0)
        starts = self.model.joint_qd_start.numpy()
        starts = starts[0] if starts.ndim == 2 else starts
        self.flipper_dof = {code: int(starts[j]) for code, j in self.flipper_joints.items()}
        self.belt_dof = {code: int(starts[j]) for code, j in self.info["belt_joints"].items()}
        self.joint_targets = wp.zeros_like(self.model.joint_target_vel)
        self._targets_np = np.zeros(self.joint_targets.shape, dtype=np.float32)

    def _run_simulation_segment(self, segment_num: int):
        self._update_input()
        super()._run_simulation_segment(segment_num)

    def _update_input(self):
        fwd = turn = front = rear = 0.0
        if hasattr(self.viewer, "is_key_down"):
            key = self.viewer.is_key_down
            fwd = 0.75 * (key("i") - key("k"))
            turn = 0.5 * (key("j") - key("l"))
            front = 1.0 * (key("m") - key("n"))
            rear = 1.0 * (key("u") - key("o"))
        if not self.driven:
            self.tracks.set_speeds(fwd - turn, fwd + turn)
        t = self._targets_np.reshape(-1)
        t[:] = 0.0
        for code, dof in self.flipper_dof.items():
            t[dof] = front if code in ("FL", "FR") else rear
        for code, dof in self.belt_dof.items():
            t[dof] = fwd - turn if code in ("FL", "RL") else fwd + turn
        wp.copy(self.joint_targets, wp.array(self._targets_np, dtype=wp.float32, device=self.model.device))

    @override
    def init_state_fn(self, current_state, next_state, contacts, dt):
        self.solver.integrate_bodies(self.model, current_state, next_state, dt)

    @override
    def control_policy(self, current_state: newton.State):
        self.tracks.after_collide(self.clock.dt, current_state if self.driven else None)
        wp.copy(self.control.joint_target_vel, self.joint_targets)

    def build_model(self) -> newton.Model:
        self.builder.rigid_gap = 0.2
        self.info = MV.add_moving_track_marv(self.builder, wp.transform((0.0, 0.0, 0.5), wp.quat_identity()),
                                             driven=self.driven)
        V.add_box_scene(self.builder)
        return self.builder.finalize_replicated(num_worlds=self.simulation_config.num_worlds, gravity=-9.81)


@hydra.main(config_path=str(CONFIG_PATH), config_name="marv_tracked", version_base=None)
def main(cfg: DictConfig):
    global DRIVEN
    OmegaConf.set_struct(cfg, False)
    DRIVEN = not bool(cfg.pop("kinematic", False))
    cfg.engine = OmegaConf.merge(cfg.engine, C_ENGINE)
    if "target_timestep_seconds" not in str(sys.argv):
        cfg.simulation.target_timestep_seconds = 0.03
    cfg.simulation.duration_seconds = max(cfg.simulation.duration_seconds, 600.0)
    cfg.rendering.target_fps = 1.0 / cfg.simulation.target_timestep_seconds  # one step per frame
    cfg.rendering.start_paused = False
    sim = MarvMovingSimulator(hydra.utils.instantiate(cfg.simulation), hydra.utils.instantiate(cfg.rendering),
                                hydra.utils.instantiate(cfg.engine), hydra.utils.instantiate(cfg.logging))
    sim.run()


if __name__ == "__main__":
    main()
