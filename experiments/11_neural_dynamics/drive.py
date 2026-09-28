"""Drive Ostrich and learned Helhest Junior simulators side by side with the keyboard,
in Newton's GL viewer.

    I / K   forward / backward        J / L   turn left / right
    U       put every network robot back onto the Ostrich robot
    R       restart everyone from the start pose
    0-9     show / hide that lane (on terrain the robots overlap, so hide some to compare)
    SPACE   pause (viewer)

Every lane gets the same wheel commands. Lane 0 is Ostrich (unless --no-ostrich),
then one lane per network, 3.5 m apart along +y (on terrain the robots are drawn on
top of each other, since they share the ground). The viewer's side panel lists the
lanes and each network's live distance and heading difference to Ostrich.

The scene is the training setup: the robot as in robot.build_model (velocity drive,
gain --k-p, no damping) on the ground plane or on a terrain.generate() heightfield,
stepped at dt = 0.02 s.

    PYTHONPATH=src:<newton> python experiments/11_neural_dynamics/drive.py            # demo models
    ... drive.py --model "mine=path/to/model.pt" --model "other=..." --terrain-seed 100
"""
import argparse
import os
import pathlib
import sys

import numpy as np
import torch
import warp as wp

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import representation as R  # noqa: E402
import robot  # noqa: E402
import terrain as TR  # noqa: E402
from neural_engine import NeuralEngineConfig  # noqa: E402
from examples.helhest_junior.common import create_helhest_junior_model  # noqa: E402
from ostrich import InteractiveSimulator, LoggingConfig, RenderingConfig, SimulationConfig  # noqa: E402
from ostrich.core.model_builder import OstrichModelBuilder  # noqa: E402

os.environ.setdefault("PYOPENGL_PLATFORM", "glx")
DT = 0.02
LANE = 3.5
MODELS = HERE / "models"
DEMO = [("random commands, NeRD MLP, 4M", MODELS / "budget_hard_B4000000_s0.pt"),
        ("driving + random mix, large MLP, 4M", MODELS / "drive_mix-large_s0.pt"),
        ("driving only, large MLP, 4M", MODELS / "drive_drive-large_s0.pt")]


def yaw_of(q):
    return np.arctan2(2 * (q[6] * q[5] + q[3] * q[4]), 1 - 2 * (q[4] ** 2 + q[5] ** 2))


class DriveSimulator(InteractiveSimulator):
    def __init__(self, args, models, terrain):
        self.args, self.models, self.terrain = args, models, terrain
        self.ostrich = not args.no_ostrich
        self.first = 1 if self.ostrich else 0
        self.num_worlds = self.first + len(models)
        super().__init__(
            SimulationConfig(duration_seconds=args.duration, target_timestep_seconds=DT, num_worlds=self.num_worlds,
                             use_cuda_graph=False),
            RenderingConfig(vis_type="gl", target_fps=25, real_time=True, start_paused=False),
            NeuralEngineConfig(checkpoints=tuple(str(p) for _, p in models), compare=self.ostrich, terrain=terrain, dt=DT,
                               ostrich_fixed_iterations=args.exact_ostrich),
            LoggingConfig(),
        )
        if terrain is not None:
            # draw a coarse copy of the terrain: at full resolution (4M vertices for 100 m at 5 cm)
            # the viewer takes ~165 ms per frame on an integrated GPU. Physics and the networks keep
            # the full terrain; the drawing model has the same bodies, so log_state works unchanged.
            self.viewer.set_model(self._build(OstrichModelBuilder(), TR.coarsened(terrain, args.render_cell)))
        self.viewer.set_world_offsets((0.0, LANE if terrain is None else 0.0, 0.0))
        if not args.detailed:
            # the collision shapes (what the simulator and the networks see), no shadows (switched off
            # after the first frame, which sets up the light matrix): ~10x cheaper to draw than the
            # visual meshes, which an integrated GPU can struggle with
            self.viewer.show_collision = True
        self.dofs = self.model.joint_dof_count // self.num_worlds
        self._cmd = np.zeros(3, np.float32)
        self._start = (self.current_state.body_q.numpy().copy(), self.current_state.body_qd.numpy().copy())
        self._gaps = [(0.0, 0.0)] * len(models)
        self._segments = 0
        self._visible = set(range(self.num_worlds))
        self._digit_was_down = [False] * min(self.num_worlds, 10)
        self.viewer.register_ui_callback(self._panel, "side")

    def build_model(self):
        return self._build(self.builder, self.terrain)

    def _build(self, builder, terrain):
        z0 = 0.5
        shared = None
        if terrain is None:
            builder.add_ground_plane()
        else:
            shared = type(builder)()                         # the terrain once, shared by every lane
            TR.add_to_builder(shared, terrain)
            z, _ = R.height_normal(self.terrain.tensors(), torch.zeros(()), torch.zeros(()))   # start on the true terrain
            z0 += float(z)
        create_helhest_junior_model(builder, xform=wp.transform(wp.vec3(0.0, 0.0, z0), wp.quat_identity()),
                                    is_visible=self.args.detailed, control_mode="velocity", k_p=self.args.k_p, k_d=0.0)
        return builder.finalize_replicated(num_worlds=self.num_worlds, gravity=-9.81, global_builder=shared)

    # ---------- input ----------
    def _update_input(self):
        """I/J/K/L as in examples/helhest_junior/control.py, rate-limited."""
        left = right = 0.0
        v = self.viewer
        if v.is_key_down("i"):
            left += self.args.speed; right += self.args.speed
        if v.is_key_down("k"):
            left -= self.args.speed; right -= self.args.speed
        if v.is_key_down("j"):
            left -= self.args.turn; right += self.args.turn
        if v.is_key_down("l"):
            left += self.args.turn; right -= self.args.turn
        target = np.array([left, right, (left + right) / 2], np.float32)
        seg_dt = self.steps_per_segment * self.clock.dt
        limit = np.where(np.abs(target) >= np.abs(self._cmd), 10.0, 20.0) * seg_dt       # rad/s^2 up / down
        self._cmd = (self._cmd + np.clip(target - self._cmd, -limit, limit)).astype(np.float32)
        if self.ostrich and v.is_key_down("u"):
            self._copy_world0()
        if v.is_key_down("r"):
            self._restart()
        for lane, was in enumerate(self._digit_was_down):
            down = v.is_key_down(str(lane))
            if down and not was:                                     # toggle on the key press
                self._visible ^= {lane}
                self.viewer.set_visible_worlds(sorted(self._visible) or None)
            self._digit_was_down[lane] = down

    def _copy_world0(self):
        """Put every network robot onto the Ostrich robot (world 0)."""
        for arr in (self.current_state.body_q, self.current_state.body_qd):
            x = arr.numpy().reshape(self.num_worlds, 4, -1)
            x[1:] = x[0]
            arr.assign(x.reshape(-1, x.shape[-1]))

    def _restart(self):
        self.current_state.body_q.assign(self._start[0])
        self.current_state.body_qd.assign(self._start[1])
        self._cmd[:] = 0.0

    def control_policy(self, current_state):
        tv = np.zeros((self.num_worlds, self.dofs), np.float32)
        tv[:, robot.WHEEL_DOFS] = self._cmd
        self.control.joint_target_vel.assign(tv.reshape(-1))

    # ---------- reporting ----------
    def _measure(self):
        if not self.ostrich:
            return
        q = self.current_state.body_q.numpy().reshape(self.num_worlds, 4, 7)[:, 0]
        self._gaps = [(float(np.linalg.norm(q[w, :3] - q[0, :3])),
                       float(np.degrees((yaw_of(q[w]) - yaw_of(q[0]) + np.pi) % (2 * np.pi) - np.pi)))
                      for w in range(1, self.num_worlds)]

    def _panel(self, imgui):
        imgui.text("I/K forward/back   J/L turn")
        imgui.text("U snap networks onto Ostrich   R restart   0-9 show/hide lane")
        imgui.text(f"wheel targets [rad/s]: {self._cmd[0]:+.1f} {self._cmd[1]:+.1f} {self._cmd[2]:+.1f}")
        imgui.separator()
        where = "along +y" if self.terrain is None else "overlaid"
        imgui.text(f"lanes ({where}):")
        shown = lambda w: " " if w in self._visible else "(hidden) "
        if self.ostrich:
            imgui.text(f"  0  {shown(0)}Ostrich (ground truth)")
        for i, (label, _) in enumerate(self.models):
            gap = f"   {self._gaps[i][0]:5.2f} m {self._gaps[i][1]:+6.1f} deg" if self.ostrich else ""
            imgui.text(f"  {self.first + i}  {shown(self.first + i)}{label}{gap}")

    def _run_simulation_segment(self, segment_num):
        self._update_input()
        super()._run_simulation_segment(segment_num)
        self._segments += 1
        if self._segments == 2 and not self.args.detailed:           # frame 1 was drawn with shadows
            self.viewer.renderer.draw_shadows = False
        self._measure()
        if self.ostrich and self._segments % 25 == 0:
            gaps = "  ".join(f"[{self.first + i}] {d:.2f} m {h:+.1f} deg" for i, (d, h) in enumerate(self._gaps))
            print(f"t = {self.clock.time:6.1f} s  network - Ostrich: {gaps}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", default=[], metavar="LABEL=PATH",
                    help="a network to drive (repeatable); default: the demo models found in models/")
    ap.add_argument("--no-ostrich", action="store_true", help="networks only, no Ostrich lane")
    ap.add_argument("--terrain-seed", type=int, default=-1, help="-1: flat ground")
    ap.add_argument("--terrain-extent", type=float, default=30.0, help="terrain side length [m] (as in its dataset)")
    ap.add_argument("--render-cell", type=float, default=0.5, help="grid spacing of the drawn terrain [m] (physics: 0.05)")
    ap.add_argument("--k-p", type=float, default=250.0, help="wheel drive gain (training range 100-1000)")
    ap.add_argument("--speed", type=float, default=5.0, help="wheel target for I/K [rad/s]")
    ap.add_argument("--turn", type=float, default=3.0, help="differential wheel target for J/L [rad/s]")
    ap.add_argument("--duration", type=float, default=3600.0)
    ap.add_argument("--detailed", action="store_true", help="draw the detailed visual meshes and shadows")
    ap.add_argument("--exact-ostrich", action="store_true",
                    help="Ostrich with the fixed 16 solver iterations used for the training data (~4.6x more GPU "
                         "work than the default early stopping, which stays within ~0.1 m over 8 s)")
    a = ap.parse_args()
    if a.model:
        models = [tuple(m.split("=", 1)) if "=" in m else (pathlib.Path(m).stem, m) for m in a.model]
    else:
        models = [(label, p) for label, p in DEMO if p.exists()]
        missing = [str(p.name) for _, p in DEMO if not p.exists()]
        if missing:
            print(f"demo checkpoints not found, skipped: {', '.join(missing)}")
    terrain = None if a.terrain_seed < 0 else TR.generate(TR.TerrainConfig(seed=a.terrain_seed, extent=a.terrain_extent))
    DriveSimulator(a, models, terrain).run()


if __name__ == "__main__":
    main()
