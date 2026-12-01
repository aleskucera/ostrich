"""Render the scenes of the in-engine DPCR experiments, for screenshots.

Builds the scene exactly as engine_scenes.py does for the figures (one world, the
scene's own step size, targets and number of steps) and steps the engine live in
Newton's GL viewer.

`marv` is the tracked MARV (since 2026-12-01; see engine_scenes.py): its tracks are
moved along their path every step by the scene's driver, as in the experiments.

Starts paused so the camera can be set up first. Keys:
    space   pause / resume              .       one step while paused
    f       frame the camera on the whole model (incl. terrain)    h   hide / show the UI panel
    p       save a screenshot (scene only, no UI) to --out
    r       restart the scene               esc     quit
Camera: drag to orbit, right-drag / WASD to move, scroll to zoom.
The simulation runs on past the scene's number of steps (the experiments' horizon)
until the window is closed, with the scene's targets continued; that part is for
visualisation only.

Run (from the repo root):
    PYTHONPATH=. .venv/bin/python test_scripts/deflation/render_scenes.py terrain
    ... chain
    ... marv --width 2560 --height 1440 --out screenshots
"""

import argparse
import ctypes
from pathlib import Path

import newton
import numpy as np
import warp as wp
from PIL import Image

from ostrich.core.engine_config import LinearSolverConfig
from ostrich.simulation.sim_config import _keep_glx_off_the_compute_gpu
from test_scripts.deflation.engine_dpcr import driver_for, make_engine, set_targets
from test_scripts.deflation.engine_scenes import SCENES


class ExperimentScene:
    """A scene of engine_scenes.py, with its own targets continued past its horizon."""

    def __init__(self, name):
        self.name, self.scene = name, SCENES[name]
        self.model = self.scene.build(1)
        self.engine = make_engine(self.model, self.scene, LinearSolverConfig())
        self.dt, self.horizon = self.scene.dt, self.scene.steps
        self.drive = driver_for(self.model, self.scene)

    def apply_controls(self, control, step):
        self.drive(step)
        set_targets(self.model, control, self.scene, step)

    def reset_controls(self, control):
        self.drive(-1)                            # kinematic parts back to their start pose


# Start view per scene: (direction from the bodies to the camera, distance / body extent).
# The chain swings in the y-z plane (joint axis = world x), so it is seen from the side.
VIEWS = {"chain": ((-1.0, 0.0, 0.15), 1.3)}
DEFAULT_VIEW = ((-0.7, -0.7, 0.45), 2.5)


def look_at_robot(viewer, state, scene_name):
    """Start camera on the bodies (not on the terrain mesh, which `f` frames as well and
    which makes Helhest a few pixels wide). Z is up."""
    direction, scale = VIEWS.get(scene_name, DEFAULT_VIEW)
    p = state.body_q.numpy()[:, :3]
    center = 0.5 * (p.min(axis=0) + p.max(axis=0))
    dist = max(2.5, scale * float(np.linalg.norm(p.max(axis=0) - p.min(axis=0))))
    pos = center + dist * np.array(direction)
    d = (center - pos) / np.linalg.norm(center - pos)
    viewer.set_camera(wp.vec3(*pos), float(np.degrees(np.arcsin(d[2]))), float(np.degrees(np.arctan2(d[1], d[0]))))


def save_screenshot(viewer, path):
    """Reads the rendered scene (without the UI) back to the CPU and writes a PNG.

    Same framebuffer as ViewerGL.get_frame, but read with glReadPixels instead of
    CUDA/GL interop, which fails when GL runs on the integrated GPU (see
    _keep_glx_off_the_compute_gpu).
    """
    renderer = viewer.renderer
    gl = renderer.gl
    w, h = renderer._screen_width, renderer._screen_height
    buf = (ctypes.c_ubyte * (w * h * 3))()
    gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, renderer._frame_fbo)
    gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1)
    gl.glReadPixels(0, 0, w, h, gl.GL_RGB, gl.GL_UNSIGNED_BYTE, buf)
    gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)
    img = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)[::-1]   # GL origin is bottom-left
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path)
    print(f"saved {path} ({w}x{h})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", choices=list(SCENES))
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--out", type=Path, default=Path("screenshots"))
    args = ap.parse_args()

    _keep_glx_off_the_compute_gpu()
    viewer = newton.viewer.ViewerGL(width=args.width, height=args.height)

    with wp.ScopedDevice("cuda:0"):
        sc = ExperimentScene(args.scene)
        model, engine = sc.model, sc.engine
        control = model.control()
        state, next_state = model.state(), model.state()

        def reset():
            nonlocal step
            sc.reset_controls(control)
            newton.eval_fk(model, model.joint_q, model.joint_qd, state)
            step = 0

        step = 0
        reset()
        viewer.set_model(model)
        viewer.set_reset_callback(reset)
        viewer._paused = True
        look_at_robot(viewer, state, args.scene)

        p_was_down = r_was_down = False
        print(f"{args.scene}: paused at step 0; space to run, p to save a screenshot")
        while viewer.is_running():
            if viewer.should_step():
                sc.apply_controls(control, step)
                state.clear_forces()
                engine.step(state, next_state, control, model.collide(state), sc.dt)
                state, next_state = next_state, state
                step += 1
                if step == sc.horizon:
                    print(f"step {sc.horizon}: end of the experiment's horizon; continuing (visualisation only)")

            viewer.begin_frame(step * sc.dt)
            viewer.log_state(state)
            viewer.end_frame()

            p_down, r_down = viewer.is_key_down("p"), viewer.is_key_down("r")
            if p_down and not p_was_down:
                save_screenshot(viewer, args.out / f"{args.scene}_step{step:03d}.png")
            if r_down and not r_was_down:
                reset()
            p_was_down, r_was_down = p_down, r_down


if __name__ == "__main__":
    main()
