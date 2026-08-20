from dataclasses import dataclass
from enum import Enum
import os as _os
import sys as _sys
from typing import Literal

import newton


class SyncMode(Enum):
    ALIGN_FPS_TO_DT = 1
    ALIGN_DT_TO_FPS = 2


@dataclass
class SimulationConfig:
    """Parameters defining the simulation's timeline and execution
    strategy.

    ``use_cuda_graph`` controls whether the inner physics step is
    captured into a CUDA graph at run time. It used to live on a
    separate ``ExecutionConfig`` alongside a ``headless_steps_per_segment``
    knob; both were collapsed here once measurement showed the
    per-segment unroll knob bought no measurable speed-up at this
    codebase's scale.
    """

    duration_seconds: float = 3.0
    target_timestep_seconds: float = 1e-3
    num_worlds: int = 1
    sync_mode: SyncMode = SyncMode.ALIGN_FPS_TO_DT
    use_cuda_graph: bool = True


@dataclass
class RenderingConfig:
    """Parameters for rendering the simulation to a USD file.

    ``real_time`` only affects the ``gl`` viewer: it paces the interactive
    loop so one rendered frame takes as long in wall-clock as it covers in
    sim time. Off, the loop runs as fast as the solver does, which for a
    faster-than-real-time solver means the window plays back sped up.
    """

    vis_type: Literal["gl", "usd", "null", None] = "gl"
    target_fps: int | None = 30
    usd_file: str | None = "sim.usd"
    usd_scaling: float | None = 100.0
    start_paused: bool = True
    real_time: bool = True
    world_offset_x: float = 20.0
    world_offset_y: float = 20.0

    def create_viewer(self, model: newton.Model, num_segments: int | None):
        """
        Factory method to create the appropriate viewer instance.
        """
        if self.vis_type == "usd":
            return newton.viewer.ViewerUSD(
                output_path=self.usd_file,
                fps=self.target_fps,
                up_axis="Z",
                num_frames=num_segments,
            )
        elif self.vis_type == "gl":
            _unpin_gl_from_nvidia()
            return newton.viewer.ViewerGL()
        elif self.vis_type == "null" or self.vis_type is None:
            return newton.viewer.ViewerNull(num_segments)
        else:
            raise ValueError(f"Unsupported rendering type: {self.vis_type}")


def _unpin_gl_from_nvidia() -> None:
    """Move OpenGL off the NVIDIA GPU before the GL context is created.

    When CUDA graph launches and OpenGL contend for the same GPU, the NVIDIA driver's scheduler
    can fail to invalidate an active compute QMD and kill the context:

        NVRM: Xid 13, Graphics Exception: SKEDCHECK22_INVALIDATE_ACTIVE_QMD failed

    The application only sees the wreckage one readback later -- "CUDA error 719: unspecified
    launch failure" raised inside `wp.capture_launch`, which reads like a physics divergence and
    is why this cost days to find. Measured on an RTX A500 laptop: any GL example dies within
    ~60 s, `examples/helhest/lidar_teleop.py` included; headless never faults.

    `__GLX_VENDOR_LIBRARY_NAME=nvidia` (standard NVIDIA-on-Hyprland boilerplate, inherited by
    every process in the session) is what forces GLX onto the dGPU. It is only a manual override:
    with it gone, libglvnd asks the GLX server which vendor to use and picks the integrated GPU
    here, or NVIDIA on a machine that has nothing else. Removing it is therefore safe everywhere,
    and it is read lazily at vendor-lookup time -- unsetting it now, before ViewerGL builds its
    window, is early enough.

    Nothing is lost: CUDA never goes through libglvnd and stays on the dGPU, and ViewerGL does
    not use GL/CUDA interop. Full write-up: docs/getting-started/nvidia-gl-xid.md.
    """
    if _os.environ.pop("__GLX_VENDOR_LIBRARY_NAME", "").lower() != "nvidia":
        return
    print(
        "  OpenGL was pinned to the NVIDIA GPU (__GLX_VENDOR_LIBRARY_NAME=nvidia); rendering on\n"
        "  the integrated GPU instead. GL sharing the GPU with CUDA graphs kills the run after\n"
        "  ~60 s with a misleading 'CUDA error 719' (really NVIDIA Xid 13).\n"
        "  See docs/getting-started/nvidia-gl-xid.md. CUDA is unaffected.",
        file=_sys.stderr,
    )
