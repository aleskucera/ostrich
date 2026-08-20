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
            _warn_if_gl_pinned_to_nvidia()
            return newton.viewer.ViewerGL()
        elif self.vis_type == "null" or self.vis_type is None:
            return newton.viewer.ViewerNull(num_segments)
        else:
            raise ValueError(f"Unsupported rendering type: {self.vis_type}")


def _warn_if_gl_pinned_to_nvidia() -> None:
    """Warn when OpenGL is pinned to the NVIDIA GPU, which crashes GL runs on this hardware.

    When CUDA graph launches and OpenGL contend for the same GPU, the NVIDIA driver's scheduler
    can fail to invalidate an active compute QMD and kill the context:

        NVRM: Xid 13, Graphics Exception: SKEDCHECK22_INVALIDATE_ACTIVE_QMD failed

    The application only sees the wreckage one readback later -- "CUDA error 719: unspecified
    launch failure" raised inside `wp.capture_launch`, which reads like a physics divergence and
    is why this cost days to find. Measured on an RTX A500 laptop: any GL example dies within
    ~60 s, `examples/helhest/lidar_teleop.py` included; headless never faults.

    `__GLX_VENDOR_LIBRARY_NAME=nvidia` (standard NVIDIA-on-Hyprland boilerplate) is what forces
    GLX onto the dGPU. Unsetting it renders on the integrated GPU and leaves the dGPU doing
    compute only -- CUDA is unaffected, since it never goes through libglvnd. Nothing is lost:
    ViewerGL does not need GL/CUDA interop.
    """
    if _os.environ.get("__GLX_VENDOR_LIBRARY_NAME", "").lower() != "nvidia":
        return
    print(
        "\n"
        "  WARNING: __GLX_VENDOR_LIBRARY_NAME=nvidia -- OpenGL is pinned to the NVIDIA GPU.\n"
        "  GL + CUDA graphs on one GPU trips the driver's scheduler (Xid 13,\n"
        "  SKEDCHECK22_INVALIDATE_ACTIVE_QMD) and kills the run after ~60 s with a\n"
        "  misleading 'CUDA error 719'. Launch GL examples with GL on the iGPU instead:\n"
        "\n"
        "      ostrich-gl uv run python examples/...\n"
        "\n"
        "  Check for recurrences with:  journalctl -k | grep SKEDCHECK22\n"
        "  Details:                    docs/getting-started/nvidia-gl-xid.md\n",
        file=_sys.stderr,
    )
