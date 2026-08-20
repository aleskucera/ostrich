"""Minimal reproducer for the ViewerGL + CUDA-graph fault (CUDA 719). NOT FIXED.

Sim + ViewerGL + captured graph, driving, with no rclpy, no ROS, no point cloud and no contacts.
It still faults, which is the point: everything the ROS node adds has been bisected away and the
crash survives. `examples/helhest/lidar_teleop.py` does the same three things and does NOT fault,
even with elevation_node and rviz loaded, so the difference is somewhere in this loop rather than
in the environment.

    python3 -m examples.helhest_junior.odin_sim.viewer_bisect [seconds] [terrain_stride]

Ruled out by measurement, none of them the cause: the point cloud, log_contacts, varying array
length, CUDA-GL interop (disabled in this build), VRAM, the mempool release threshold, per-tick
device allocation, rclpy/Fast-DDS in the process, and terrain mesh size (stride 8 still faults).

What is left un-bisected is the loop structure itself: lidar_teleop drives ViewerGL through
ostrich's InteractiveSimulator.run(), which paces with time.sleep() and renders via _render_frame;
this drives it by hand. Porting the viewer path onto InteractiveSimulator is the next thing to try.
"""

import sys
import time

import numpy as np

from examples.helhest_junior.odin_sim.sim import build_sim

seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 90.0
stride = int(sys.argv[2]) if len(sys.argv) > 2 else 1
no_readback = len(sys.argv) > 3 and sys.argv[3] == "noread"
# 5th arg: minimum wall-clock seconds per iteration. InteractiveSimulator paces with time.sleep()
# and therefore leaves the GPU idle between frames; this loop otherwise runs flat out, and so does
# the ROS node (it targets 1.0x, achieves 0.77x, so it always overruns and never sleeps).
pace = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0

if stride > 1:
    # Coarsen the terrain so ViewerGL draws a small mesh instead of ~100k triangles. lidar_teleop
    # renders a handful of boxes and never faults; this isolates whether the heavy GL draw is what
    # collides with the graph replay.
    import copy

    from examples.helhest_junior.odin_sim import world as world_mod

    _orig = world_mod.heightmap_to_mesh

    def _coarse(hm):
        sub = copy.copy(hm)
        sub.H = hm.H[::stride, ::stride].copy()
        sub.ny, sub.nx = sub.H.shape
        sub.cell = hm.cell * stride
        return _orig(sub)

    world_mod.heightmap_to_mesh = _coarse

sim = build_sim(world="pillars", use_cuda_graph=True)
print(f"terrain stride={stride} -> {sim.model.shape_count} shapes", flush=True)
sim.enable_viewer()
print(f"viewer up, graphs={sim.use_cuda_graph}; running {seconds:.0f} s", flush=True)

sim.set_wheel_command(np.array([5.0, 1.0, 3.0], np.float32))  # drive AND turn, as in the failures
t0 = time.perf_counter()
last = t0
while time.perf_counter() - t0 < seconds and sim.viewer_running:
    iter_t0 = time.perf_counter()
    sim.step_many(1)
    if not no_readback:
        sim.read_state()  # 4 device->host copies per tick; InteractiveSimulator does none
    sim.render(sim.sim_time)
    if pace:
        time.sleep(max(0.0, pace - (time.perf_counter() - iter_t0)))
    now = time.perf_counter()
    if now - last >= 5.0:
        print(f"sim t={sim.sim_time:6.2f}s wall={now - t0:6.1f}s", flush=True)
        last = now
print(f"SURVIVED {time.perf_counter() - t0:.0f} s, sim t={sim.sim_time:.2f}", flush=True)
