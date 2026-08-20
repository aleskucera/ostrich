"""Where does a step go? Splits collide vs solve, and sweeps terrain resolution / dt / CUDA graph.

Throwaway measurement harness for sizing the ROS loop -- the node needs to know what real-time
factor is achievable before its timer rate means anything.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import warp as wp

from examples.helhest_junior.odin_sim import sim as sim_mod
from examples.helhest_junior.odin_sim import world as world_mod


def bench(world: str, dt: float, stride: int, graph: bool, n: int = 20) -> None:
    orig = world_mod.heightmap_to_mesh

    def strided(hm):
        if stride > 1:
            import copy

            sub = copy.copy(hm)
            sub.H = np.ascontiguousarray(hm.H[::stride, ::stride])
            sub.ny, sub.nx = sub.H.shape
            sub.cell = hm.cell * stride
            return orig(sub)
        return orig(hm)

    world_mod.heightmap_to_mesh = strided
    try:
        t0 = time.perf_counter()
        s = sim_mod.build_sim(world=world, dt=dt, use_cuda_graph=graph)
        wp.synchronize()
        build = time.perf_counter() - t0
        tris = s.model.shape_count
        s.set_wheel_command(np.array([5.0, 5.0, 5.0], np.float32))

        # A graph run must capture first; both paths get the same warm-up either way.
        chunk = 4 if graph else 1
        s.step_many(chunk)
        s.step_many(chunk)
        wp.synchronize()

        t0 = time.perf_counter()
        for _ in range(n):
            s.step_many(chunk)
        wp.synchronize()
        total = time.perf_counter() - t0
        per = total / (n * chunk)
        print(
            f"world={world:8s} dt={dt:.3f} stride={stride} graph={int(graph)} chunk={chunk} "
            f"shapes={tris:3d} build={build:5.1f}s | "
            f"step={per*1e3:7.1f} ms -> {dt/per:6.3f}x realtime"
        )
    finally:
        world_mod.heightmap_to_mesh = orig


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--world", default="pillars")
    p.add_argument("--dt", type=float, nargs="+", default=[0.005])
    p.add_argument("--stride", type=int, nargs="+", default=[1])
    p.add_argument("--graph", action="store_true")
    p.add_argument("--steps", type=int, default=20)
    a = p.parse_args()
    for dt in a.dt:
        for st in a.stride:
            bench(a.world, dt, st, a.graph, a.steps)


if __name__ == "__main__":
    main()
