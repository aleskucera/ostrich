"""Terrain for the Odin sim: a helhest_stack world heightmap as a Newton collision mesh.

The scenes come from helhest_stack (`helhest.worlds`) rather than being reinvented here, so a
run in this simulator is directly comparable to the stack's own eval numbers on the same world.
That package is import-light by design (numpy only, no Warp), so pulling it in costs nothing.

Its `Heightmap` convention is NOT the one in experiments/5_terrain_traversal/terrain.py: H is
[ny, nx] with values at CELL CENTRES over a min-corner origin (x0, y0), where terrain.py assumes
[nx, ny] at grid NODES over a centred extent. The difference is a transpose plus half a cell, and
it matters -- the planner rasterises its cost map from these same samples, so a sloppy conversion
would leave the sim's terrain and the planner's map describing different geometry.
"""

from __future__ import annotations

import sys

import newton
import numpy as np
import warp as wp

# helhest_stack is a sibling checkout, not a dependency of ostrich. Import it lazily with a
# pointed error rather than letting a bare ModuleNotFoundError surface three frames deep.
try:
    from helhest import worlds as stack_worlds
    from helhest.heightmap import Heightmap
    from helhest.worlds import Box
except ModuleNotFoundError as exc:  # pragma: no cover - environment wiring
    print(
        f"ERROR: cannot import helhest ({exc}). The Odin sim reuses helhest_stack's worlds;\n"
        "put its src on PYTHONPATH (odin_sim/odin_env.sh does this).",
        file=sys.stderr,
    )
    raise

WORLD_NAMES = tuple(stack_worlds.WORLDS)


def load_world(name: str) -> tuple[Heightmap, tuple[float, float, float], tuple[float, float]]:
    """`(heightmap, start (x, y, yaw), goal (x, y))` for one of helhest_stack's worlds."""
    if name not in stack_worlds.WORLDS:
        raise ValueError(f"unknown world {name!r}; have {', '.join(WORLD_NAMES)}")
    builder, start, goal = stack_worlds.WORLDS[name]
    return builder(), start, goal


def heightmap_to_mesh(hm: Heightmap, stride: int = 1) -> newton.Mesh:
    """Triangulate a Heightmap into a Newton collision mesh, vertices ON the cell centres.

    The mesh therefore interpolates exactly the samples `Heightmap.sample` reads, and stops half
    a cell short of the heightmap's nominal border -- honest, since there is no data out there.
    Winding is CCW seen from +z, so face normals point up.
    """
    H = hm.H[::stride, ::stride]
    cell = hm.cell * stride
    ny, nx = H.shape
    xs = hm.x0 + (np.arange(nx) + 0.5) * cell
    ys = hm.y0 + (np.arange(ny) + 0.5) * cell
    XX, YY = np.meshgrid(xs, ys)  # [ny, nx], matching H

    vertices = np.column_stack([XX.ravel(), YY.ravel(), H.ravel()]).astype(np.float32)

    # Two triangles per cell-centre quad. v(i, j) = i * nx + j.
    ii, jj = np.meshgrid(np.arange(ny - 1), np.arange(nx - 1), indexing="ij")
    ii, jj = ii.ravel(), jj.ravel()
    v00 = ii * nx + jj
    v01 = ii * nx + (jj + 1)
    v10 = (ii + 1) * nx + jj
    v11 = (ii + 1) * nx + (jj + 1)
    faces = np.column_stack([v00, v01, v11, v00, v11, v10]).reshape(-1, 3).astype(np.int32)

    return newton.Mesh(vertices, faces.flatten())


def obstacles(name: str) -> "tuple[Box, ...]":
    """The world's obstacles as solids, from helhest_stack."""
    return stack_worlds.OBSTACLES[name]


def perimeter(hm: Heightmap, height: float = 1.0, thickness: float = 0.2) -> "tuple[Box, ...]":
    """Four walls closing the arena at the heightmap's own extent.

    Why the sim needs them: off the heightfield the collider clamps to the edge
    value but the ray cast does not, so a robot that leaves the terrain keeps
    driving on phantom ground with an empty lidar -- measured at y = 121 m on a
    world that ends at y = 5, after which the map starves and localisation
    dead-reckons. The planner will happily route out there, because unobserved
    cells are traversable to it (`plan_obstacle_step_m` defaults to 0, and the
    `measured` mask is read only by that gate), and its chosen path endpoints
    were seen at y = -7. A wall makes that route infeasible.

    Deliberately NOT added to `helhest.worlds`: keeping them out of the shared
    builders means the planner has to SEE the boundary through the Odin sweeps
    like any other obstacle, and the privileged-state baselines
    (planner_eval.py, helhest_stack's demos/eval.py) stay comparable.

    Placed just OUTSIDE the extent, so the inner face sits exactly on it: ridge
    spawns at y = -4 on a world ending at y = -5 and the chassis already
    overhangs to -4.85, which a wall centred on the boundary would intersect.
    """
    x0, y0 = hm.x0, hm.y0
    x1, y1 = x0 + hm.nx * hm.cell, y0 + hm.ny * hm.cell
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    hx, hy = 0.5 * (x1 - x0), 0.5 * (y1 - y0)
    t = 0.5 * thickness
    return (
        Box(cx, y0 - t, hx + thickness, t, height),  # south
        Box(cx, y1 + t, hx + thickness, t, height),  # north
        Box(x0 - t, cy, t, hy + thickness, height),  # west
        Box(x1 + t, cy, t, hy + thickness, height),  # east
    )


def ground_only(hm: Heightmap, boxes: "tuple[Box, ...]") -> Heightmap:
    """`hm` with the obstacle cells flattened back to ground.

    The stack's builders stamp obstacles into the grid with `H[mask] = height`,
    so the ground beneath a wall is overwritten rather than added to. Clearing
    the mask to 0.0 therefore recovers the ground exactly for every world here:
    the five obstacle worlds start from `np.zeros_like(XX)` and only draw walls,
    and bumpy has no obstacles to clear.
    """
    if not boxes:
        return hm
    # Stamp onto this heightmap's own cell centres rather than rebuilding the
    # grid from reconstructed limits, which rounds to a different cell count.
    ny, nx = hm.H.shape
    xs = hm.x0 + (np.arange(nx) + 0.5) * hm.cell
    ys = hm.y0 + (np.arange(ny) + 0.5) * hm.cell
    mask = stack_worlds.stamp(boxes, *np.meshgrid(xs, ys))
    H = hm.H.copy()
    H[mask > 0.0] = 0.0
    return Heightmap(H, (hm.x0, hm.y0), hm.cell)


def add_obstacles(
    builder: newton.ModelBuilder,
    boxes: "tuple[Box, ...]",
    mu: float,
    visible: bool = True,
) -> None:
    """Add each obstacle as a static box rather than extruded heightmap cells.

    Why this exists: `heightmap_to_mesh` puts one vertex per cell centre, so a
    wall face -- a 0.06 m cell rising 1.0 m -- becomes a single quad with a 16:1
    aspect ratio. A wheel pressing on a pillar finds a handful of sliver
    triangles, giving few contact points and poorly conditioned normals, where
    the same face as a box produces a dense analytic manifold through the
    primitive narrow phase.

    It also removes those walls from the terrain mesh, which matters beyond
    contact quality: the Odin ray-cast tests every ray against every shape, and
    the terrain mesh costs a BVH descent per ray (see `add_terrain_heightfield`).
    Fewer triangles there is a direct saving.
    """
    for box in boxes:
        builder.add_shape_box(
            body=-1,
            xform=wp.transform(
                wp.vec3(box.cx, box.cy, 0.5 * box.h),
                wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), box.yaw),
            ),
            hx=box.hx,
            hy=box.hy,
            hz=0.5 * box.h,
            cfg=newton.ModelBuilder.ShapeConfig(
                density=0.0,
                has_shape_collision=True,
                mu=mu,
                is_visible=visible,
            ),
        )


def add_terrain(
    builder: newton.ModelBuilder,
    hm: Heightmap,
    mu: float,
    stride: int = 1,
    visible: bool = True,
) -> None:
    """Add the heightmap as a static (density 0) collision mesh.

    `mu` combines with the wheels' own friction, so it is not on its own the effective wheel-ground
    coefficient.

    ke/kd/kf are carried over from experiments/5_terrain_traversal but are INERT here: the Ostrich
    engine never reads shape material stiffness, it regularises contact with
    `EngineConfig.compliance.contact` instead (see constraints/contact_constraint.py, where the
    diagonal is `(dphi_dlambda_n + compliance) / dt^2`). They are kept only so the model behaves
    the same if it is ever handed to one of newton's own solvers. Tuning them here does nothing.
    """
    builder.add_shape_mesh(
        body=-1,
        mesh=heightmap_to_mesh(hm, stride),
        cfg=newton.ModelBuilder.ShapeConfig(
            density=0.0,
            has_shape_collision=True,
            mu=mu,
            ke=150.0,
            kd=150.0,
            kf=500.0,
            is_visible=visible,
        ),
    )


def add_terrain_heightfield(
    builder: newton.ModelBuilder, hm: Heightmap, mu: float, visible: bool = True
) -> None:
    """Add the heightmap as newton's native HFIELD collider instead of a triangle mesh.

    Why this exists: the Odin ray-cast tests every ray against every shape, and against a
    ~100k-triangle terrain MESH that means a BVH descent per ray. Doing that at 14.5 Hz while
    ViewerGL draws on the same GPU faults the CUDA context (CUDA 719). Time-to-crash scales with
    mesh size -- 7.6 s at full resolution, 46 s at a quarter -- and the fault needs the scan;
    hiding the terrain from the viewer changes nothing, so it is the traversal itself, not sharing.
    A heightfield is walked with 2D DDA over the cells rather than a BVH, which removes that cost.

    Contact quality is not a compromise: contact_probe.py measures HFIELD at or better than the
    mesh at every timestep (8.7 mm vs 18.5 mm peak-to-peak at dt=0.05).

    Geometry: newton lays a heightfield out with cols along x and rows along y
    (`dx = 2*hx/(ncol-1)`, `dy = 2*hy/(nrow-1)`), which is exactly this Heightmap's [ny, nx]
    layout, so the data goes across untransposed. The field is centred on its own origin, hence
    the xform to the heightmap's centre.
    """
    ny, nx = hm.H.shape
    z_min, z_max = float(hm.H.min()), float(hm.H.max())
    if z_max - z_min < 1e-6:
        z_max = z_min + 1.0  # a zero z-range is degenerate; flat data normalises to 0 anyway

    hfield = newton.Heightfield(
        data=np.ascontiguousarray(hm.H, np.float32),
        nrow=ny,
        ncol=nx,
        hx=(nx - 1) * hm.cell / 2.0,
        hy=(ny - 1) * hm.cell / 2.0,
        min_z=z_min,
        max_z=z_max,
    )
    builder.add_shape_heightfield(
        xform=wp.transform(
            wp.vec3(hm.x0 + nx * hm.cell / 2.0, hm.y0 + ny * hm.cell / 2.0, 0.0),
            wp.quat_identity(),
        ),
        heightfield=hfield,
        cfg=newton.ModelBuilder.ShapeConfig(
            density=0.0, has_shape_collision=True, mu=mu, is_visible=visible
        ),
    )
