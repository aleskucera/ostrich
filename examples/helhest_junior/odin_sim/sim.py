"""Headless Helhest Junior on a helhest_stack world -- the dynamics half of the Odin sim.

Deliberately knows nothing about ROS: wheel velocities in, robot state out, one physics step per
`step()`. The ROS node drives it from a timer; the self-test drives it from a script.

Frames. The chassis body frame has its origin on the FRONT WHEEL AXIS (x forward, y left, z up),
so the ground sits `WHEEL_RADIUS` below it. `odin1_base_link` is the Odin device frame, mounted on
the chassis by `ODIN_MOUNT`; the stack treats the cloud as already expressed in it, so the sensor
TF is identity and everything this module reports for "odin" is in that frame.
"""

from __future__ import annotations

import os as _os

from dataclasses import dataclass
from typing import override

import newton
import numpy as np
import warp as wp
from ostrich import ComplianceConfig
from ostrich import ContactsConfig
from ostrich import EngineConfig
from ostrich import LinearSolverConfig
from ostrich import LoggingConfig
from ostrich import NewtonRaphsonConfig
from ostrich import OstrichEngineConfig
from ostrich import RenderingConfig
from ostrich import SimulationConfig
from ostrich import InteractiveSimulator
from ostrich.simulation import BaseSimulator

try:
    from examples.helhest_junior.common import create_helhest_junior_model
    from examples.helhest_junior.common import HelhestJuniorConfig
    from examples.helhest_junior.odin_sim import world as world_mod
except ImportError:  # running from inside the package directory
    from common import create_helhest_junior_model
    from common import HelhestJuniorConfig
    from odin_sim import world as world_mod

# Wheel joint DOF indices in the Junior model (0-5 are the free base joint).
DOF_LEFT, DOF_RIGHT, DOF_REAR = 6, 7, 8

# /cmd_joints and /joint_states name these joints; the Junior model already uses the same labels.
WHEEL_JOINT_NAMES = ("left_wheel_j", "right_wheel_j", "rear_wheel_j")

# Odin device pose in the chassis frame.
#   z: `footprint_robot_height: 0.45` in odin_elevation.params.yaml puts odin1_base_link 0.45 m
#      above the floor, and the chassis origin sits WHEEL_RADIUS (0.35) up -> 0.10 above it.
#   x: the front chassis box ends at +0.11, so the device rides on that front edge.
#   rotation: identity. The measured ray table is expressed in the device frame, and the driver
#      launch file records that the IMU axes already agree with odin1_base_link (mean accel
#      [-0.3, 0, +9.81] z-up, turning energy on gyro z).
# UNVERIFIED against the real mount TF -- see the module README before trusting absolute offsets.
ODIN_MOUNT_XYZ = (0.11, 0.0, 0.10)

GRAVITY = 9.81


@wp.kernel
def _apply_wheel_velocity_kernel(
    target_velocities: wp.array(dtype=wp.float32),
    joint_target_vel: wp.array(dtype=wp.float32),
    left_idx: int,
    right_idx: int,
    rear_idx: int,
):
    joint_target_vel[left_idx] = target_velocities[0]
    joint_target_vel[right_idx] = target_velocities[1]
    joint_target_vel[rear_idx] = target_velocities[2]


@dataclass
class OdinState:
    """One sample of everything the ROS node publishes, all in SI units.

    `odin_*` are the Odin device frame: position/orientation in world, twist expressed IN the
    device frame (which is what nav_msgs/Odometry wants for child_frame_id = odin1_base_link).
    """

    sim_time: float
    odin_pos: np.ndarray  # (3,) world
    odin_quat: np.ndarray  # (4,) xyzw, world
    odin_lin_vel: np.ndarray  # (3,) in device frame
    odin_ang_vel: np.ndarray  # (3,) in device frame == gyro
    gravity_body: np.ndarray  # (3,) specific force from gravity, device frame == accelerometer
    wheel_pos: np.ndarray  # (3,) rad, [left, right, rear]
    wheel_vel: np.ndarray  # (3,) rad/s, [left, right, rear]
    body_q: np.ndarray  # (body_count, 7) true world transforms, for the ground-truth view


class _OdinScene:
    """The Helhest Junior scene and its behaviour, independent of which loop drives it.

    Mixed into BaseSimulator for the headless node (its own loop, 1.00x realtime) and into
    InteractiveSimulator for the viewer, whose run() is the only structure measured stable with
    ViewerGL and CUDA graphs together -- see viewer_bisect2.py and the README.
    """

    def __init__(
        self,
        simulation_config: SimulationConfig,
        rendering_config: RenderingConfig,
        engine_config: EngineConfig,
        logging_config: LoggingConfig,
        *,
        world: str = "pillars",
        terrain_mu: float = 0.8,
        # Wheel friction, anisotropic by default. `friction_*` is LATERAL (along
        # the projected wheel spin axis) and `friction_long_*` is rolling. A
        # three-wheel skid-steer cannot rotate without sliding its wheels
        # sideways, so equal lateral and rolling grip makes the drive torque
        # fight the ground until it breaks loose -- stick-slip, which is what
        # reads as jitter when turning.
        #
        # Measured by turn_probe.py on an analytic ground plane, rms yaw
        # acceleration over a commanded spin-in-place:
        #
        #   isotropic 0.8/0.4   jerk 9.3   rate_std 0.365   drift 0.038
        #   isotropic 0.25/0.1  jerk 7.7   rate_std 0.422   drift 0.076
        #   aniso .25/.9        jerk 4.6   rate_std 0.329   drift 0.060
        #   aniso .5/.9         jerk 3.9   rate_std 0.175   drift 0.019  <- these
        #
        # Note lowering lateral mu ISOTROPICALLY is not the fix: it turns better
        # but rate_std and drift get worse, because the wheels give up rolling
        # traction too and the robot skates. And 0.5 beats 0.25 laterally, so
        # lower is not monotonically better.
        friction_left_right: float = 0.5,
        friction_rear: float = 0.2,
        # Longitudinal (rolling) friction. The wheel's mu above is LATERAL --
        # `mu` acts along the projected spin axis, `mu_perp` perpendicular to it
        # -- so leaving these None makes the wheels isotropic, which is the worst
        # case for a skid-steer: rotating in place requires the wheels to slide
        # sideways, and equal lateral grip makes the drive torque fight the
        # ground until it breaks loose. That stick-slip is what reads as jitter.
        friction_long_left_right: float | None = 0.9,
        friction_long_rear: float | None = 0.6,
        k_p: float = 250.0,
        rigid_gap: float = 0.01,
        terrain_stride: int = 1,
        terrain_kind: str = "mesh",
        solid_obstacles: bool = True,
        bounding_walls: bool = True,
    ):
        # build_model() runs inside BaseSimulator.__init__, so the scene parameters have to be in
        # place before we call up.
        self.world_name = world
        self.terrain_mu = terrain_mu
        self.friction_left_right = friction_left_right
        self.friction_rear = friction_rear
        self.friction_long_left_right = friction_long_left_right
        self.friction_long_rear = friction_long_rear
        self.k_p = k_p
        self.rigid_gap = rigid_gap
        self.terrain_stride = terrain_stride
        self.terrain_kind = terrain_kind
        self.solid_obstacles = solid_obstacles
        self.bounding_walls = bounding_walls
        self.heightmap = None
        self.start = (0.0, 0.0, 0.0)
        self.goal = (0.0, 0.0)

        super().__init__(simulation_config, rendering_config, engine_config, logging_config)

        dev = self.model.device
        if dev.is_cuda and wp.is_mempool_enabled(dev):
            # Stop the CUDA memory pool handing memory back to the OS. The pool releases on "the
            # next call to stream, event, or device synchronize" once it holds more than this
            # threshold, and the default is 0 -- so with anything allocating alongside us (the GL
            # viewer especially) a synchronize can return memory that a CAPTURED CUDA GRAPH still
            # holds baked pointers into. The next replay then dereferences freed memory and faults
            # the context with CUDA 719 "unspecified launch failure".
            #
            # That is exactly the crash that made the viewer unusable: warp verifies every
            # wp.launch and none of them ever reported an error, because the fault is inside
            # wp.capture_launch, which is not verified. It also explains why adding a per-frame
            # wp.synchronize() made it strike SOONER -- more synchronises, more releases.
            wp.set_mempool_release_threshold(dev, 1 << 30)  # hold up to 1 GiB
        self._wheel_cmd = wp.zeros(3, dtype=wp.float32, device=dev)
        # Persistent staging buffers. Every per-tick wp.array()/.numpy() would otherwise allocate
        # and free, and that allocator churn alongside a captured graph is the leading suspect for
        # the CUDA 719 the GL viewer provokes. `.numpy()` on a CPU-side warp array is a view, not
        # a copy, so reading through these costs nothing extra.
        self._cmd_host = wp.zeros(3, dtype=wp.float32, device="cpu")
        self._body_q_host = wp.zeros_like(self.current_state.body_q, device="cpu")
        self._body_qd_host = wp.zeros_like(self.current_state.body_qd, device="cpu")
        self._joint_q_host = wp.zeros_like(self.current_state.joint_q, device="cpu")
        self._joint_qd_host = wp.zeros_like(self.current_state.joint_qd, device="cpu")
        self._target_buffer = wp.zeros_like(self.model.joint_target_vel)
        self._body_com = self.model.body_com.numpy()[0]
        self._mount = np.asarray(ODIN_MOUNT_XYZ, dtype=np.float64)
        self._graph = None
        self._graph_steps = 0
        self._steps = 0

    @override
    def build_model(self) -> newton.Model:
        # rigid_gap is the contact-GENERATION margin, and against a ~100k-triangle terrain mesh it
        # is the difference between a stable sim and one that explodes. The 0.2 used by
        # experiments/5_terrain_traversal (a 12k-triangle mesh) makes each wheel here generate
        # contacts against far more triangles than contacts.max_per_world can hold; the surplus is
        # dropped, the wheel penetrates, and driving into a pillar TUNNELS THROUGH it and then
        # diverges. Measured driving into the pillars world's 0.9 m block at 1.75 m/s:
        #   dt 0.05 gap 0.05  -> exploded (z = -2.4 m)
        #   dt 0.05 gap 0.01  -> stopped by the pillar, stable   <- the default
        #   dt 0.05 gap 0.005 -> stable
        #   dt 0.02 gap 0.2   -> exploded (passed THROUGH the pillar, z = -1.6 m)
        #   dt 0.02 gap 0.01  -> stable
        #   dt 0.01 gap 0.2 / 0.01, dt 0.005 gap 0.2 -> stable
        # So the gap decides it, not the timestep: a small gap is stable even at dt = 0.05.
        self.builder.rigid_gap = self.rigid_gap

        self.heightmap, self.start, self.goal = world_mod.load_world(self.world_name)
        sx, sy, syaw = self.start
        # Drop the wheels onto the terrain with a small clearance; the first steps settle the rest.
        spawn_z = float(self.heightmap.sample(sx, sy)) + HelhestJuniorConfig.WHEEL_RADIUS + 0.02

        create_helhest_junior_model(
            self.builder,
            xform=wp.transform(
                wp.vec3(sx, sy, spawn_z),
                wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), syaw),
            ),
            control_mode="velocity",
            k_p=self.k_p,
            k_d=0.0,
            friction_left_right=self.friction_left_right,
            friction_rear=self.friction_rear,
            friction_long_left_right=self.friction_long_left_right,
            friction_long_rear=self.friction_long_rear,
        )
        # Obstacles go in as solid boxes and are cleared from the terrain, rather
        # than being extruded out of it. A rasterised wall triangulates into one
        # 16:1 sliver quad per cell, which gives a wheel few, badly conditioned
        # contacts; a box face gives a dense analytic manifold. It also takes
        # those walls out of the ray-cast BVH. `solid_obstacles=False` restores
        # the old all-in-the-heightmap behaviour for comparison.
        boxes = world_mod.obstacles(self.world_name) if self.solid_obstacles else ()
        terrain_hm = world_mod.ground_only(self.heightmap, boxes)

        if self.terrain_kind == "hfield":
            world_mod.add_terrain_heightfield(self.builder, terrain_hm, self.terrain_mu)
        else:
            world_mod.add_terrain(
                self.builder, terrain_hm, self.terrain_mu, self.terrain_stride
            )
        world_mod.add_obstacles(self.builder, boxes, self.terrain_mu)

        # Close the arena. Without it the robot leaves the heightfield and keeps
        # driving on clamped-edge phantom ground with an empty lidar; the planner
        # routes out there because unobserved cells are traversable to it. These
        # are sim-only, so the planner must SEE the boundary in its own map.
        if self.bounding_walls:
            world_mod.add_obstacles(
                self.builder, world_mod.perimeter(self.heightmap), self.terrain_mu
            )

        return self.builder.finalize_replicated(num_worlds=1)

    @override
    def init_state_fn(
        self,
        current_state: newton.State,
        next_state: newton.State,
        contacts: newton.Contacts,
        dt: float,
    ):
        # Matches examples/helhest_junior/control.py -- the tuned warm start for this robot.
        self.solver.integrate_bodies(self.model, current_state, next_state, dt)

    @override
    def control_policy(self, current_state: newton.State):
        wp.launch(
            kernel=_apply_wheel_velocity_kernel,
            dim=1,
            inputs=[self._wheel_cmd, self._target_buffer, DOF_LEFT, DOF_RIGHT, DOF_REAR],
            device=self.model.device,
        )
        wp.copy(self.control.joint_target_vel, self._target_buffer)

    def set_wheel_command(self, cmd: np.ndarray) -> None:
        """Set target wheel velocities [left, right, rear] in rad/s, all-positive = forward.

        Copies through a PERSISTENT host staging array. `wp.array(..., device=cuda)` would allocate
        and free device memory on every call, i.e. 50x a second for the lifetime of the run, and
        that churn is exactly what can pull memory out from under a captured CUDA graph.
        """
        self._cmd_host.assign(np.asarray(cmd, np.float32).reshape(3))
        wp.copy(self._wheel_cmd, self._cmd_host)

    def enable_viewer(self) -> None:
        """Open ostrich's GL window on this model -- the physical-reality view.

        Complements RViz rather than duplicating it: RViz draws what the pipeline BELIEVES, in its
        own drifted frame, while this draws where the robot and the terrain actually are, plus the
        contact points. Because the node publishes /clock, pausing this window (SPACE) freezes sim
        time and therefore the whole downstream pipeline coherently -- you can orbit around a
        stopped instant with the perception state still consistent.
        """
        import newton

        self.viewer = newton.viewer.ViewerGL()
        self.viewer.set_model(self.model)
        # The viewer's point buffers live on OdinSensor, allocated once at full ray count.

    def render(self, sim_time: float) -> None:
        """Draw one frame: the robot and the terrain. Deliberately nothing else.

        No ray cloud -- RViz draws `/odin1/cloud_raw` far better, and pushing 48k points per frame
        through ViewerGL's CUDA-GL interop upload is what made this window both slow and fragile.
        What is left is a handful of body transforms, which costs almost nothing.

        No log_contacts either: reading any Contacts buffer faults the CUDA context in warp 1.13
        once the step is replayed from a graph, because the Python that rebinds `contacts` runs
        only during capture and the handle left behind is stale. State arrays are safe --
        `current_state` is a stable object.
        """
        if self.viewer is None:
            return
        self.viewer.begin_frame(sim_time)
        self.viewer.log_state(self.current_state)
        self.viewer.end_frame()
        # Mirrors InteractiveSimulator._render_frame, which synchronises right after rendering:
        # the GL upload goes through a CUDA-GL interop mapping, and launching the next step
        # straight afterwards leaves that mapping racing the solver.
        wp.synchronize()

    @property
    def viewer_running(self) -> bool:
        return self.viewer is None or self.viewer.is_running()

    @property
    def viewer_paused(self) -> bool:
        return self.viewer is not None and self.viewer.is_paused()

    @property
    def sim_time(self) -> float:
        """Seconds of physics actually executed.

        Tracked here rather than read off `self.clock` because a CUDA-graph CAPTURE runs the
        step's Python (advancing that clock) without executing any of its GPU work -- so the
        clock over-counts by exactly one tick per capture. This counter only moves in the public
        step methods, which know what really ran.
        """
        return self._steps * self.clock.dt

    def step(self) -> None:
        self._single_physics_step(self._steps)
        self._steps += 1

    def step_many(self, n: int) -> None:
        """Advance `n` physics steps, replaying a captured CUDA graph when one is available.

        This solver is launch-overhead bound at Helhest's scale -- a handful of bodies spread over
        16 Newton x 26 PCR iterations of small kernels -- so capturing a whole tick is the single
        biggest real-time win available. The wheel command survives a replay because it lives in a
        device array the kernel re-reads each launch; only HOST-side work inside the step is
        frozen, which is what `sim_time` above accounts for.
        """
        if not self.use_cuda_graph:
            for _ in range(n):
                self.step()
            return

        if self._graph is None or self._graph_steps != n:
            for _ in range(n):  # warm up, so every kernel is loaded before the capture
                self.step()
            with wp.ScopedCapture() as capture:
                for i in range(n):
                    self._single_physics_step(i)
            self._graph = capture.graph
            self._graph_steps = n
            return  # capture executed nothing; the warm-up above is this call's n steps

        wp.capture_launch(self._graph)
        self._steps += n

    def set_wheel_friction(
        self,
        lateral_lr: float | None = None,
        lateral_rear: float | None = None,
        longitudinal_lr: float | None = None,
        longitudinal_rear: float | None = None,
    ) -> dict:
        """Retune wheel friction on a running sim, CUDA graphs included.

        Writes IN PLACE into the arrays the friction kernel reads, so a captured
        graph picks the change up on the next step: it replays the same kernels
        against the same pointers, and those kernels re-read mu/mu_perp every
        launch. Reassigning the arrays instead would leave the graph pointing at
        the old buffers and change nothing, silently.

        The arrays live on OstrichModel, not on newton's Model. OstrichModel
        broadcasts newton's flat shape arrays into (worlds, shapes) -- and when
        the scene has global shapes, which it does here (terrain and obstacles
        are body=-1), that broadcast is a numpy COPY. Writing newton's array
        would be a no-op.

        `lateral_*` is mu along the projected wheel spin axis, `longitudinal_*`
        is mu_perp across it; -1 restores the "same as lateral" sentinel.
        """
        om = self.solver.ostrich_model
        mu = om.shape_material_mu.numpy()
        mu_perp = om.shape_mu_perp.numpy()
        body = om.shape_body.numpy()
        axis = om.shape_friction_axis_local.numpy()

        # A wheel body carries two shapes: a visual mesh and the collision
        # cylinder. Only the cylinder is given a friction axis at build time, and
        # that same non-zero test is what the friction kernel uses to select the
        # anisotropic path -- so it identifies the collider exactly, without
        # reaching into newton's shape flags or mapping its flat indexing onto
        # OstrichModel's (worlds, shapes) layout.
        is_collider = (axis * axis).sum(axis=-1) > 1e-12

        bodies = sorted({int(b) for b in body.reshape(-1) if int(b) >= 0})
        if len(bodies) < 4:
            raise RuntimeError(f"expected chassis + 3 wheels, found bodies {bodies}")
        names = {bodies[1]: "left", bodies[2]: "right", bodies[3]: "rear"}
        values = {
            bodies[1]: (lateral_lr, longitudinal_lr),
            bodies[2]: (lateral_lr, longitudinal_lr),
            bodies[3]: (lateral_rear, longitudinal_rear),
        }

        for b, (lat, lon) in values.items():
            sel = (body == b) & is_collider
            if not sel.any():
                raise RuntimeError(f"no collision shape found for wheel body {b}")
            if lat is not None:
                mu[sel] = lat
            if lon is not None:
                mu_perp[sel] = lon

        wp.copy(om.shape_material_mu, wp.array(mu, dtype=wp.float32, ndim=mu.ndim))
        wp.copy(om.shape_mu_perp, wp.array(mu_perp, dtype=wp.float32, ndim=mu_perp.ndim))

        out = {}
        for b, name in names.items():
            sel = (body == b) & is_collider
            lat = float(mu[sel][0])
            lon = float(mu_perp[sel][0])
            out[name] = {
                "lateral": lat,
                "longitudinal": lat if lon < 0 else lon,
                "isotropic": lon < 0,
                "shapes": int(sel.sum()),
            }
        return out

    def read_state(self) -> OdinState:
        """Snapshot the chassis + wheels, resolved into the Odin device frame."""
        # Into the persistent host buffers rather than `.numpy()`, which clones a fresh array per
        # call (four allocations per tick, 50 times a second).
        wp.copy(self._body_q_host, self.current_state.body_q)
        wp.copy(self._body_qd_host, self.current_state.body_qd)
        wp.copy(self._joint_q_host, self.current_state.joint_q)
        wp.copy(self._joint_qd_host, self.current_state.joint_qd)
        body_q_all = self._body_q_host.numpy()
        body_q = body_q_all[0]
        body_qd = self._body_qd_host.numpy()[0]
        joint_q = self._joint_q_host.numpy()
        joint_qd = self._joint_qd_host.numpy()

        pos_w = body_q[:3].astype(np.float64)
        quat_w = body_q[3:7].astype(np.float64)  # xyzw
        rot = quat_to_mat(quat_w)

        # body_qd is [linear at the CoM, angular], both in world (newton State docs).
        v_com_w = body_qd[:3].astype(np.float64)
        omega_w = body_qd[3:6].astype(np.float64)
        # CoM -> body origin, mirroring newton's own articulation.py:32.
        v_origin_w = v_com_w - np.cross(omega_w, rot @ self._body_com)
        # Body origin -> Odin mount.
        v_odin_w = v_origin_w + np.cross(omega_w, rot @ self._mount)

        # The mount carries no rotation, so the device frame's axes are the chassis'.
        odin_pos = pos_w + rot @ self._mount
        lin_body = rot.T @ v_odin_w
        ang_body = rot.T @ omega_w
        gravity_body = rot.T @ np.array([0.0, 0.0, GRAVITY])

        if not (np.isfinite(pos_w).all() and np.isfinite(quat_w).all()):
            # A diverged contact solve puts inf/NaN in the pose, and the very next thing that
            # happens is the sensor ray-casting a mesh BVH from a NaN origin -- which faults the
            # CUDA context ("unspecified launch failure") and takes the process down somewhere
            # unrelated. Fail here instead, where the cause is still legible.
            raise RuntimeError(
                f"simulation diverged at t={self.sim_time:.2f}s: chassis pose {pos_w} {quat_w}. "
                "Usually a contact blow-up -- try a smaller dt."
            )

        wheels = [DOF_LEFT, DOF_RIGHT, DOF_REAR]
        return OdinState(
            sim_time=self.sim_time,
            odin_pos=odin_pos,
            odin_quat=quat_w,
            odin_lin_vel=lin_body,
            odin_ang_vel=ang_body,
            gravity_body=gravity_body,
            wheel_pos=joint_q[wheels].astype(np.float64),
            wheel_vel=joint_qd[wheels].astype(np.float64),
            body_q=body_q_all,
        )


class OdinSim(_OdinScene, BaseSimulator):
    """Headless variant: the ROS node drives it from its own loop at 1.00x realtime."""


class OdinViewerSim(_OdinScene, InteractiveSimulator):
    """Viewer variant: ostrich's own run() owns the loop.

    ViewerGL plus CUDA graphs faults the context (CUDA 719) from a hand-written loop -- reproduced
    with ROS, without ROS, with and without the cloud, the scan, contacts, per-tick allocation and
    a self-tuned idle margin. It does NOT fault under InteractiveSimulator.run(), which is what
    examples/helhest/lidar_teleop.py uses (verified stepping, 643 segments clean, alongside
    elevation_node and rviz). So the viewer path adopts that loop rather than fighting it.

    `on_segment` is called once per stepped segment, which is where the node does its ROS work.
    """

    on_segment = None

    @override
    def _run_simulation_segment(self, segment_num: int):
        super()._run_simulation_segment(segment_num)
        # This loop steps through InteractiveSimulator, not through step()/step_many(), so the
        # step counter behind `sim_time` has to be advanced here. Without it sim time stays at
        # zero: /clock republishes a frozen stamp and the cloud, which is scheduled on sim time,
        # is emitted exactly once.
        self._steps += self.steps_per_segment

    @override
    def _render(self, segment_num: int):
        # The ROS work (readback, publish, ray-cast) happens HERE, not straight after
        # _run_simulation_segment, because that is exactly where lidar_teleop.py issues its scan:
        # after the segment, inside the render pass that ends with wp.synchronize(). Hooking in
        # right after wp.capture_launch instead put a device->host readback and a ray-cast kernel
        # between the graph launch and the frame, which lidar_teleop never does.
        if self.on_segment is not None:
            self.on_segment()
        super()._render(segment_num)



def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """xyzw quaternion -> 3x3 rotation matrix."""
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def default_engine_config() -> OstrichEngineConfig:
    """The engine settings the Helhest demos run with.

    Mirrors examples/conf/engine/ostrich.yaml, which stays the source of truth -- reproduced here
    rather than loaded through Hydra because Hydra's CLI would fight rclpy's `--ros-args`. The
    dataclass defaults are NOT equivalent (contact compliance 1e-4 vs 1e-10, 128 vs 256 contacts,
    a looser NR tolerance), so constructing a bare OstrichEngineConfig would quietly simulate a
    softer, coarser robot than every other example in this repo.
    """
    return OstrichEngineConfig(
        # w_relaxation 0.5: under-relax the friction weight w across NR
        # iterations. The corrected Coulomb cone makes the Picard iteration on w
        # contract slowly near the boundary; relaxing restores it (spin residual
        # 0.28 -> 0.11, cone p90 5 -> 1.6, yaw jitter 0.67 -> 0.35 at nr 16).
        # 1.0 reproduces the unrelaxed behaviour bit-exactly.
        nr=NewtonRaphsonConfig(max_iters=16, backtrack_min_iter=4, atol=1e-5, w_relaxation=0.5),
        linear=LinearSolverConfig(max_iters=26, tol=1e-3, atol=1e-3, regularization=1e-6),
        # contact 1e-6, not 1e-10. The contact diagonal goes as
        # (dphi_dlambda + compliance) / dt^2, so at 1e-10 the constraint is stiff
        # enough that the solver chatters -- and the giveaway is that the two
        # things which normally help make it WORSE: halving dt quadruples the
        # stiffness, and more Newton iterations just converge harder onto the
        # chattering solution.
        #
        # turn_probe.py, rms yaw acceleration over a commanded spin-in-place on
        # an analytic ground plane:
        #
        #   contact 1e-10   jerk 11.4   rate_std 0.392   drift 0.087
        #   contact 1e-8    jerk  9.4   rate_std 0.387   drift 0.057
        #   contact 1e-6    jerk  1.2   rate_std 0.033   drift 0.014
        #   dt 0.01 @1e-10  jerk 28.5   (smaller dt is worse, as above)
        #   nr 32 @1e-10    jerk 20.5   (more iterations is worse, as above)
        #
        # Softer contact means deeper penetration, so check the other side of the
        # trade. contact_probe.py, driving straight at 1.75 m/s:
        #
        #   plane 1e-10 -> 1e-6   sink   0.00 mm   z p-p 0.00 -> 0.00 mm
        #   mesh  1e-10 -> 1e-6   sink   0.12 mm   z p-p 2.30 -> 4.31 mm
        #
        # 0.12 mm of extra sink on a 350 mm wheel is nothing. The honest cost is
        # the other column: on the triangulated heightmap the straight-line bounce
        # roughly doubles, because a softer contact rides further into each
        # triangle edge. It is still 4 mm, against a 35x improvement in turning,
        # so the trade is worth taking -- but it is a trade, not a free win.
        compliance=ComplianceConfig(joint=6e-10, contact=1e-6, friction=1e-8),
        contacts=ContactsConfig(
            max_per_world=256,
            # fps, not cluster: cluster reshuffles which support points survive
            # on flat mesh patches, which showed as 4-7 deg of chassis roll and
            # 73% of steps with an unloaded wheel (vs 0.8 deg / 48% for fps).
            reduction={"policy": "fps", "max_per_pair": 8},
        ),
    )


def build_sim(
    *,
    world: str = "pillars",
    dt: float = 0.02,
    duration_seconds: float = 3600.0,
    terrain_mu: float = 0.8,
    rigid_gap: float = 0.01,
    terrain_stride: int = 1,
    terrain_kind: str = "mesh",
    solid_obstacles: bool = True,
    bounding_walls: bool = True,
    friction_left_right: float = 0.5,
    friction_rear: float = 0.2,
    friction_long_left_right: float | None = 0.9,
    friction_long_rear: float | None = 0.6,
    use_cuda_graph: bool = True,
    engine_config: EngineConfig | None = None,
    viewer: bool = False,
) -> OdinSim | OdinViewerSim:
    """An OdinSim with configs suitable for open-ended real-time running.

    `duration_seconds` only sizes the engine's log preallocation -- the node steps for as long as
    it likes.
    """
    cls = OdinViewerSim if viewer else OdinSim
    return cls(
        SimulationConfig(
            duration_seconds=duration_seconds,
            target_timestep_seconds=dt,
            num_worlds=1,
            use_cuda_graph=use_cuda_graph,
        ),
        # start_paused defaults to True; the node drives itself, so it must start running.
        RenderingConfig(vis_type="gl", target_fps=30, real_time=True, start_paused=False)
        if viewer
        else RenderingConfig(vis_type="null"),
        engine_config or default_engine_config(),
        LoggingConfig(),
        world=world,
        terrain_mu=terrain_mu,
        rigid_gap=rigid_gap,
        terrain_stride=terrain_stride,
        terrain_kind=terrain_kind,
        solid_obstacles=solid_obstacles,
        bounding_walls=bounding_walls,
        friction_left_right=friction_left_right,
        friction_rear=friction_rear,
        friction_long_left_right=friction_long_left_right,
        friction_long_rear=friction_long_rear,
    )


def _selftest(world: str, dt: float, seconds: float) -> None:
    """Drive straight, then differentially, and assert the robot does what was commanded."""
    import time

    sim = build_sim(world=world, dt=dt)
    hm = sim.heightmap
    print(
        f"world={world} grid={hm.H.shape} cell={hm.cell} "
        f"x0={hm.x0:.2f} y0={hm.y0:.2f} start={sim.start} goal={sim.goal}"
    )

    chunk = 5  # graph-captured tick; a graph the length of the whole leg would be absurd

    def drive(cmd, duration, label):
        sim.set_wheel_command(np.array(cmd, np.float32))
        n = max(1, int(duration / dt) // chunk) * chunk
        t0 = time.perf_counter()
        for _ in range(n // chunk):
            sim.step_many(chunk)
        wp.synchronize()
        wall = time.perf_counter() - t0
        s = sim.read_state()
        yaw = np.arctan2(
            2 * (s.odin_quat[3] * s.odin_quat[2] + s.odin_quat[0] * s.odin_quat[1]),
            1 - 2 * (s.odin_quat[1] ** 2 + s.odin_quat[2] ** 2),
        )
        print(
            f"{label:9s} cmd={cmd} pos=({s.odin_pos[0]:+6.2f},{s.odin_pos[1]:+6.2f},"
            f"{s.odin_pos[2]:+5.2f}) yaw={np.degrees(yaw):+7.1f}deg "
            f"v={s.odin_lin_vel[0]:+5.2f} gyro_z={s.odin_ang_vel[2]:+5.2f} "
            f"| {n} steps in {wall:.2f}s = {n * dt / wall:.2f}x realtime"
        )
        return s, yaw

    settle, _ = drive([0.0, 0.0, 0.0], 0.5, "settle")
    z_settled = settle.odin_pos[2]
    ground = float(hm.sample(sim.start[0], sim.start[1]))
    assert abs(z_settled - ground - ODIN_MOUNT_XYZ[2] - HelhestJuniorConfig.WHEEL_RADIUS) < 0.15, (
        f"robot did not settle onto the terrain: odin z={z_settled:.3f}, ground={ground:.3f}"
    )

    x0 = settle.odin_pos[0]
    fwd, yaw_fwd = drive([5.0, 5.0, 5.0], seconds, "forward")
    assert fwd.odin_pos[0] - x0 > 0.5, (
        f"all-positive /cmd_joints must drive FORWARD (+x); moved {fwd.odin_pos[0] - x0:+.3f} m"
    )
    assert abs(np.degrees(yaw_fwd)) < 25.0, f"straight command veered {np.degrees(yaw_fwd):+.1f} deg"

    turn, yaw_turn = drive([5.0, 1.0, 3.0], seconds, "turn")
    d_yaw = np.degrees(yaw_turn - yaw_fwd)
    assert d_yaw < -5.0, f"left>right must yaw clockwise (negative); got {d_yaw:+.1f} deg"
    print(f"sim selftest OK (turn yaw {d_yaw:+.1f} deg)")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", default="pillars", choices=world_mod.WORLD_NAMES)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--seconds", type=float, default=2.0)
    args = parser.parse_args()
    _selftest(args.world, args.dt, args.seconds)


if __name__ == "__main__":
    main()
