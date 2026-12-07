"""Simplified TAROS 6x6 UGV (VOP CZ): rigid chassis, six driven and steered wheels.

Each wheel hangs on the chassis through a steering knuckle: chassis -> knuckle -> wheel.
The real vehicle also has a coil-over on each wheel, which is not modelled.

Parameter sources, marked on each value below:
  [V4]  TAROS V4 6x6 table, https://vop.cz/media/p42nxe1x/vop-taros-catalogue-en.pdf
  [V2]  TAROS V2 6x6 data (older generation; not published for V4),
        https://www.linkedin.com/pulse/taros-v2-in-depth-look-inside-david-del-fresno-torrecillas
  [EST] our estimate, no published value found
"""

import pathlib

import newton
import numpy as np
import openmesh
import warp as wp
from ostrich import JointMode

ASSETS_DIR = pathlib.Path(__file__).parent.parent.joinpath("assets")


class Taros6Config:
    """Body frame: x forward, y left, z up; origin at hub height below the hull center."""

    # Overall vehicle
    LENGTH = 2.90  # [V4]
    WIDTH = 1.77  # [V4]
    HEIGHT = 1.05  # [V4] ground to deck, no superstructure
    TOTAL_MASS = 1500.0  # [V4] operating weight, no payload (max payload 1000 kg)

    # Wheels
    WHEEL_RADIUS = 0.365  # [EST] scaled from a V4 catalogue photo (diameter 0.72-0.75 m)
    WHEEL_WIDTH = 0.235  # [EST] a 235/75R15 tyre matches the estimated diameter
    WHEEL_MASS = 30.0  # [EST] tyre, steel rim and hub
    AXLE_SPACING = 0.80  # [V2]
    TRACK = 1.41  # [V2]

    # Steering. All axles steer [V2].
    MAX_STEER_ANGLE = np.deg2rad(50.0)  # [EST] spinning in place needs 48.6 deg
    KNUCKLE_MASS = 15.0  # [EST]
    KNUCKLE_INERTIA = 0.15  # [EST] isotropic
    STEER_KE = 5.0e5  # [EST] stiff position servo [N m/rad]

    # Hull: full-size upper box above the wheels, narrow lower box between them.
    # The lower box is shortened to keep the approach/departure angle > 55 deg [V4].
    GROUND_CLEARANCE = 0.30  # [EST] from photos
    LOWER_HULL_LENGTH = 2.30  # [EST]
    LOWER_HULL_WIDTH = 0.70  # [EST] fits between the tyres at full steering angle
    HULL_SPLIT_Z = 0.40  # [EST] just above the tyres

    HULL_TOP_Z = HEIGHT - WHEEL_RADIUS
    HULL_BOTTOM_Z = GROUND_CLEARANCE - WHEEL_RADIUS

    # Chassis mass properties: uniform box spanning the whole hull [EST]
    CHASSIS_MASS = TOTAL_MASS - 6 * (WHEEL_MASS + KNUCKLE_MASS)
    CHASSIS_COM = wp.vec3(0.0, 0.0, 0.5 * (HULL_TOP_Z + HULL_BOTTOM_Z))

    # Order of the wheels. DOFs: 6 for the base, then (steer, drive) for each wheel.
    WHEEL_POSITIONS = {
        "front_left": wp.vec3(AXLE_SPACING, TRACK / 2, 0.0),
        "front_right": wp.vec3(AXLE_SPACING, -TRACK / 2, 0.0),
        "middle_left": wp.vec3(0.0, TRACK / 2, 0.0),
        "middle_right": wp.vec3(0.0, -TRACK / 2, 0.0),
        "rear_left": wp.vec3(-AXLE_SPACING, TRACK / 2, 0.0),
        "rear_right": wp.vec3(-AXLE_SPACING, -TRACK / 2, 0.0),
    }


def wheel_commands(vx: float, vy: float, yaw_rate: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Steering angles [rad] and drive speeds [rad/s] that make every wheel roll without slip.

    Args:
        vx: Forward velocity of the body frame origin [m/s].
        vy: Leftward velocity of the body frame origin [m/s].
        yaw_rate: Counter-clockwise yaw rate [rad/s].

    Returns:
        Angles and speeds, in the order of ``Taros6Config.WHEEL_POSITIONS``.
    """
    positions = np.array([[p[0], p[1]] for p in Taros6Config.WHEEL_POSITIONS.values()])
    wheel_vx = vx - yaw_rate * positions[:, 1]
    wheel_vy = vy + yaw_rate * positions[:, 0]

    # A wheel moving backward spins in reverse instead of steering past 90 deg
    direction = np.where(wheel_vx < 0.0, -1.0, 1.0)
    angles = np.arctan2(direction * wheel_vy, direction * wheel_vx)
    if np.abs(angles).max() > Taros6Config.MAX_STEER_ANGLE:
        raise ValueError(
            f"vx={vx}, vy={vy}, yaw_rate={yaw_rate} needs a steering angle of "
            f"{np.rad2deg(np.abs(angles).max()):.1f} deg"
        )
    return angles, direction * np.hypot(wheel_vx, wheel_vy) / Taros6Config.WHEEL_RADIUS


def _chassis_inertia() -> wp.mat33:
    """Solid box about its center."""
    c = Taros6Config
    lx, ly, lz = c.LENGTH, c.WIDTH, c.HULL_TOP_Z - c.HULL_BOTTOM_Z
    k = c.CHASSIS_MASS / 12.0
    return wp.diag(wp.vec3(k * (ly**2 + lz**2), k * (lx**2 + lz**2), k * (lx**2 + ly**2)))


def _wheel_inertia() -> wp.mat33:
    """Solid cylinder about its center, spin axis along y."""
    m, r, w = Taros6Config.WHEEL_MASS, Taros6Config.WHEEL_RADIUS, Taros6Config.WHEEL_WIDTH
    radial = m / 12.0 * (3.0 * r**2 + w**2)
    return wp.diag(wp.vec3(radial, 0.5 * m * r**2, radial))


def _load_wheel_mesh() -> newton.Mesh:
    """Loads the TAROS-4 wheel mesh (axle along x), scaled to the collision cylinder."""
    mesh = openmesh.read_trimesh(str(ASSETS_DIR.joinpath("taros-4/offroad_wheel.obj")))
    points = np.array(mesh.points())
    diameter = 2.0 * Taros6Config.WHEEL_RADIUS
    target_size = np.array([Taros6Config.WHEEL_WIDTH, diameter, diameter])
    points *= target_size / np.ptp(points, axis=0)
    indices = np.array(mesh.face_vertex_indices(), dtype=np.int32).flatten()
    return newton.Mesh(points, indices)


def _add_hull_box(
    builder: newton.ModelBuilder,
    chassis: int,
    length: float,
    width: float,
    z_min: float,
    z_max: float,
    is_visible: bool,
):
    builder.add_shape_box(
        body=chassis,
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.5 * (z_min + z_max)), wp.quat_identity()),
        hx=length / 2.0,
        hy=width / 2.0,
        hz=(z_max - z_min) / 2.0,
        cfg=newton.ModelBuilder.ShapeConfig(
            density=0.0,
            is_visible=is_visible,
            collision_group=-1,
        ),
    )


def create_taros6_model(
    builder: newton.ModelBuilder,
    xform: wp.transform = wp.transform_identity(),
    is_visible: bool = True,
    k_p: float = 30000.0,
    k_d: float = 0.0,
    friction: float = 0.5,
) -> tuple[int, list[int]]:
    """
    Creates a TAROS 6x6 with position-controlled steering and velocity-controlled wheels.

    Args:
        builder: The model builder to add the robot to.
        xform: World transform of the body frame. At z = WHEEL_RADIUS the wheels touch z = 0.
        is_visible: Whether to enable visual shapes.
        k_p: Wheel velocity gain (target_ke).
        k_d: Wheel derivative gain (target_kd).
        friction: Friction coefficient for the wheels.

    Returns:
        The chassis link and the wheel links, in the order of ``Taros6Config.WHEEL_POSITIONS``.
    """
    c = Taros6Config

    chassis = builder.add_link(
        xform=xform,
        label="chassis",
        mass=c.CHASSIS_MASS,
        inertia=_chassis_inertia(),
        com=c.CHASSIS_COM,
    )
    _add_hull_box(
        builder, chassis, c.LENGTH, c.WIDTH, c.HULL_SPLIT_Z, c.HULL_TOP_Z, is_visible
    )
    _add_hull_box(
        builder,
        chassis,
        c.LOWER_HULL_LENGTH,
        c.LOWER_HULL_WIDTH,
        c.HULL_BOTTOM_Z,
        c.HULL_SPLIT_Z,
        is_visible,
    )
    joints = [builder.add_joint_free(parent=-1, child=chassis, label="base_joint")]

    wheel_mesh = _load_wheel_mesh() if is_visible else None
    cylinder_rot = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), wp.pi / 2.0)
    wheels = []
    for name, pos in c.WHEEL_POSITIONS.items():
        hub_xform = wp.transform(wp.transform_point(xform, pos), xform.q)
        knuckle = builder.add_link(
            xform=hub_xform,
            label=f"{name}_knuckle",
            mass=c.KNUCKLE_MASS,
            inertia=wp.diag(wp.vec3(c.KNUCKLE_INERTIA)),
        )
        wheel = builder.add_link(
            xform=hub_xform,
            label=f"{name}_wheel",
            mass=c.WHEEL_MASS,
            inertia=_wheel_inertia(),
        )
        if is_visible:
            side = 1.0 if pos[1] > 0.0 else -1.0
            mesh_rot = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), -side * wp.pi / 2.0)
            builder.add_shape_mesh(
                body=wheel,
                mesh=wheel_mesh,
                xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), mesh_rot),
                cfg=newton.ModelBuilder.ShapeConfig(density=0.0, collision_group=0),
            )
        builder.add_shape_cylinder(
            body=wheel,
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), cylinder_rot),
            radius=c.WHEEL_RADIUS,
            half_height=c.WHEEL_WIDTH / 2.0,
            cfg=newton.ModelBuilder.ShapeConfig(
                density=0.0,
                is_visible=False,
                collision_group=-1,
                mu=friction,
            ),
        )
        # Ostrich treats kd as extra stiffness in position mode, so only ke is used here
        joints.append(
            builder.add_joint_revolute(
                parent=chassis,
                child=knuckle,
                parent_xform=wp.transform(pos, wp.quat_identity()),
                child_xform=wp.transform_identity(),
                axis=(0.0, 0.0, 1.0),
                target_ke=c.STEER_KE,
                target_kd=0.0,
                label=f"{name}_steer_j",
                custom_attributes={"joint_dof_mode": [JointMode.TARGET_POSITION]},
            )
        )
        joints.append(
            builder.add_joint_revolute(
                parent=knuckle,
                child=wheel,
                parent_xform=wp.transform_identity(),
                child_xform=wp.transform_identity(),
                axis=(0.0, 1.0, 0.0),
                target_ke=k_p,
                target_kd=k_d,
                label=f"{name}_wheel_j",
                custom_attributes={"joint_dof_mode": [JointMode.TARGET_VELOCITY]},
            )
        )
        wheels.append(wheel)

    builder.add_articulation(joints, label="taros-6")
    return chassis, wheels
