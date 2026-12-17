"""Clearpath Jackal UGV: rigid chassis and four driven wheels, skid-steered, no suspension.

Physical parameters and meshes are from Clearpath's URDF (BSD-3, see assets/jackal/LICENSE):
https://github.com/jackal/jackal/blob/noetic-devel/jackal_description/urdf/jackal.urdf.xacro
"""

import pathlib
from collections.abc import Callable

import newton
import numpy as np
import openmesh
import warp as wp
from ostrich import JointMode

ASSETS_DIR = pathlib.Path(__file__).parent.parent.joinpath("assets")


class JackalConfig:
    """Body frame (URDF chassis_link): x forward, y left, z up; origin at the chassis bottom."""

    # Chassis
    CHASSIS_SIZE = (0.420, 0.310, 0.184)  # collision box, resting on z = 0
    CHASSIS_MASS = 16.523
    CHASSIS_COM = wp.vec3(0.012, 0.002, 0.067)
    CHASSIS_I = wp.mat33(
        0.3136, -0.0008, 0.0164,
        -0.0008, 0.3922, -0.0009,
        0.0164, -0.0009, 0.4485,
    )  # fmt: skip

    # Wheels
    WHEEL_RADIUS = 0.098
    WHEEL_WIDTH = 0.040
    WHEEL_MASS = 0.477
    WHEEL_I = wp.mat33(0.0013, 0.0, 0.0, 0.0, 0.0024, 0.0, 0.0, 0.0, 0.0013)
    WHEELBASE = 0.262
    TRACK = 0.37559
    WHEEL_Z = 0.0345

    # Order of the wheels. DOFs: 6 for the base, then one for each wheel.
    WHEEL_POSITIONS = {
        "front_left": wp.vec3(WHEELBASE / 2, TRACK / 2, WHEEL_Z),
        "front_right": wp.vec3(WHEELBASE / 2, -TRACK / 2, WHEEL_Z),
        "rear_left": wp.vec3(-WHEELBASE / 2, TRACK / 2, WHEEL_Z),
        "rear_right": wp.vec3(-WHEELBASE / 2, -TRACK / 2, WHEEL_Z),
    }

    # Height of the body frame when the wheels touch z = 0
    REST_HEIGHT = WHEEL_RADIUS - WHEEL_Z

    # Clearpath's controller widens the track by this factor to compensate for skidding:
    # https://github.com/jackal/jackal/blob/noetic-devel/jackal_control/config/control.yaml
    TRACK_MULTIPLIER = 1.5

    # Mesh poses
    CHASSIS_MESH_XFORM = wp.transform(
        wp.vec3(0.0, 0.0, -0.0655), wp.quat_rpy(wp.pi / 2, 0.0, wp.pi / 2)
    )
    WHEEL_ROT = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), wp.pi / 2)

    DARK_GREY = (0.2, 0.2, 0.2)
    YELLOW = (0.8, 0.8, 0.0)
    BLACK = (0.15, 0.15, 0.15)


def wheel_speeds(v: float, yaw_rate: float) -> np.ndarray:
    """
    Wheel speeds [rad/s] for a body velocity, computed like Clearpath's controller.

    Args:
        v: Forward velocity [m/s].
        yaw_rate: Counter-clockwise yaw rate [rad/s].

    Returns:
        Speeds in the order of ``JackalConfig.WHEEL_POSITIONS``.
    """
    c = JackalConfig
    dv = yaw_rate * c.TRACK_MULTIPLIER * c.TRACK / 2
    left, right = (v - dv) / c.WHEEL_RADIUS, (v + dv) / c.WHEEL_RADIUS
    return np.array([left, right, left, right])


def _add_visual_mesh(
    builder: newton.ModelBuilder,
    body: int,
    filename: str,
    xform: wp.transform,
    color: tuple[float, float, float],
):
    mesh = openmesh.read_trimesh(str(ASSETS_DIR.joinpath("jackal", filename)))
    indices = np.array(mesh.face_vertex_indices(), dtype=np.int32).flatten()
    builder.add_shape_mesh(
        body=body,
        mesh=newton.Mesh(np.array(mesh.points()), indices),
        xform=xform,
        cfg=newton.ModelBuilder.ShapeConfig(density=0.0, collision_group=0),
        color=color,
    )


def create_jackal_model(
    builder: newton.ModelBuilder,
    xform: wp.transform = wp.transform_identity(),
    is_visible: bool = True,
    k_p: float = 100.0,
    k_d: float = 0.0,
    friction: float = 0.5,
) -> tuple[int, list[int]]:
    """
    Creates a Jackal with velocity-controlled wheels.

    Args:
        builder: The model builder to add the robot to.
        xform: World transform of the body frame. At z = REST_HEIGHT the wheels touch z = 0.
        is_visible: Whether to enable visual shapes.
        k_p: Wheel velocity gain (target_ke).
        k_d: Wheel derivative gain (target_kd).
        friction: Friction coefficient for the wheels.

    Returns:
        The chassis link and the wheel links, in the order of ``JackalConfig.WHEEL_POSITIONS``.
    """
    chassis, wheels, joints = add_jackal(
        builder,
        xform,
        lambda chassis: builder.add_joint_free(parent=-1, child=chassis, label="base_joint"),
        is_visible=is_visible,
        k_p=k_p,
        k_d=k_d,
        friction=friction,
    )
    builder.add_articulation(joints, label="jackal")
    return chassis, wheels


def add_jackal(
    builder: newton.ModelBuilder,
    xform: wp.transform,
    add_base_joint: Callable[[int], int],
    is_visible: bool,
    k_p: float,
    k_d: float,
    friction: float,
) -> tuple[int, list[int], list[int]]:
    """
    Adds the links and joints of a Jackal without grouping them into an articulation, so that
    it can also be a part of a larger robot (see examples/jackal_train).

    Args:
        add_base_joint: Adds the joint that carries the given chassis link and returns it.

    The other arguments are those of ``create_jackal_model``.

    Returns:
        The chassis link, the wheel links, and the joints (the base joint, then the wheels).
    """
    c = JackalConfig

    chassis = builder.add_link(
        xform=xform,
        label="chassis",
        mass=c.CHASSIS_MASS,
        inertia=c.CHASSIS_I,
        com=c.CHASSIS_COM,
    )
    length, width, height = c.CHASSIS_SIZE
    builder.add_shape_box(
        body=chassis,
        xform=wp.transform(wp.vec3(0.0, 0.0, height / 2), wp.quat_identity()),
        hx=length / 2,
        hy=width / 2,
        hz=height / 2,
        cfg=newton.ModelBuilder.ShapeConfig(density=0.0, is_visible=False, collision_group=-1),
    )
    if is_visible:
        _add_visual_mesh(
            builder, chassis, "jackal-base.stl", c.CHASSIS_MESH_XFORM, c.DARK_GREY
        )
        for yaw in (0.0, wp.pi):  # front and rear fender
            fender_rot = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), yaw)
            fender_xform = wp.transform(wp.vec3(0.0), fender_rot)
            _add_visual_mesh(builder, chassis, "jackal-fender.stl", fender_xform, c.YELLOW)
    joints = [add_base_joint(chassis)]

    wheel_shape_xform = wp.transform(wp.vec3(0.0), c.WHEEL_ROT)
    wheels = []
    for name, pos in c.WHEEL_POSITIONS.items():
        wheel = builder.add_link(
            xform=wp.transform(wp.transform_point(xform, pos), xform.q),
            label=f"{name}_wheel",
            mass=c.WHEEL_MASS,
            inertia=c.WHEEL_I,
        )
        if is_visible:
            _add_visual_mesh(builder, wheel, "jackal-wheel.stl", wheel_shape_xform, c.BLACK)
        builder.add_shape_cylinder(
            body=wheel,
            xform=wheel_shape_xform,
            radius=c.WHEEL_RADIUS,
            half_height=c.WHEEL_WIDTH / 2,
            cfg=newton.ModelBuilder.ShapeConfig(
                density=0.0,
                is_visible=False,
                collision_group=-1,
                mu=friction,
            ),
        )
        joints.append(
            builder.add_joint_revolute(
                parent=chassis,
                child=wheel,
                parent_xform=wp.transform(pos, wp.quat_identity()),
                child_xform=wp.transform_identity(),
                axis=(0.0, 1.0, 0.0),
                target_ke=k_p,
                target_kd=k_d,
                label=f"{name}_wheel_j",
                custom_attributes={"joint_dof_mode": [JointMode.TARGET_VELOCITY]},
            )
        )
        wheels.append(wheel)

    return chassis, wheels, joints
