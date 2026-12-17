"""A train of Clearpath Jackals: every module is a Jackal with four driven wheels, and
neighbouring modules are joined by a passive ball joint.

Inspired by the Genbu robots (Kimura and Hirose, "Development of Genbu: Active wheel passive
joint articulated mobile robot", IROS 2002), but not a model of them. The modules are the
Jackal of examples/jackal; the hitches are made up.
"""

import newton
import numpy as np
import warp as wp

try:
    from examples.jackal.common import add_jackal
    from examples.jackal.common import JackalConfig
    from examples.jackal.common import wheel_speeds
except ImportError:
    import pathlib
    import sys

    sys.path.append(str(pathlib.Path(__file__).parents[2]))
    from examples.jackal.common import add_jackal
    from examples.jackal.common import JackalConfig
    from examples.jackal.common import wheel_speeds


class JackalTrainConfig:
    MAX_JACKALS = 7

    SPACING = 0.55  # distance between the centers of neighbouring modules; a Jackal is 0.46 m long
    HITCH_Z = JackalConfig.WHEEL_Z  # at the height of the wheel axles, in the module's body frame
    DRAWBAR_RADIUS = 0.015  # visual only

    FOLLOW_GAIN = 2.0  # 1 is the yaw rate of an ideal trailer; more keeps the hitch angles smaller


def create_jackal_train_model(
    builder: newton.ModelBuilder,
    num_jackals: int,
    xform: wp.transform = wp.transform_identity(),
    is_visible: bool = True,
    k_p: float = 100.0,
    k_d: float = 0.0,
    friction: float = 0.5,
) -> list[int]:
    """
    Creates a straight train of Jackals with velocity-controlled wheels.

    DOFs: 6 for the base and 4 for the wheels of the first module, then 3 for the hitch and
    4 for the wheels of each following module.

    Args:
        builder: The model builder to add the robot to.
        num_jackals: Number of modules, 1 to ``JackalTrainConfig.MAX_JACKALS``.
        xform: World transform of the first module's body frame. The others follow along -x.
        is_visible: Whether to enable visual shapes.
        k_p: Wheel velocity gain (target_ke).
        k_d: Wheel derivative gain (target_kd).
        friction: Friction coefficient for the wheels.

    Returns:
        The chassis links, front to back.
    """
    c = JackalTrainConfig
    if not 1 <= num_jackals <= c.MAX_JACKALS:
        raise ValueError(f"num_jackals must be from 1 to {c.MAX_JACKALS}, got {num_jackals}")

    rear_hitch = wp.vec3(-c.SPACING / 2, 0.0, c.HITCH_Z)
    front_hitch = wp.vec3(c.SPACING / 2, 0.0, c.HITCH_Z)

    chassis_links: list[int] = []
    joints: list[int] = []

    def add_base_joint(chassis: int) -> int:
        if not chassis_links:
            return builder.add_joint_free(parent=-1, child=chassis, label="base_joint")
        return builder.add_joint_ball(
            parent=chassis_links[-1],
            child=chassis,
            parent_xform=wp.transform(rear_hitch, wp.quat_identity()),
            child_xform=wp.transform(front_hitch, wp.quat_identity()),
            label=f"hitch_{len(chassis_links)}",
            collision_filter_parent=False,  # modules must not fold into each other
        )

    for i in range(num_jackals):
        offset = wp.transform(wp.vec3(-i * c.SPACING, 0.0, 0.0), wp.quat_identity())
        chassis, _, module_joints = add_jackal(
            builder,
            xform * offset,
            add_base_joint,
            is_visible=is_visible,
            k_p=k_p,
            k_d=k_d,
            friction=friction,
        )
        chassis_links.append(chassis)
        joints += module_joints

        if is_visible:
            if i > 0:
                _add_drawbar(builder, chassis, front_hitch)
            if i < num_jackals - 1:
                _add_drawbar(builder, chassis, rear_hitch)

    builder.add_articulation(joints, label="jackal_train")
    return chassis_links


def train_target_vel(v: float, yaw_rate: float, chassis_q: np.ndarray) -> np.ndarray:
    """
    Joint velocity targets of one train. The first module follows the command and each of the
    others steers towards the one ahead of it; in reverse the last module leads.

    Args:
        v: Forward velocity [m/s].
        yaw_rate: Counter-clockwise yaw rate of the leading module [rad/s].
        chassis_q: Poses of the chassis links, front to back, shape (num_jackals, 7).

    Returns:
        Targets for all DOFs, in the order given in ``create_jackal_train_model``.
    """
    c = JackalTrainConfig
    yaw = 2.0 * np.arctan2(chassis_q[:, 5], chassis_q[:, 6])
    # Angle at each hitch, from the rear to the front module, wrapped to [-pi, pi)
    hitch = (yaw[:-1] - yaw[1:] + np.pi) % (2.0 * np.pi) - np.pi
    follow = c.FOLLOW_GAIN * v / c.SPACING * hitch
    yaw_rates = [yaw_rate, *follow] if v >= 0.0 else [*follow, yaw_rate]

    target_vel = []
    for i, module_yaw_rate in enumerate(yaw_rates):
        target_vel += [np.zeros(6 if i == 0 else 3), wheel_speeds(v, module_yaw_rate)]
    return np.concatenate(target_vel)


def _add_drawbar(builder: newton.ModelBuilder, chassis: int, hitch: wp.vec3):
    """Visual bar from the center of the chassis to the hitch."""
    builder.add_shape_capsule(
        body=chassis,
        xform=wp.transform(
            wp.vec3(hitch[0] / 2, 0.0, hitch[2]),
            wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), wp.pi / 2),
        ),
        radius=JackalTrainConfig.DRAWBAR_RADIUS,
        half_height=abs(hitch[0]) / 2,
        cfg=newton.ModelBuilder.ShapeConfig(density=0.0, collision_group=0),
        color=JackalConfig.BLACK,
    )
