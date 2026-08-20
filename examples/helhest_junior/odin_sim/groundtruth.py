"""Ground truth into RViz, so the pipeline's belief and physical reality are in the same window.

The stack only ever produces its own estimate, drawn in the drifted `map` frame -- which makes
localization error invisible: the world appears to slide around a robot that always looks correct.
Publishing the TRUE pose on a parallel TF branch fixes that. With both `base_gt` (truth) and
`odin1_base_link` (the pipeline's estimate) on screen, the gap between the two axes IS the drift,
accumulating live as you watch, and `odom_drift` becomes a dial you can see rather than infer.

Frames: `world_gt` is the root and carries an identity edge to `map`. That edge is honest to within
a few centimetres -- `elevation_node` bootstraps `map` from the first odometry sample, and
`DriftingOdometry` starts ON truth -- so any separation that grows after startup is real error, not
a frame offset. `elevation_node` still owns `map -> odom_odin -> odin1_base_link`; nothing here
touches those edges, so each TF edge keeps exactly one publisher.
"""

from __future__ import annotations

import numpy as np
from geometry_msgs.msg import TransformStamped
from newton._src.geometry.types import GeoType
from sensor_msgs.msg import PointCloud2
from sensor_msgs.msg import PointField
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker
from visualization_msgs.msg import MarkerArray

WORLD_FRAME = "world_gt"
BASE_GT_FRAME = "base_gt"  # true CHASSIS pose (what the markers hang off)
ODIN_GT_FRAME = "odin_gt"  # true ODIN DEVICE pose -- the like-for-like partner of odin1_base_link
MAP_FRAME = "map"

_ROBOT_COLOR = ColorRGBA(r=0.95, g=0.55, b=0.15, a=0.85)


class GroundTruthPublisher:
    """Publishes the true robot pose, its body geometry, and the real terrain."""

    def __init__(self, node, sim, static_tf_broadcaster, tf_broadcaster):
        self._tf = tf_broadcaster
        self._markers = node.create_publisher(MarkerArray, "/gt/robot", 1)
        # Terrain never moves: latch it so RViz gets it whenever it connects, not only at startup.
        latched = _latched_qos()
        self._terrain_pub = node.create_publisher(PointCloud2, "/gt/terrain", latched)

        self._shapes = _collect_robot_shapes(sim.model)
        static_tf_broadcaster.sendTransform(_identity_tf(WORLD_FRAME, MAP_FRAME))
        self._terrain_msg = _terrain_cloud(sim.heightmap)
        self._terrain_pub.publish(self._terrain_msg)

    def publish(self, state, stamp) -> None:
        self._terrain_msg.header.stamp = stamp  # keep the latched copy from ageing out of TF time

        pose = state.body_q[0]
        # Two truth frames, because comparing unlike frames hides the thing you want to see:
        #   base_gt - true CHASSIS pose; the body markers are drawn from it.
        #   odin_gt - true DEVICE pose. Diff it against the pipeline's odin1_base_link and you get
        #             PURE localization error, starting at zero. Against base_gt you would instead
        #             read the constant 0.11/0/0.10 mount offset with the drift buried inside it.
        self._tf.sendTransform(
            [
                _pose_tf(stamp, WORLD_FRAME, BASE_GT_FRAME, pose[:3], pose[3:7]),
                _pose_tf(stamp, WORLD_FRAME, ODIN_GT_FRAME, state.odin_pos, state.odin_quat),
            ]
        )

        arr = MarkerArray()
        for i, shape in enumerate(self._shapes):
            m = Marker()
            m.header.stamp = stamp
            m.header.frame_id = WORLD_FRAME
            m.ns = "robot_gt"
            m.id = i
            m.type = shape["type"]
            m.action = Marker.ADD
            m.color = _ROBOT_COLOR
            m.scale.x, m.scale.y, m.scale.z = shape["scale"]
            # Compose the body's true world transform with the shape's body-local offset.
            p, q = _mul(state.body_q[shape["body"]], shape["xform"])
            m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in p)
            m.pose.orientation.x = float(q[0])
            m.pose.orientation.y = float(q[1])
            m.pose.orientation.z = float(q[2])
            m.pose.orientation.w = float(q[3])
            arr.markers.append(m)
        self._markers.publish(arr)


def _collect_robot_shapes(model) -> list[dict]:
    """Every primitive collision shape attached to a body, as an RViz marker spec.

    Read off the model rather than hardcoded from HelhestJuniorConfig, so the drawing cannot drift
    out of sync with the robot that is actually being simulated. Static shapes (body -1, i.e. the
    terrain) are skipped -- they are published as the terrain cloud instead -- and so are meshes,
    which have no marker primitive.
    """
    shape_body = model.shape_body.numpy()
    shape_type = model.shape_type.numpy()
    shape_scale = model.shape_scale.numpy()
    shape_xform = model.shape_transform.numpy()

    out = []
    for i in range(model.shape_count):
        body = int(shape_body[i])
        if body < 0:
            continue
        gtype = int(shape_type[i])
        s = shape_scale[i]
        if gtype == int(GeoType.BOX):
            # newton stores half-extents; RViz CUBE wants full extents.
            marker_type, scale = Marker.CUBE, (2 * s[0], 2 * s[1], 2 * s[2])
        elif gtype == int(GeoType.CYLINDER):
            # newton: (radius, half_height) about local Z. RViz CYLINDER: (dia, dia, height), also Z.
            marker_type, scale = Marker.CYLINDER, (2 * s[0], 2 * s[0], 2 * s[1])
        elif gtype == int(GeoType.SPHERE):
            marker_type, scale = Marker.SPHERE, (2 * s[0], 2 * s[0], 2 * s[0])
        else:
            continue  # meshes and anything exotic have no primitive marker
        out.append(
            {
                "body": body,
                "type": marker_type,
                "scale": tuple(float(v) for v in scale),
                "xform": shape_xform[i],
            }
        )
    return out


def _terrain_cloud(hm) -> PointCloud2:
    """The true heightmap as a cloud of cell centres -- the world the robot is really driving on.

    A cloud rather than a TRIANGLE_LIST marker: the same surface as ~50k points is about 0.6 MB,
    where the triangle list would be ~7 MB of duplicated vertices for no extra information.
    """
    ny, nx = hm.H.shape
    xs = hm.x0 + (np.arange(nx) + 0.5) * hm.cell
    ys = hm.y0 + (np.arange(ny) + 0.5) * hm.cell
    XX, YY = np.meshgrid(xs, ys)
    pts = np.column_stack([XX.ravel(), YY.ravel(), hm.H.ravel()]).astype(np.float32)

    msg = PointCloud2()
    msg.header.frame_id = WORLD_FRAME
    msg.height = 1
    msg.width = len(pts)
    msg.fields = [
        PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
        for i, n in enumerate(("x", "y", "z"))
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = 12 * len(pts)
    msg.data = np.ascontiguousarray(pts).tobytes()
    msg.is_dense = True
    return msg


def _pose_tf(stamp, parent: str, child: str, pos, quat) -> TransformStamped:
    tf = TransformStamped()
    tf.header.stamp = stamp
    tf.header.frame_id = parent
    tf.child_frame_id = child
    tf.transform.translation.x = float(pos[0])
    tf.transform.translation.y = float(pos[1])
    tf.transform.translation.z = float(pos[2])
    tf.transform.rotation.x = float(quat[0])
    tf.transform.rotation.y = float(quat[1])
    tf.transform.rotation.z = float(quat[2])
    tf.transform.rotation.w = float(quat[3])
    return tf


def _identity_tf(parent: str, child: str) -> TransformStamped:
    tf = TransformStamped()
    tf.header.frame_id = parent
    tf.child_frame_id = child
    tf.transform.rotation.w = 1.0
    return tf


def _mul(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compose two (pos, quat-xyzw) transforms stored as length-7 arrays."""
    pa, qa = a[:3].astype(np.float64), a[3:7].astype(np.float64)
    pb, qb = b[:3].astype(np.float64), b[3:7].astype(np.float64)
    return pa + _rotate(qa, pb), _qmul(qa, qb)


def _rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    u, w = q[:3], q[3]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ]
    )


def _latched_qos():
    from rclpy.qos import DurabilityPolicy
    from rclpy.qos import HistoryPolicy
    from rclpy.qos import QoSProfile

    return QoSProfile(
        depth=1,
        history=HistoryPolicy.KEEP_LAST,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )
