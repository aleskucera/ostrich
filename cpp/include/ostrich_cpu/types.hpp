#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace ostrich_cpu {

using Vec2 = Eigen::Vector2d;
using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using Quat = Eigen::Quaterniond;

// Spatial vector in Newton/Warp layout: [linear (3); angular (3)].
// For a body velocity: [world COM velocity; world angular velocity].
using Spatial = Eigen::Matrix<double, 6, 1>;

inline Vec3 top(const Spatial& s) { return s.head<3>(); }
inline Vec3 bottom(const Spatial& s) { return s.tail<3>(); }
inline Spatial spatial(const Vec3& lin, const Vec3& ang) {
  Spatial s;
  s << lin, ang;
  return s;
}

// Rigid transform; same convention as warp.transform: x_world = p + q * x_local.
struct Transform {
  Vec3 p = Vec3::Zero();
  Quat q = Quat::Identity();

  Vec3 point(const Vec3& x) const { return p + q * x; }
  Transform operator*(const Transform& o) const { return {p + q * o.p, q * o.q}; }
};

}  // namespace ostrich_cpu
