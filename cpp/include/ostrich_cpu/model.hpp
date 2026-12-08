#pragma once

#include <array>
#include <string>
#include <vector>

#include "ostrich_cpu/types.hpp"

namespace ostrich_cpu {

// Values match newton.JointType and ostrich.JointMode.
enum class JointType : int { Prismatic = 0, Revolute = 1, Ball = 2, Fixed = 3, Free = 4, Distance = 5, D6 = 6, Cable = 7 };
enum class JointMode : int { None = 0, TargetPosition = 1, TargetVelocity = 2 };

struct Body {
  double mass = 0.0;
  double inv_mass = 0.0;
  Mat3 inertia = Mat3::Zero();      // body frame, about the COM
  Mat3 inv_inertia = Mat3::Zero();  // body frame
  Vec3 com = Vec3::Zero();          // COM offset from the body origin, body frame
};

struct Joint {
  JointType type = JointType::Free;
  int parent = -1;  // -1: world
  int child = -1;
  Transform X_p, X_c;
  Vec3 axis = Vec3::UnitX();  // joint frame; revolute/prismatic only
  int qd_start = 0;           // index of the joint's first DOF in Control arrays
  JointMode mode = JointMode::None;
  double target_ke = 0.0;
  double target_kd = 0.0;
  double effort_limit = 0.0;
  double compliance = -1.0;   // < 0: use EngineConfig::joint_compliance
  bool enabled = true;
};

// newton.GeoType values.
namespace geo {
constexpr int kPlane = 1, kHeightfield = 2, kSphere = 3, kCapsule = 4, kEllipsoid = 5, kCylinder = 6,
              kBox = 7, kMesh = 8, kCone = 9;
}

// Collision shape. `scale` follows Newton: sphere (radius, -, -), box half-extents,
// cylinder (radius, half_height, -), infinite plane (0, 0, 0).
struct Shape {
  int body = -1;  // -1: static (world)
  int type = 0;   // newton.GeoType
  Transform X;    // shape frame relative to the body
  Vec3 scale = Vec3::Zero();
  double margin = 0.0;
  double gap = 0.0;
  double mu = 0.0;
  double mu_perp = -1.0;                       // < 0: isotropic (use mu)
  Vec3 friction_axis_local = Vec3::Zero();     // zero: isotropic
  // Triangle mesh shapes only: index into Model::meshes, and the shape's local AABB and voxel grid
  // (Newton's shape_collision_aabb_lower/upper and voxel resolution, used by contact reduction).
  int mesh = -1;
  Vec3 aabb_lower = Vec3::Zero(), aabb_upper = Vec3::Zero();
  std::array<int, 3> voxel_resolution{1, 1, 1};
};

// A triangle mesh in its own frame (Newton's scale is applied per shape), with an AABB tree over
// its triangles built when the model is loaded.
struct TriMesh {
  struct Node {
    Vec3 lower, upper;
    int left = -1, right = -1;  // children; -1 in a leaf
    int first = 0, count = 0;   // leaf: range in `order`
  };
  std::vector<Vec3> vertices;
  std::vector<std::array<int, 3>> triangles;
  std::vector<Node> nodes;  // nodes[0] is the root
  std::vector<int> order;   // triangle indices, grouped by leaf
  double bounding_radius = 0.0;  // max |vertex|
};

struct State {
  std::vector<Transform> body_q;
  std::vector<Spatial> body_qd;
  std::vector<Spatial> body_f;  // external wrench [force at COM; torque], world frame
};

struct Control {
  std::vector<double> joint_target_pos;  // per DOF
  std::vector<double> joint_target_vel;  // per DOF
};

// One contact in the Ostrich convention (ostrich.core.contacts after reduction):
// points are in the frames of the shapes' bodies (world frame for static shapes) and the normal
// points from shape 1 towards shape 0 (Newton's normal negated).
struct Contact {
  int shape0 = -1;
  int shape1 = -1;
  Vec3 point0 = Vec3::Zero();
  Vec3 point1 = Vec3::Zero();
  Vec3 normal = Vec3::UnitZ();
  double thickness0 = 0.0;
  double thickness1 = 0.0;
};

struct Model {
  std::vector<Body> bodies;
  std::vector<Joint> joints;
  std::vector<Shape> shapes;
  std::vector<TriMesh> meshes;
  std::vector<std::array<int, 2>> contact_pairs;  // shape pairs that may collide (Newton's filter)
  Vec3 gravity = Vec3(0.0, 0.0, -9.81);
  int dof_count = 0;
  State initial_state;

  State state() const;      // copy of initial_state with zero external wrench
  Control control() const;  // zero targets
};

Model load_model(const std::string& path);
Model parse_model(const std::string& json_text);

}  // namespace ostrich_cpu
