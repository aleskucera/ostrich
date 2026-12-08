// Contacts from collide() on poses with known answers, and one scene stepped on its own contacts.
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

#include "ostrich_cpu/collision.hpp"
#include "ostrich_cpu/engine.hpp"
#include "../src/mesh.hpp"

using namespace ostrich_cpu;

namespace {

// Ground plane z = 0 (shape 0, static) and one shape on body 0, as the exporter writes them.
Model ground_and(int type, const Vec3& scale) {
  Model m;
  Body b;
  b.mass = 1.0;
  b.inv_mass = 1.0;
  b.inertia = Mat3::Identity() * 0.01;
  b.inv_inertia = b.inertia.inverse();
  m.bodies.push_back(b);
  Joint j;
  j.type = JointType::Free;
  j.child = 0;
  m.joints.push_back(j);
  m.dof_count = 6;
  Shape ground, shape;
  ground.type = geo::kPlane;
  ground.gap = shape.gap = 0.1;
  ground.mu = shape.mu = 0.5;
  shape.body = 0;
  shape.type = type;
  shape.scale = scale;
  m.shapes = {ground, shape};
  m.contact_pairs = {{0, 1}};
  m.initial_state.body_q = {Transform{}};
  m.initial_state.body_qd = {Spatial::Zero()};
  m.initial_state.body_f = {Spatial::Zero()};
  return m;
}

Transform at(const Vec3& p, const Quat& q = Quat::Identity()) { return {p, q}; }

// Signed gap the engine sees: separation of the two surfaces along the contact normal.
double gap(const Contact& c, const Transform& body) {
  const Vec3 p0 = c.point0 - c.thickness0 * c.normal;                 // plane is static
  const Vec3 p1 = body.point(c.point1) + c.thickness1 * c.normal;
  return c.normal.dot(p0 - p1);
}

}  // namespace

TEST_CASE("plane-sphere: one contact at the centre with the radius as thickness") {
  const Model m = ground_and(geo::kSphere, Vec3(0.1, 0, 0));
  const auto cs = collide(m, {at(Vec3(0.3, -0.2, 0.15))});
  REQUIRE(cs.size() == 1);
  CHECK(cs[0].shape0 == 0);
  CHECK(cs[0].shape1 == 1);
  CHECK(cs[0].normal.isApprox(-Vec3::UnitZ()));  // Ostrich: from shape 1 towards shape 0
  CHECK(cs[0].point1.norm() < 1e-12);
  CHECK(cs[0].thickness1 == doctest::Approx(0.1));
  CHECK(cs[0].point0.isApprox(Vec3(0.3, -0.2, 0.0)));
  CHECK(gap(cs[0], at(Vec3(0.3, -0.2, 0.15))) == doctest::Approx(0.05));
  CHECK(collide(m, {at(Vec3(0, 0, 0.35))}).empty());  // 0.25 away, gaps sum to 0.2
}

TEST_CASE("plane-box: the four deepest corners within the gap") {
  const Model m = ground_and(geo::kBox, Vec3(0.2, 0.15, 0.1));
  const auto flat = collide(m, {at(Vec3(0, 0, 0.1))});
  REQUIRE(flat.size() == 4);
  for (const auto& c : flat) {
    CHECK(std::abs(c.point1.z() + 0.1) < 1e-12);  // bottom face
    CHECK(gap(c, at(Vec3(0, 0, 0.1))) == doctest::Approx(0.0).epsilon(1e-12));
  }
  // Tilted 0.3 rad about x and lowered: six corners lie within the gap (depths -0.14, -0.05,
  // +0.05 m, two each), the four deepest are the bottom face.
  const Transform X = at(Vec3(0, 0, 0.1), Quat(Eigen::AngleAxisd(0.3, Vec3::UnitX())));
  const auto tilted = collide(m, {X}, CollisionConfig{0});
  REQUIRE(tilted.size() == 4);
  for (const auto& c : tilted) CHECK(c.point1.z() == doctest::Approx(-0.1));
}

TEST_CASE("plane-cylinder: rolling mode on its side, tripod mode upright") {
  const Model m = ground_and(geo::kCylinder, Vec3(0.3, 0.05, 0));  // radius, half height
  // Axis along y (lying, like a wheel): deepest rim point and the far side generator.
  const Transform lying = at(Vec3(0, 0, 0.3), Quat(Eigen::AngleAxisd(M_PI / 2, Vec3::UnitX())));
  const auto roll = collide(m, {lying});
  REQUIRE(roll.size() == 2);
  CHECK(std::abs(lying.point(roll[0].point1).y() - lying.point(roll[1].point1).y()) ==
        doctest::Approx(0.1));
  for (const auto& c : roll) CHECK(gap(c, lying) == doctest::Approx(0.0).epsilon(1e-12));
  // Upright: the tripod's first leg merges with the deepest point, leaving three rim points
  // 120 degrees apart on the bottom cap.
  const Transform up = at(Vec3(0, 0, 0.05));
  const auto tri = collide(m, {up});
  REQUIRE(tri.size() == 3);
  for (const auto& c : tri) {
    CHECK(c.point1.z() == doctest::Approx(-0.05));
    CHECK(c.point1.head<2>().norm() == doctest::Approx(0.3));
  }
}

TEST_CASE("unsupported pairs are rejected once they come within range") {
  Model m = ground_and(geo::kCapsule, Vec3(0.1, 0.2, 0));
  CHECK_THROWS_AS(collide(m, {at(Vec3(0, 0, 0.1))}), std::runtime_error);
  // Two free bodies: a sphere and a box, far apart, then close.
  m = ground_and(geo::kBox, Vec3(0.1, 0.1, 0.1));
  m.bodies.push_back(m.bodies[0]);
  Shape sphere = m.shapes[1];
  sphere.body = 1;
  sphere.type = geo::kSphere;
  sphere.scale = Vec3(0.1, 0, 0);
  m.shapes.push_back(sphere);
  m.contact_pairs.push_back({1, 2});
  CHECK(collide(m, {at(Vec3(0, 0, 1.0)), at(Vec3(1.0, 0, 1.0))}).empty());
  CHECK_THROWS_AS(collide(m, {at(Vec3(0, 0, 1.0)), at(Vec3(0.3, 0, 1.0))}), std::runtime_error);
  m = ground_and(geo::kBox, Vec3(0.1, 0.1, 0.1));
  m.shapes[0].scale = Vec3(1.0, 1.0, 0.0);  // finite plane
  CHECK_THROWS_AS(collide(m, {at(Vec3(0, 0, 0.1))}), std::runtime_error);
}

TEST_CASE("farthest-point reduction keeps the deepest contact and spreads the rest") {
  const Model m = ground_and(geo::kBox, Vec3(0.2, 0.15, 0.1));
  // Slight tilt about y: the x = +0.2 corners are deepest.
  const Transform X = at(Vec3(0, 0, 0.1), Quat(Eigen::AngleAxisd(0.01, Vec3::UnitY())));
  const auto all = collide(m, {X}, CollisionConfig{0});
  const auto two = collide(m, {X}, CollisionConfig{2});
  REQUIRE(all.size() == 4);
  REQUIRE(two.size() == 2);
  const double deepest = std::max_element(all.begin(), all.end(), [&](const Contact& a, const Contact& b) {
                           return gap(a, X) > gap(b, X);
                         })->point1.x();
  CHECK(deepest > 0.0);
  // The pair kept is a diagonal: farthest apart.
  CHECK((two[0].point1 - two[1].point1).head<2>().norm() == doctest::Approx(0.5));
  CHECK(std::min(two[0].point1.x(), two[1].point1.x()) < 0.0);
}

TEST_CASE("box dropped on its own contacts comes to rest on its bottom face") {
  for (LinearSolver solver : {LinearSolver::Pcr, LinearSolver::Direct}) {
    EngineConfig cfg;
    cfg.linear_solver = solver;
    Engine e(ground_and(geo::kBox, Vec3(0.2, 0.15, 0.1)), cfg);
    State s = e.model().state();
    s.body_q[0] = at(Vec3(0, 0, 0.13), Quat(Eigen::AngleAxisd(0.05, Vec3::UnitX())));
    for (int k = 0; k < 150; ++k) e.step(s, e.model().control(), collide(e.model(), s.body_q), 0.01, s);
    CHECK(s.body_q[0].p.z() == doctest::Approx(0.1).epsilon(2e-3));
    CHECK(s.body_qd[0].norm() < 1e-2);
    CHECK(s.body_q[0].q.angularDistance(Quat::Identity()) < 1e-3);
  }
}

namespace {

// A static box (shape 1, top face at z = 0.2) next to the ground, and shape 2 on body 0.
Model on_static_box(int type, const Vec3& scale) {
  Model m = ground_and(type, scale);
  Shape block = m.shapes[0];
  block.type = geo::kBox;
  block.scale = Vec3(0.5, 0.5, 0.1);
  block.X = at(Vec3(0, 0, 0.1));
  Shape moving = m.shapes[1];
  m.shapes = {m.shapes[0], block, moving};
  m.contact_pairs = {{0, 2}, {1, 2}};
  return m;
}

// Gap of one contact between the static block (shape 1) and the body (shape 2), whichever order
// Newton put them in (it orders a pair by shape type).
double gap2(const Contact& c, const Transform& body) {
  const Transform X0 = c.shape0 == 2 ? body : Transform{}, X1 = c.shape1 == 2 ? body : Transform{};
  const Vec3 p0 = X0.point(c.point0) - c.thickness0 * c.normal;
  const Vec3 p1 = X1.point(c.point1) + c.thickness1 * c.normal;
  const Vec3 n = c.shape0 == 2 ? Vec3(-c.normal) : c.normal;  // stored normal (see with_block)
  return n.dot(p0 - p1);
}

// Contacts with the block, with the normal pointing from the block to the body.
std::vector<Contact> with_block(const std::vector<Contact>& cs) {
  std::vector<Contact> out;
  for (Contact c : cs) {
    if (c.shape0 != 1 && c.shape1 != 1) continue;
    if (c.shape0 == 2) c.normal = -c.normal;  // for the checks only; gap2 uses the stored order
    out.push_back(c);
  }
  return out;
}

}  // namespace

TEST_CASE("box on a box: four corners of the face, normal along the face normal") {
  const Model m = on_static_box(geo::kBox, Vec3(0.2, 0.15, 0.1));
  const Transform X = at(Vec3(0.05, -0.02, 0.3), Quat(Eigen::AngleAxisd(0.4, Vec3::UnitZ())));
  const auto cs = with_block(collide(m, {X}, CollisionConfig{0}));
  REQUIRE(cs.size() == 4);
  for (const auto& c : cs) {
    // MPR accuracy: shapes inflated by 1e-4 m, relative tolerance 1e-5 (normal tilts ~3e-6 rad)
    CHECK((c.normal + Vec3::UnitZ()).norm() < 1e-5);
    CHECK(std::abs(gap2(c, X)) < 1e-5);
    CHECK(c.point1.z() == doctest::Approx(-0.1));
    CHECK(std::abs(std::abs(c.point1.x()) - 0.2) < 1e-6);
    CHECK(std::abs(std::abs(c.point1.y()) - 0.15) < 1e-6);
  }
}

TEST_CASE("box hovering within the gap gets speculative contacts with the right separation") {
  const Model m = on_static_box(geo::kBox, Vec3(0.2, 0.15, 0.1));
  const Transform X = at(Vec3(0, 0, 0.35));  // 5 cm above the block
  const auto cs = with_block(collide(m, {X}, CollisionConfig{0}));
  REQUIRE(cs.size() == 4);
  for (const auto& c : cs) CHECK(gap2(c, X) == doctest::Approx(0.05).epsilon(1e-4));
  CHECK(with_block(collide(m, {at(Vec3(0, 0, 0.55))})).empty());  // 0.25 away, gaps sum to 0.2
  CHECK(with_block(collide(m, {at(Vec3(5, 0, 0.3))})).empty());   // far to the side
}

TEST_CASE("cylinder lying on a box: contacts at both ends of the line contact") {
  const Model m = on_static_box(geo::kCylinder, Vec3(0.3, 0.05, 0));
  const Transform X = at(Vec3(0.1, 0, 0.5), Quat(Eigen::AngleAxisd(M_PI / 2, Vec3::UnitX())));
  const auto cs = with_block(collide(m, {X}, CollisionConfig{0}));
  REQUIRE(cs.size() >= 2);
  double ymin = 1, ymax = -1;
  for (const auto& c : cs) {
    // Newton widens the line contact into a 1e-5 m strip and samples the cylinder at 2 deg tilts:
    // gaps of a few 1e-5 m.
    CHECK((c.normal + Vec3::UnitZ()).norm() < 1e-5);
    CHECK(std::abs(gap2(c, X)) < 5e-5);
    const Vec3 p = X.point(c.shape0 == 2 ? c.point0 : c.point1);  // the point on the cylinder
    CHECK(p.x() == doctest::Approx(0.1).epsilon(1e-5));  // rolling: projected under the axis
    ymin = std::min(ymin, p.y());
    ymax = std::max(ymax, p.y());
  }
  CHECK(ymin == doctest::Approx(-0.05).epsilon(1e-4));
  CHECK(ymax == doctest::Approx(0.05).epsilon(1e-4));
}

TEST_CASE("box dropped on a static box comes to rest on top of it") {
  Engine e(on_static_box(geo::kBox, Vec3(0.2, 0.15, 0.1)));
  State s = e.model().state();
  s.body_q[0] = at(Vec3(0.1, 0, 0.36), Quat(Eigen::AngleAxisd(0.08, Vec3(1, 1, 0).normalized())));
  for (int k = 0; k < 150; ++k) e.step(s, e.model().control(), collide(e.model(), s.body_q), 0.01, s);
  CHECK(s.body_q[0].p.z() == doctest::Approx(0.3).epsilon(2e-3));
  CHECK(s.body_qd[0].norm() < 1e-2);
}

namespace {

// A static n x n grid mesh over [-size/2, size/2]^2 with height z = h(x, y) (shape 0, no ground
// plane) and one shape on body 0.
template <class H>
Model on_mesh(int type, const Vec3& scale, int n, double size, H h) {
  Model m = ground_and(type, scale);
  TriMesh mesh;
  for (int i = 0; i <= n; ++i)
    for (int j = 0; j <= n; ++j) {
      const double x = -0.5 * size + size * i / n, y = -0.5 * size + size * j / n;
      mesh.vertices.emplace_back(x, y, h(x, y));
    }
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      const int a = i * (n + 1) + j, b = a + n + 1, c = b + 1, d = a + 1;
      mesh.triangles.push_back({a, b, c});  // counter-clockwise seen from +z: normals up
      mesh.triangles.push_back({a, c, d});
    }
  build_bvh(mesh);
  m.meshes = {mesh};
  m.shapes[0].type = geo::kMesh;
  m.shapes[0].mesh = 0;
  m.shapes[0].scale = Vec3::Ones();
  for (const auto& v : mesh.vertices) {
    m.shapes[0].aabb_lower = m.shapes[0].aabb_lower.cwiseMin(v);
    m.shapes[0].aabb_upper = m.shapes[0].aabb_upper.cwiseMax(v);
  }
  m.shapes[0].voxel_resolution = {10, 10, 1};
  return m;
}

}  // namespace

TEST_CASE("mesh AABB tree returns exactly the triangles whose bounds overlap the query box") {
  const Model m = on_mesh(geo::kBox, Vec3::Ones(), 30, 6.0,
                          [](double x, double y) { return 0.3 * std::sin(2 * x) * std::cos(3 * y); });
  const TriMesh& mesh = m.meshes[0];
  std::mt19937 rng(1);
  std::uniform_real_distribution<double> u(-3.5, 3.5), r(0.0, 0.6);
  for (int trial = 0; trial < 200; ++trial) {
    const Vec3 c(u(rng), u(rng), 0.3 * u(rng)), half(r(rng), r(rng), r(rng));
    std::vector<int> brute;
    for (int t = 0; t < static_cast<int>(mesh.triangles.size()); ++t) {
      Vec3 lo = Vec3::Constant(INFINITY), hi = Vec3::Constant(-INFINITY);
      for (int i : mesh.triangles[t]) {
        lo = lo.cwiseMin(mesh.vertices[i]);
        hi = hi.cwiseMax(mesh.vertices[i]);
      }
      if ((lo.array() <= (c + half).array()).all() && ((c - half).array() <= hi.array()).all()) brute.push_back(t);
    }
    CHECK(mesh::query(mesh, c - half, c + half) == brute);
  }
}

TEST_CASE("box on a flat mesh: contacts span the bottom face with zero gap; none from below") {
  const Model m = on_mesh(geo::kBox, Vec3(0.3, 0.2, 0.1), 8, 4.0, [](double, double) { return 0.0; });
  const Transform X = at(Vec3(0.13, -0.07, 0.1));
  const auto cs = collide(m, {X}, CollisionConfig{0});
  CHECK(collide(m, {X}).size() <= 8);  // farthest-point reduction per body pair
  // Touching contacts are on the bottom face (to MPR's tolerance); the rest are speculative
  // contacts with neighbouring triangles' edges, within the 0.2 gap.
  int touching = 0;
  double max_x = 0.0, max_y = 0.0;
  for (const auto& c : cs) {
    CHECK(c.shape0 == 0);  // the mesh comes first, as in Newton's mesh path
    const double g = gap(c, X);
    CHECK(g > -1e-5);
    CHECK(g < 0.2);
    if (g > 1e-5) continue;
    ++touching;
    CHECK(c.normal.isApprox(-Vec3::UnitZ(), 1e-5));
    CHECK(std::abs(c.point1.z() + 0.1) < 1e-5);
    max_x = std::max(max_x, std::abs(c.point1.x()));
    max_y = std::max(max_y, std::abs(c.point1.y()));
  }
  CHECK(touching >= 4);
  CHECK(max_x == doctest::Approx(0.3));  // the support polygon reaches the corners
  CHECK(max_y == doctest::Approx(0.2));
  CHECK(collide(m, {at(Vec3(0.13, -0.07, -0.12))}).empty());  // centre behind every face
  CHECK(collide(m, {at(Vec3(0.13, -0.07, 0.35))}).empty());   // 0.25 above, gaps sum to 0.2
}

TEST_CASE("box dropped on a mesh slope stays put; on flat mesh it rests at its half height") {
  const double slope = 0.15;  // tan: below mu = 0.5, so static friction holds it
  Engine flat(on_mesh(geo::kBox, Vec3(0.2, 0.15, 0.1), 10, 4.0, [](double, double) { return 0.0; }));
  State s = flat.model().state();
  s.body_q[0] = at(Vec3(0.05, 0.1, 0.13), Quat(Eigen::AngleAxisd(0.05, Vec3::UnitX())));
  for (int k = 0; k < 150; ++k) flat.step(s, flat.model().control(), collide(flat.model(), s.body_q), 0.01, s);
  CHECK(s.body_q[0].p.z() == doctest::Approx(0.1).epsilon(2e-3));
  CHECK(s.body_qd[0].norm() < 1e-2);

  Engine tilted(on_mesh(geo::kBox, Vec3(0.2, 0.15, 0.1), 10, 4.0, [&](double x, double) { return slope * x; }));
  const double a = std::atan(slope);
  State t = tilted.model().state();
  t.body_q[0] = at(Vec3(-0.1 * std::sin(a), 0.0, 0.1 * std::cos(a) + 0.002), Quat(Eigen::AngleAxisd(-a, Vec3::UnitY())));
  const Vec3 start = t.body_q[0].p;
  for (int k = 0; k < 150; ++k) tilted.step(t, tilted.model().control(), collide(tilted.model(), t.body_q), 0.01, t);
  CHECK((t.body_q[0].p - start).norm() < 5e-3);
  CHECK(t.body_qd[0].norm() < 1e-2);
}
