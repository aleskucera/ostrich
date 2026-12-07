// Whole-engine checks on scenes with known answers. Contacts are generated in the test
// (sphere on a plane), the way they will be injected from Warp in the parity tests.
#include <doctest/doctest.h>

#include "ostrich_cpu/engine.hpp"

using namespace ostrich_cpu;

namespace {

Model free_body(const Mat3& inertia, double mass, const Vec3& gravity) {
  Model m;
  Body b;
  b.mass = mass;
  b.inv_mass = 1.0 / mass;
  b.inertia = inertia;
  b.inv_inertia = inertia.inverse();
  m.bodies.push_back(b);
  Joint j;
  j.type = JointType::Free;
  j.child = 0;
  m.joints.push_back(j);
  m.gravity = gravity;
  m.dof_count = 6;
  m.initial_state.body_q = {Transform{}};
  m.initial_state.body_qd = {Spatial::Zero()};
  m.initial_state.body_f = {Spatial::Zero()};
  return m;
}

// Sphere (shape 0, body 0) on the plane z = 0 (shape 1, static), in the Ostrich contact
// convention: the core point is the centre with thickness = radius, normal +z (plane -> sphere).
std::vector<Contact> sphere_plane(const State& s, double radius) {
  Contact c;
  c.shape0 = 0;
  c.shape1 = 1;
  c.point0 = Vec3::Zero();
  const Vec3 centre = s.body_q[0].p;
  c.point1 = Vec3(centre.x(), centre.y(), 0.0);
  c.normal = Vec3::UnitZ();
  c.thickness0 = radius;
  return {c};
}

Model sphere_model(double mu) {
  Model m = free_body(Vec3::Constant(0.4).asDiagonal(), 1.0, Vec3(0, 0, -9.81));
  Shape sphere, plane;
  sphere.body = 0;
  sphere.mu = mu;
  plane.mu = mu;
  m.shapes = {sphere, plane};
  return m;
}

}  // namespace

TEST_CASE("free fall: one step of semi-implicit Euler") {
  Engine e(free_body(Mat3::Identity(), 2.0, Vec3(0, 0, -9.81)));
  State s = e.model().state();
  const StepInfo info = e.step(s, e.model().control(), {}, 0.01, s);
  CHECK(s.body_qd[0][2] == doctest::Approx(-0.0981));
  CHECK(s.body_q[0].p.z() == doctest::Approx(-0.000981));
  CHECK(info.residual_sq < 1e-12);
}

TEST_CASE("torque-free tumble conserves world angular momentum (gyroscopic sign)") {
  const Mat3 I = Vec3(0.1, 0.2, 0.3).asDiagonal();
  for (LinearSolver solver : {LinearSolver::Pcr, LinearSolver::Direct}) {
    EngineConfig cfg;
    cfg.linear_solver = solver;
    cfg.nr_max_iters = 30;
    cfg.nr_atol = 1e-8;
    Engine e(free_body(I, 1.0, Vec3::Zero()), cfg);
    State s = e.model().state();
    s.body_qd[0] << 0, 0, 0, 0.05, 4.0, 0.05;
    const Vec3 L0 = I * bottom(s.body_qd[0]);
    double drift = 0.0, tumble = 0.0;
    for (int k = 0; k < 400; ++k) {
      e.step(s, e.model().control(), {}, 0.005, s);
      const Mat3 R = s.body_q[0].q.toRotationMatrix();
      const Vec3 w = bottom(s.body_qd[0]);
      drift = std::max(drift, (R * I * R.transpose() * w - L0).norm() / L0.norm());
      tumble = std::max(tumble, Vec2(w.x(), w.z()).norm());
    }
    CHECK(tumble > 0.5);
    CHECK(drift < 0.05);
  }
}

TEST_CASE("sphere comes to rest on the plane, normal force carries its weight") {
  for (LinearSolver solver : {LinearSolver::Pcr, LinearSolver::Direct}) {
    EngineConfig cfg;
    cfg.linear_solver = solver;
    Engine e(sphere_model(0.5), cfg);
    State s = e.model().state();
    s.body_q[0].p = Vec3(0, 0, 0.12);
    for (int k = 0; k < 200; ++k) e.step(s, e.model().control(), sphere_plane(s, 0.1), 0.01, s);
    CHECK(s.body_q[0].p.z() == doctest::Approx(0.1).epsilon(1e-3));
    CHECK(s.body_qd[0].norm() < 1e-3);
    CHECK(e.lambda()[e.layout().normal_offset()] == doctest::Approx(9.81).epsilon(1e-2));
  }
}

TEST_CASE("sliding sphere decelerates at mu g") {
  // A sphere spins up while it slides; the friction force stays mu m g until rolling starts,
  // so the COM deceleration over the first 0.1 s is mu g.
  for (LinearSolver solver : {LinearSolver::Pcr, LinearSolver::Direct}) {
    EngineConfig cfg;
    cfg.linear_solver = solver;
    Engine e(sphere_model(0.5), cfg);
    State s = e.model().state();
    s.body_q[0].p = Vec3(0, 0, 0.1);
    for (int k = 0; k < 20; ++k) e.step(s, e.model().control(), sphere_plane(s, 0.1), 0.01, s);  // settle
    s.body_qd[0] << 3.0, 0, 0, 0, 0, 0;
    for (int k = 0; k < 10; ++k) e.step(s, e.model().control(), sphere_plane(s, 0.1), 0.01, s);
    CHECK((3.0 - s.body_qd[0][0]) / 0.1 == doctest::Approx(0.5 * 9.81).epsilon(0.05));
  }
}
