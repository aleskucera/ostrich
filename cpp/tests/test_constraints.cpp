// Jacobians of every row type against central finite differences of the row's own residual.
// Pose follows the engine's integrator, q = Integrate(q⁻, u), so d(row residual)/du must equal Ĵ
// (position rows are divided by dt, velocity rows are linear in u).
#include <doctest/doctest.h>

#include <functional>

#include "../src/constraints.hpp"
#include "../src/linear_solver.hpp"

using namespace ostrich_cpu;
using namespace ostrich_cpu::detail;

namespace {

constexpr double kDt = 0.01;

Transform pose(double px, double py, double pz, double ax, double ay, double az, double angle) {
  return {Vec3(px, py, pz), Quat(Eigen::AngleAxisd(angle, Vec3(ax, ay, az).normalized()))};
}

// d f / d u_body (6) by central differences at u = 0.
Spatial fd(const std::function<double(const Spatial&)>& f) {
  Spatial g;
  const double eps = 1e-6;
  for (int k = 0; k < 6; ++k) {
    Spatial up = Spatial::Zero(), um = Spatial::Zero();
    up[k] = eps;
    um[k] = -eps;
    g[k] = (f(up) - f(um)) / (2 * eps);
  }
  return g;
}

void check_close(const Spatial& a, const Spatial& b, double tol) {
  for (int k = 0; k < 6; ++k) CHECK(a[k] == doctest::Approx(b[k]).epsilon(tol).scale(1.0));
}

const Vec3 kComP(0.05, -0.02, 0.01), kComC(-0.03, 0.04, 0.02);
const Transform kQp = pose(0.1, 0.2, 0.5, 1, 2, 3, 0.4), kQc = pose(0.4, 0.1, 0.6, -1, 0.5, 2, 1.1);
const Transform kXp = pose(0.3, -0.1, 0.1, 0, 1, 0, 0.3), kXc = pose(-0.05, 0.02, 0.0, 1, 1, 0, -0.2);
const Vec3 kAxis = Vec3(0.2, 1.0, 0.1).normalized();

struct Frames {
  Transform X_wp, X_wc;
  Vec3 r_p, r_c, pos_p, pos_c;
};
Frames frames(const Transform& qp, const Transform& qc) {
  const Transform X_wp = qp * kXp, X_wc = qc * kXc;
  return {X_wp, X_wc, X_wp.p - qp.point(kComP), X_wc.p - qc.point(kComC), X_wp.p, X_wc.p};
}

}  // namespace

TEST_CASE("revolute joint rows: J matches d(error/dt)/du") {
  const Frames f0 = frames(kQp, kQc);
  for (int k = 0; k < 5; ++k) {
    CAPTURE(k);
    const JointRow row = revolute_row(k, f0.X_wp, f0.X_wc, f0.r_p, f0.r_c, f0.pos_p, f0.pos_c, kAxis);
    const Spatial dc = fd([&](const Spatial& u) {
      const Frames f = frames(kQp, integrate_pose(u, kQc, kComC, kDt));
      return revolute_row(k, f.X_wp, f.X_wc, f.r_p, f.r_c, f.pos_p, f.pos_c, kAxis).error / kDt;
    });
    const Spatial dp = fd([&](const Spatial& u) {
      const Frames f = frames(integrate_pose(u, kQp, kComP, kDt), kQc);
      return revolute_row(k, f.X_wp, f.X_wc, f.r_p, f.r_c, f.pos_p, f.pos_c, kAxis).error / kDt;
    });
    check_close(row.Jc, dc, 1e-5);
    check_close(row.Jp, dp, 1e-5);
  }
}

TEST_CASE("revolute velocity control: J matches d(residual)/du, effort cap bounds the error") {
  const Frames f = frames(kQp, kQc);
  auto h = [&](const Spatial& up, const Spatial& uc, double effort) {
    return revolute_control(f.X_wp, f.X_wc, kAxis, up, uc, JointMode::TargetVelocity, 2.0, 100.0, 0.0,
                            effort, 0.0, kDt).h;
  };
  const ControlRow row = revolute_control(f.X_wp, f.X_wc, kAxis, Spatial::Zero(), Spatial::Zero(),
                                          JointMode::TargetVelocity, 2.0, 100.0, 0.0, 0.0, 0.0, kDt);
  check_close(row.Jc, fd([&](const Spatial& u) { return h(Spatial::Zero(), u, 0.0); }), 1e-6);
  check_close(row.Jp, fd([&](const Spatial& u) { return h(u, Spatial::Zero(), 0.0); }), 1e-6);
  CHECK(row.alpha == doctest::Approx(1.0 / (kDt * 100.0)));
  // error = 0 - 2 = -2 rad/s; an effort limit of 50 Nm with ke = 100 caps it at -0.5.
  CHECK(h(Spatial::Zero(), Spatial::Zero(), 50.0) == doctest::Approx(-0.5));
}

namespace {
BodyRef body(int index, const Transform& q, const Vec3& com) {
  BodyRef b;
  b.index = index;
  b.pose = b.pose_prev = q;
  b.inv_mass = 1.0 / 3.0;
  b.inv_inertia_prev = detail::world_inertia(q.q, Vec3(1 / 0.1, 1 / 0.2, 1 / 0.15).asDiagonal());
  b.com = com;
  return b;
}
Contact contact() {
  Contact c;
  c.shape0 = 0;
  c.shape1 = 1;
  c.point0 = Vec3(0.1, -0.05, -0.2);
  c.point1 = Vec3(0.02, 0.1, 0.03);
  c.normal = Vec3(0.1, -0.2, 1.0).normalized();
  c.thickness0 = 0.05;
  c.thickness1 = 0.01;
  return c;
}
}  // namespace

TEST_CASE("contact normal: Ĵ matches d(h_n)/du on both bodies") {
  const BodyRef b0 = body(0, kQc, kComC), b1 = body(1, kQp, kComP);
  const Contact c = contact();
  for (double lambda : {0.0, 30.0}) {
    CAPTURE(lambda);
    const NormalRow row = contact_normal(b0, b1, c, lambda, kDt, 1e-6, 1e-8, 1.0);
    auto h0 = [&](const Spatial& u) {
      BodyRef b = b0;
      b.pose = integrate_pose(u, b0.pose_prev, b0.com, kDt);
      return contact_normal(b, b1, c, lambda, kDt, 1e-6, 1e-8, 1.0).h;
    };
    auto h1 = [&](const Spatial& u) {
      BodyRef b = b1;
      b.pose = integrate_pose(u, b1.pose_prev, b1.com, kDt);
      return contact_normal(b0, b, c, lambda, kDt, 1e-6, 1e-8, 1.0).h;
    };
    check_close(row.J0, fd(h0), 1e-4);
    check_close(row.J1, fd(h1), 1e-4);
  }
}

TEST_CASE("friction: J matches d(h_f)/du; frames are orthonormal") {
  BodyRef b0 = body(0, kQc, kComC), b1 = body(1, kQp, kComP);
  const Contact c = contact();
  Shape s0, s1;
  s0.mu = 0.7;
  s1.mu = 0.5;
  for (bool aniso : {false, true}) {
    CAPTURE(aniso);
    if (aniso) {
      s0.friction_axis_local = Vec3(0, 1, 0);
      s0.mu_perp = 0.4;
    }
    const FrictionFrame f = friction_frame(c.normal, s0, b0, s1, b1);
    CHECK(f.t1.norm() == doctest::Approx(1.0));
    CHECK(f.t2.norm() == doctest::Approx(1.0));
    CHECK(f.t1.dot(c.normal) == doctest::Approx(0.0).scale(1.0));
    CHECK(f.t2.dot(c.normal) == doctest::Approx(0.0).scale(1.0));
    CHECK(f.t1.dot(f.t2) == doctest::Approx(0.0).scale(1.0));
    CHECK((f.mu_x == f.mu_y) == !aniso);

    // With zero friction force the residual is v_t, linear in u.
    const FrictionRows rows = friction_rows(b0, b1, c, f, Vec2::Zero(), Vec2::Zero(), 10.0, Vec2::Zero(),
                                            0.5, kDt, 1e-6);
    for (int axis = 0; axis < 2; ++axis) {
      auto h = [&](int side) {
        return fd([&, side](const Spatial& u) {
          BodyRef a = b0, b = b1;
          (side == 0 ? a : b).vel = u;
          return friction_rows(a, b, c, f, Vec2::Zero(), Vec2::Zero(), 10.0, Vec2::Zero(), 0.5, kDt, 1e-6)
              .h[axis];
        });
      };
      check_close(axis == 0 ? rows.J1_0 : rows.J2_0, h(0), 1e-6);
      check_close(axis == 0 ? rows.J1_1 : rows.J2_1, h(1), 1e-6);
    }
  }
}

TEST_CASE("friction weight: sliding contact saturates the Coulomb cone") {
  // Fixed point of v + w λ = 0 for a contact sliding at 1 m/s under λ_n = 10 N, μ = 0.5:
  // the friction force must converge to μ λ_n = 5 N (the cone-bound fix).
  const double mu = 0.5, lambda_n = 10.0, v = 1.0, precond = 0.3;
  double lambda_t = 0.0;
  for (int it = 0; it < 200; ++it) {
    const Vec2 w = friction_weight(mu, mu, Vec2(v, 0), Vec2(lambda_t, 0), lambda_n, kDt, precond);
    lambda_t = -v / w.x();
  }
  CHECK(std::abs(lambda_t) == doctest::Approx(mu * lambda_n).epsilon(1e-3));
}

TEST_CASE("PCR converges to the direct solution on an SPD system") {
  Eigen::MatrixXd B = Eigen::MatrixXd::Random(12, 12);
  const Eigen::MatrixXd A = B * B.transpose() + Eigen::MatrixXd::Identity(12, 12);
  const Eigen::VectorXd b = Eigen::VectorXd::Random(12);
  const Eigen::VectorXd x_pcr = solve_pcr(A, b, 200, 1e-12, 1e-14);
  const Eigen::VectorXd x_direct = solve_direct(A, b);
  CHECK((x_pcr - x_direct).norm() / x_direct.norm() < 1e-8);
}
