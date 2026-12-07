#include "constraints.hpp"

#include <algorithm>
#include <cmath>

namespace ostrich_cpu::detail {

Mat3 world_inertia(const Quat& q, const Mat3& inertia_body) {
  const Mat3 R = q.toRotationMatrix();
  return R * inertia_body * R.transpose();
}

Spatial spatial_momentum(double mass, const Mat3& inertia, const Spatial& v) {
  return spatial(mass * top(v), inertia * bottom(v));
}

std::pair<Vec3, Vec3> orthogonal_basis(const Vec3& a) {
  Vec3 v;
  if (std::abs(a.x()) <= std::abs(a.y()) && std::abs(a.x()) <= std::abs(a.z()))
    v = Vec3::UnitX();
  else if (std::abs(a.y()) <= std::abs(a.z()))
    v = Vec3::UnitY();
  else
    v = Vec3::UnitZ();
  const Vec3 b1 = a.cross(v).normalized();
  return {b1, a.cross(b1)};
}

Transform integrate_pose(const Spatial& u, const Transform& pose_prev, const Vec3& com, double dt) {
  const Quat& r = pose_prev.q;
  const Vec3 x_com = pose_prev.p + r * com + dt * top(u);
  const Vec3 w = bottom(u);
  const double s = 0.5 * dt;
  // (dt/2) [0, ω] ⊗ r, written out as in kinematic_mapping.G_matvec
  Quat r_new(r.w() + s * (-r.x() * w.x() - r.y() * w.y() - r.z() * w.z()),
             r.x() + s * (r.w() * w.x() + r.z() * w.y() - r.y() * w.z()),
             r.y() + s * (-r.z() * w.x() + r.w() * w.y() + r.x() * w.z()),
             r.z() + s * (r.y() * w.x() - r.x() * w.y() + r.w() * w.z()));
  r_new.normalize();
  return {x_com - r_new * com, r_new};
}

double effective_mass(const BodyRef& b0, const BodyRef& b1, const Spatial& J0, const Spatial& J1) {
  double val = 0.0;
  if (b0.index >= 0)
    val += J0.dot(spatial_momentum(b0.inv_mass, world_inertia(b0.pose_prev.q, b0.inv_inertia_body), J0));
  if (b1.index >= 0)
    val += J1.dot(spatial_momentum(b1.inv_mass, world_inertia(b1.pose_prev.q, b1.inv_inertia_body), J1));
  return val;
}

JointRow revolute_row(int k, const Transform& X_wp, const Transform& X_wc, const Vec3& r_p,
                      const Vec3& r_c, const Vec3& pos_p, const Vec3& pos_c, const Vec3& axis_local) {
  if (k < 3) {  // linear, along world axis e_k
    const Vec3 e = Vec3::Unit(k);
    return {spatial(-e, -r_p.cross(e)), spatial(e, r_c.cross(e)), (pos_c - pos_p)[k]};
  }
  const auto [b1, b2] = orthogonal_basis(axis_local);
  const Vec3 a_c = X_wc.q * axis_local;
  const Vec3 beta_p = X_wp.q * (k == 3 ? b1 : b2);
  const Vec3 rho = a_c.cross(beta_p);
  return {spatial(Vec3::Zero(), -rho), spatial(Vec3::Zero(), rho), a_c.dot(beta_p)};
}

ControlRow revolute_control(const Transform& X_wp, const Transform& X_wc, const Vec3& axis_local,
                            const Spatial& u_p, const Spatial& u_c, JointMode mode, double target,
                            double ke, double kd, double effort_limit, double lambda, double dt) {
  const Vec3 axis_w = X_wp.q * axis_local;
  double error = 0.0, alpha = 0.0;
  if (mode == JointMode::TargetPosition) {
    const Quat q_rel = X_wp.q.inverse() * X_wc.q;
    const double angle = 2.0 * std::atan2(q_rel.vec().dot(axis_local), q_rel.w());
    const double shifted = angle - target + M_PI;
    error = (shifted - 2.0 * M_PI * std::floor(shifted / (2.0 * M_PI)) - M_PI) / dt;
    const double denom = dt * dt * ke + dt * kd;
    alpha = denom > 1e-6 ? 1.0 / denom : 1e8;
  } else if (mode == JointMode::TargetVelocity) {
    error = (bottom(u_c) - bottom(u_p)).dot(axis_w) - target;
    if (effort_limit > 0.0 && ke > 1e-6) {
      const double lim = effort_limit / ke;
      error = std::clamp(error, -lim, lim);
    }
    const double denom = dt * ke;
    alpha = denom > 1e-6 ? 1.0 / denom : 1e8;
  }
  return {spatial(Vec3::Zero(), -axis_w), spatial(Vec3::Zero(), axis_w), error + alpha * lambda * dt,
          alpha};
}

NormalRow contact_normal(const BodyRef& b0, const BodyRef& b1, const Contact& c, double lambda_n,
                         double dt, double compliance, double fb_eps_sq, double fb_alpha) {
  const Vec3& n = c.normal;
  // Jacobians at the start-of-step poses
  const Vec3 p0_prev = b0.pose_prev.point(c.point0) - c.thickness0 * n;
  const Vec3 p1_prev = b1.pose_prev.point(c.point1) + c.thickness1 * n;
  Spatial J0 = Spatial::Zero(), J1 = Spatial::Zero();
  if (b0.index >= 0) J0 = spatial(n, (p0_prev - b0.pose_prev.point(b0.com)).cross(n));
  if (b1.index >= 0) J1 = spatial(-n, (p1_prev - b1.pose_prev.point(b1.com)).cross(-n));

  // Gap at the iterate poses
  const Vec3 p0 = b0.pose.point(c.point0) - c.thickness0 * n;
  const Vec3 p1 = b1.pose.point(c.point1) + c.thickness1 * n;
  const double signed_dist = n.dot(p0 - p1);

  // Scaled, smoothed Fischer-Burmeister (§3.4.4)
  const double beta = dt * dt * effective_mass(b0, b1, J0, J1);
  const double A = fb_alpha * signed_dist, B = beta * lambda_n;
  const double rho = std::sqrt(A * A + B * B + fb_eps_sq);
  const double phi = A + B - rho;
  const double dphi_da = fb_alpha * (1.0 - A / rho);
  const double dphi_dl = beta * (1.0 - B / rho);

  return {dphi_da * J0, dphi_da * J1, phi / dt, (dphi_dl + compliance) / (dt * dt)};
}

FrictionFrame friction_frame(const Vec3& n, const Shape& s0, const BodyRef& b0, const Shape& s1,
                             const BodyRef& b1) {
  const bool aniso0 = s0.friction_axis_local.squaredNorm() > 1e-6 && b0.index >= 0;
  const bool aniso1 = s1.friction_axis_local.squaredNorm() > 1e-6 && b1.index >= 0;
  if (!aniso0 && !aniso1) {
    const auto [t1, t2] = orthogonal_basis(n);
    const double mu = (s0.mu + s1.mu) * 0.5;
    return {t1, t2, mu, mu};
  }
  const Shape& sa = aniso0 ? s0 : s1;
  const Shape& so = aniso0 ? s1 : s0;
  const BodyRef& ba = aniso0 ? b0 : b1;
  const Vec3 axis_world = ba.pose_prev.q * sa.friction_axis_local;
  const double mu_along = sa.mu;
  const double mu_perp = sa.mu_perp >= 0.0 ? sa.mu_perp : sa.mu;
  const Vec3 axis_tan = axis_world - axis_world.dot(n) * n;
  const double tan_len2 = axis_tan.squaredNorm();
  if (tan_len2 < 1e-8) {
    const auto [t1, t2] = orthogonal_basis(n);
    const double mu = (mu_along + so.mu) * 0.5;
    return {t1, t2, mu, mu};
  }
  const Vec3 t1 = axis_tan / std::sqrt(tan_len2);
  return {t1, n.cross(t1), (mu_along + so.mu) * 0.5, (mu_perp + so.mu) * 0.5};
}

namespace {
// FB₀(a, b; 1, r) = a + r b − √(a² + r² b²), no smoothing (complementarity.py:4-19)
double fb(double a, double b, double r) { return a + r * b - std::sqrt(a * a + r * r * b * b); }
}  // namespace

Vec2 friction_weight(double mu_x, double mu_y, const Vec2& v_t, const Vec2& lambda_t_prev,
                     double lambda_n_prev, double dt, double precond) {
  const double eps = 1e-8;
  const double r = precond;
  const double denom_eps = 1e-6 * dt;
  // Isotropic and anisotropic branches are a hard switch on exact equality: do not merge them.
  if (mu_x == mu_y) {
    const Vec2 d = v_t * dt;
    const double d_norm = std::sqrt(d.dot(d) + eps);
    const double raw = (lambda_t_prev * dt).norm();
    const double limit = mu_x * lambda_n_prev * dt;
    const double clamped = std::min(raw, limit);
    const double phi = fb(d_norm, limit - clamped, r);
    const double w = std::clamp(r * ((d_norm - phi) / (r * clamped + phi + denom_eps)), 0.0, 1e5);
    return {w, w};
  }
  const double mux = std::max(mu_x, 1e-6), muy = std::max(mu_y, 1e-6);
  const Vec2 d = v_t * dt;
  const double dx = mux * d.x(), dy = muy * d.y();
  const double d_norm = std::sqrt(dx * dx + dy * dy + eps);
  const double fx = lambda_t_prev.x() * dt / mux, fy = lambda_t_prev.y() * dt / muy;
  const double raw = std::sqrt(fx * fx + fy * fy);
  const double limit = lambda_n_prev * dt;
  const double clamped = std::min(raw, limit);
  const double phi = fb(d_norm, limit - clamped, r);
  const double w = std::clamp(r * ((d_norm - phi) / (r * clamped + phi + denom_eps)), 0.0, 1e5);
  return {w / (mux * mux), w / (muy * muy)};
}

FrictionRows friction_rows(const BodyRef& b0, const BodyRef& b1, const Contact& c,
                           const FrictionFrame& f, const Vec2& lambda_t, const Vec2& lambda_t_prev,
                           double lambda_n_prev, const Vec2& w_prev, double w_relax, double dt,
                           double compliance) {
  const Vec3& n = c.normal;
  FrictionRows out;
  out.J1_0 = out.J2_0 = out.J1_1 = out.J2_1 = Spatial::Zero();
  if (b0.index >= 0) {
    const Vec3 r0 = b0.pose_prev.point(c.point0) - c.thickness0 * n - b0.pose_prev.point(b0.com);
    out.J1_0 = spatial(f.t1, r0.cross(f.t1));
    out.J2_0 = spatial(f.t2, r0.cross(f.t2));
  }
  if (b1.index >= 0) {
    const Vec3 r1 = b1.pose_prev.point(c.point1) + c.thickness1 * n - b1.pose_prev.point(b1.com);
    out.J1_1 = spatial(-f.t1, -r1.cross(f.t1));
    out.J2_1 = spatial(-f.t2, -r1.cross(f.t2));
  }
  const double precond = 0.5 * (effective_mass(b0, b1, out.J1_0, out.J1_1) +
                                effective_mass(b0, b1, out.J2_0, out.J2_1));
  const Vec2 v_t(out.J1_0.dot(b0.vel) + out.J1_1.dot(b1.vel), out.J2_0.dot(b0.vel) + out.J2_1.dot(b1.vel));
  const Vec2 w_raw = friction_weight(f.mu_x, f.mu_y, v_t, lambda_t_prev, lambda_n_prev, dt, precond);
  out.w_used = (1.0 - w_relax) * w_prev + w_relax * w_raw;
  out.h = v_t + out.w_used.cwiseProduct(lambda_t);
  out.C = out.w_used / dt + Vec2::Constant(compliance);
  return out;
}

}  // namespace ostrich_cpu::detail
