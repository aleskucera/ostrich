// Per-row physics of the Ostrich forward step. Each function mirrors one Warp core function;
// section numbers refer to docs/forward_step_spec.md.
#pragma once

#include <utility>

#include "ostrich_cpu/model.hpp"

namespace ostrich_cpu::detail {

Mat3 world_inertia(const Quat& q, const Mat3& inertia_body);                // R I Rᵀ
Spatial spatial_momentum(double mass, const Mat3& inertia, const Spatial& v);  // [m v; I ω]
std::pair<Vec3, Vec3> orthogonal_basis(const Vec3& a);                       // §3.6

// §3.2: pose after one step of length dt with velocity u from the start-of-step pose.
Transform integrate_pose(const Spatial& u, const Transform& pose_prev, const Vec3& com, double dt);

// Kinematic data of one body at the poses the rows need; a static side (index -1) is identity
// with zero inverse mass and inertia.
struct BodyRef {
  int index = -1;
  Transform pose;       // iterate pose
  Transform pose_prev;  // start-of-step pose
  Spatial vel = Spatial::Zero();
  double inv_mass = 0.0;
  Mat3 inv_inertia_prev = Mat3::Zero();  // world inverse inertia at pose_prev
  Vec3 com = Vec3::Zero();
};

// J M⁻¹ Jᵀ with world inverse inertia at the bodies' start-of-step poses.
double effective_mass(const BodyRef& b0, const BodyRef& b1, const Spatial& J0, const Spatial& J1);

// §3.3: revolute joint row k (0..4). Returns (J_parent, J_child, error).
struct JointRow {
  Spatial Jp, Jc;
  double error;
};
JointRow revolute_row(int k, const Transform& X_wp, const Transform& X_wc, const Vec3& r_p,
                      const Vec3& r_c, const Vec3& pos_p, const Vec3& pos_c, const Vec3& axis_local);

// §3.7: revolute control row in velocity or position mode.
struct ControlRow {
  Spatial Jp, Jc;
  double h;      // residual e + α λ dt
  double alpha;  // stored compliance
};
ControlRow revolute_control(const Transform& X_wp, const Transform& X_wc, const Vec3& axis_local,
                            const Spatial& u_p, const Spatial& u_c, JointMode mode, double target,
                            double ke, double kd, double effort_limit, double lambda, double dt);

// §3.4: contact normal row.
struct NormalRow {
  Spatial J0, J1;  // FB-scaled Jacobians Ĵ
  double h;        // φ / dt
  double C;        // (∂φ/∂λ + κ_n) / dt²
};
NormalRow contact_normal(const BodyRef& b0, const BodyRef& b1, const Contact& c, double lambda_n,
                         double dt, double compliance, double fb_eps_sq, double fb_alpha);

// §3.5.2: tangent frame and per-axis friction coefficients.
struct FrictionFrame {
  Vec3 t1, t2;
  double mu_x, mu_y;
};
FrictionFrame friction_frame(const Vec3& n, const Shape& s0, const BodyRef& b0, const Shape& s1,
                             const BodyRef& b1);

// §3.5.5: raw friction weights (w_x, w_y) from the lagged fixed point.
Vec2 friction_weight(double mu_x, double mu_y, const Vec2& v_t, const Vec2& lambda_t_prev,
                     double lambda_n_prev, double dt, double precond);

// §3.5.3-3.5.7: both friction rows of a contact.
struct FrictionRows {
  Spatial J1_0, J2_0, J1_1, J2_1;  // (t1, t2) rows on body 0 and body 1
  Vec2 h;                          // v_t + w λ_t
  Vec2 C;                          // w / dt + κ_f
  Vec2 w_used;                     // relaxed weight, written back to friction_w
};
FrictionRows friction_rows(const BodyRef& b0, const BodyRef& b1, const Contact& c,
                           const FrictionFrame& frame, const Vec2& lambda_t, const Vec2& lambda_t_prev,
                           double lambda_n_prev, const Vec2& w_prev, double w_relax, double dt,
                           double compliance);

}  // namespace ostrich_cpu::detail
