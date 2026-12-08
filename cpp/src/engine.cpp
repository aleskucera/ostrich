#include "ostrich_cpu/engine.hpp"

#include <algorithm>
#include <stdexcept>

#include "constraints.hpp"
#include "linear_solver.hpp"

namespace ostrich_cpu {

using detail::BodyRef;

namespace {

int joint_row_count(JointType t) {
  switch (t) {
    case JointType::Revolute:
    case JointType::Prismatic:
      return 5;
    case JointType::Ball:
      return 3;
    case JointType::Fixed:
    case JointType::D6:
      return 6;
    case JointType::Distance:
      return 1;
    default:
      return 0;
  }
}

// World pose, lever arm (joint origin minus COM) and joint origin of a joint frame (joint_kinematics.py:5-26).
struct JointFrame {
  Transform X_w;
  Vec3 r, pos;
};
JointFrame joint_frame(const Transform& body_q, const Vec3& com, const Transform& X_local) {
  const Transform X_w = body_q * X_local;
  return {X_w, X_w.p - body_q.point(com), X_w.p};
}

}  // namespace

Engine::Engine(Model model, EngineConfig config) : model_(std::move(model)), config_(config) {
  int joint_rows = 0, control_rows = 0;
  for (const Joint& j : model_.joints) {
    const int n = joint_row_count(j.type);
    joint_row_offset_.push_back(n > 0 ? joint_rows : -1);
    joint_rows += n;
    const bool has_control = (j.type == JointType::Revolute || j.type == JointType::Prismatic) &&
                             j.mode != JointMode::None;
    control_row_offset_.push_back(has_control ? control_rows : -1);
    control_rows += has_control ? 1 : 0;
  }
  layout_.joint = joint_rows;
  layout_.control = control_rows;
}

StepInfo Engine::step(const State& in_ref, const Control& control, const std::vector<Contact>& contacts,
                      double dt, State& out) {
  const State in = in_ref;  // `out` may alias `in`
  const int nb = static_cast<int>(model_.bodies.size());
  if (static_cast<int>(in.body_q.size()) != nb || static_cast<int>(in.body_qd.size()) != nb ||
      static_cast<int>(in.body_f.size()) != nb)
    throw std::invalid_argument("state size does not match the model");
  for (const Contact& c : contacts)
    if (c.shape0 < 0 || c.shape1 < 0 || c.shape0 >= static_cast<int>(model_.shapes.size()) ||
        c.shape1 >= static_cast<int>(model_.shapes.size()))
      throw std::invalid_argument("contact shape index out of range");

  prev_ = &in;
  control_ = &control;
  contacts_ = &contacts;
  dt_ = dt;
  layout_.contacts = static_cast<int>(contacts.size());
  const int n = layout_.total();

  // Iterate 0: start-of-step pose and velocity, zero constraint forces (spec §5.1).
  q_ = in.body_q;
  u_ = in.body_qd;
  inv_inertia_prev_.resize(nb);  // constant through the step
  for (int i = 0; i < nb; ++i)
    inv_inertia_prev_[i] = detail::world_inertia(in.body_q[i].q, model_.bodies[i].inv_inertia);
  lambda_ = Eigen::VectorXd::Zero(n);
  friction_w_.assign(contacts.size(), Vec2::Zero());

  struct Iterate {
    std::vector<Transform> q;
    std::vector<Spatial> u;
    Eigen::VectorXd lambda, residual;
    double energy;
  };
  std::vector<Iterate> history;
  const double atol_sq = config_.nr_atol * config_.nr_atol;

  for (int k = 0; k < config_.nr_max_iters; ++k) {
    lambda_prev_ = lambda_;
    assemble(true);
    solve_linear();
    for (int i = 0; i < nb; ++i) {
      u_[i] += du_[i];
      q_[i] = detail::integrate_pose(u_[i], in.body_q[i], model_.bodies[i].com, dt);
    }
    lambda_ += dlambda_;
    assemble(false);
    Eigen::VectorXd R = stack_residual();
    const double E = R.squaredNorm();
    history.push_back({q_, u_, lambda_, std::move(R), E});
    if (E <= atol_sq && k + 1 >= config_.nr_min_iters) break;
  }

  // Best-iterate selection (spec §5.3).
  const int n_it = static_cast<int>(history.size());
  int chosen = n_it - 1;
  if (n_it > config_.nr_min_iters) {
    chosen = config_.nr_min_iters;
    for (int s = config_.nr_min_iters + 1; s < n_it; ++s)
      if (history[s].energy < history[chosen].energy) chosen = s;
  }
  Iterate& best = history[chosen];
  lambda_ = std::move(best.lambda);
  residual_ = std::move(best.residual);

  out.body_q = std::move(best.q);
  out.body_qd = std::move(best.u);
  out.body_f = in.body_f;
  prev_ = nullptr;
  control_ = nullptr;
  contacts_ = nullptr;
  StepInfo info{n_it, chosen, best.energy, {}};
  for (const Iterate& it : history) info.residual_sq_history.push_back(it.energy);
  return info;
}

void Engine::assemble(bool linear_system) {
  const int nb = static_cast<int>(model_.bodies.size());
  const double dt = dt_;
  const State& prev = *prev_;
  const std::vector<Contact>& contacts = *contacts_;
  const int n = layout_.total();
  rows_.assign(n, Row{});
  h_c_ = Eigen::VectorXd::Zero(n);

  // Dynamics (spec §3.1).
  h_d_.resize(nb);
  const double gyro = config_.gyro ? 1.0 : 0.0;
  for (int i = 0; i < nb; ++i) {
    const Body& b = model_.bodies[i];
    const Mat3 I_w = detail::world_inertia(q_[i].q, b.inertia);
    const Vec3 w = bottom(u_[i]);
    const Spatial f_g = spatial(b.mass * model_.gravity, Vec3::Zero());
    const Spatial f_gyro = spatial(Vec3::Zero(), -gyro * w.cross(I_w * w));
    h_d_[i] = detail::spatial_momentum(b.mass, I_w, u_[i] - prev.body_qd[i]) -
              (prev.body_f[i] + f_g + f_gyro) * dt;
  }
  auto add_force = [&](int body, const Spatial& J, double lambda) {
    if (body >= 0) h_d_[body] -= J * lambda * dt;
  };
  auto set_row = [&](int idx, int a, int b, const Spatial& Ja, const Spatial& Jb, double C) {
    rows_[idx] = {a, b, Ja, Jb, C, true};
  };

  // Joints (spec §3.3) and control (spec §3.7).
  for (size_t j = 0; j < model_.joints.size(); ++j) {
    const Joint& joint = model_.joints[j];
    if (!joint.enabled) continue;
    const int p = joint.parent, c = joint.child;
    const JointFrame fc = joint_frame(q_[c], model_.bodies[c].com, joint.X_c);
    const JointFrame fp = p >= 0 ? joint_frame(q_[p], model_.bodies[p].com, joint.X_p)
                                 : joint_frame(Transform{}, Vec3::Zero(), joint.X_p);

    if (joint.type == JointType::Revolute) {
      const double kappa = joint.compliance >= 0.0 ? joint.compliance : config_.joint_compliance;
      const int off = layout_.joint_offset() + joint_row_offset_[j];
      for (int k = 0; k < 5; ++k) {
        const detail::JointRow row =
            detail::revolute_row(k, fp.X_w, fc.X_w, fp.r, fc.r, fp.pos, fc.pos, joint.axis);
        const double lambda = lambda_[off + k];
        add_force(p, row.Jp, lambda);
        add_force(c, row.Jc, lambda);
        h_c_[off + k] = (row.error + kappa * lambda) / dt;
        set_row(off + k, p, c, row.Jp, row.Jc, kappa / (dt * dt));
      }
    }

    if (control_row_offset_[j] >= 0 && joint.type == JointType::Revolute) {
      const int idx = layout_.control_offset() + control_row_offset_[j];
      const double target = joint.mode == JointMode::TargetPosition
                                ? control_->joint_target_pos[joint.qd_start]
                                : control_->joint_target_vel[joint.qd_start];
      const Spatial u_p = p >= 0 ? u_[p] : Spatial::Zero();
      const double lambda = lambda_[idx];
      const detail::ControlRow row =
          detail::revolute_control(fp.X_w, fc.X_w, joint.axis, u_p, u_[c], joint.mode, target,
                                   joint.target_ke, joint.target_kd, joint.effort_limit, lambda, dt);
      add_force(p, row.Jp, lambda);
      add_force(c, row.Jc, lambda);
      h_c_[idx] = row.h;
      set_row(idx, p, c, row.Jp, row.Jc, row.alpha);
    }
  }

  // Contacts (spec §3.4, §3.5).
  auto body_ref = [&](int body) {
    BodyRef r;
    if (body < 0) return r;
    const Body& b = model_.bodies[body];
    r.index = body;
    r.pose = q_[body];
    r.pose_prev = prev.body_q[body];
    r.vel = u_[body];
    r.inv_mass = b.inv_mass;
    r.inv_inertia_prev = inv_inertia_prev_[body];
    r.com = b.com;
    return r;
  };
  const int no = layout_.normal_offset(), fo = layout_.friction_offset();
  for (size_t i = 0; i < contacts.size(); ++i) {
    const Contact& ct = contacts[i];
    const Shape& s0 = model_.shapes[ct.shape0];
    const Shape& s1 = model_.shapes[ct.shape1];
    const BodyRef b0 = body_ref(s0.body), b1 = body_ref(s1.body);

    const double lambda_n = lambda_[no + i];
    const detail::NormalRow nr =
        detail::contact_normal(b0, b1, ct, lambda_n, dt, config_.contact_compliance,
                               config_.contact_fb_eps_sq, config_.contact_fb_alpha);
    add_force(b0.index, nr.J0, lambda_n);
    add_force(b1.index, nr.J1, lambda_n);
    h_c_[no + i] = nr.h;
    set_row(no + i, b0.index, b1.index, nr.J0, nr.J1, nr.C);

    const int f1 = fo + 2 * static_cast<int>(i), f2 = f1 + 1;
    const double lambda_n_prev = lambda_prev_[no + i];
    if (std::max(s0.mu, s1.mu) * lambda_n_prev <= config_.friction_load_gate) {
      // Gated: rows inactive, residual 0, friction_w untouched.
      if (linear_system) lambda_[f1] = lambda_[f2] = 0.0;
      continue;
    }
    const detail::FrictionFrame frame = detail::friction_frame(ct.normal, s0, b0, s1, b1);
    const Vec2 lambda_t(lambda_[f1], lambda_[f2]);
    const Vec2 lambda_t_prev(lambda_prev_[f1], lambda_prev_[f2]);
    const detail::FrictionRows fr =
        detail::friction_rows(b0, b1, ct, frame, lambda_t, lambda_t_prev, lambda_n_prev,
                              friction_w_[i], config_.w_relaxation, dt, config_.friction_compliance);
    friction_w_[i] = fr.w_used;
    if (b0.index >= 0) h_d_[b0.index] -= dt * (fr.J1_0 * lambda_t.x() + fr.J2_0 * lambda_t.y());
    if (b1.index >= 0) h_d_[b1.index] -= dt * (fr.J1_1 * lambda_t.x() + fr.J2_1 * lambda_t.y());
    h_c_[f1] = fr.h.x();
    h_c_[f2] = fr.h.y();
    set_row(f1, b0.index, b1.index, fr.J1_0, fr.J1_1, fr.C.x());
    set_row(f2, b0.index, b1.index, fr.J2_0, fr.J2_1, fr.C.y());
  }
}

void Engine::solve_linear() {
  const int nb = static_cast<int>(model_.bodies.size());
  const int n = layout_.total();
  const double dt = dt_;

  // Inverse mass blocks at the iterate pose (spec §4.1).
  std::vector<Mat3> I_inv(nb);
  for (int i = 0; i < nb; ++i)
    I_inv[i] = detail::world_inertia(q_[i].q, model_.bodies[i].inv_inertia);
  auto minv = [&](int i, const Spatial& v) {
    return detail::spatial_momentum(model_.bodies[i].inv_mass, I_inv[i], v);
  };

  std::vector<int> active;
  for (int r = 0; r < n; ++r)
    if (rows_[r].active) active.push_back(r);
  const int m = static_cast<int>(active.size());

  // Per active row: the bodies' M⁻¹ Ĵᵀ columns, the diagonal compliance and the right-hand side.
  std::vector<Spatial> minv_h(nb);
  for (int i = 0; i < nb; ++i) minv_h[i] = minv(i, h_d_[i]);
  std::vector<Spatial> minv_a(m, Spatial::Zero()), minv_b(m, Spatial::Zero());
  Eigen::VectorXd diag(m), b(m);
  for (int a = 0; a < m; ++a) {
    const Row& row = rows_[active[a]];
    double jmh = 0.0;
    if (row.body_a >= 0) {
      minv_a[a] = minv(row.body_a, row.Ja);
      jmh += row.Ja.dot(minv_h[row.body_a]);
    }
    if (row.body_b >= 0) {
      minv_b[a] = minv(row.body_b, row.Jb);
      jmh += row.Jb.dot(minv_h[row.body_b]);
    }
    diag[a] = row.C + config_.regularization;
    b[a] = (jmh - h_c_[active[a]]) / dt;
  }

  Eigen::VectorXd x;
  if (config_.linear_solver == LinearSolver::Direct) {
    // Dense A = Ĵ M⁻¹ Ĵᵀ + diag for the factorization.
    Eigen::MatrixXd J = Eigen::MatrixXd::Zero(m, 6 * nb), MinvJt = Eigen::MatrixXd::Zero(6 * nb, m);
    for (int a = 0; a < m; ++a) {
      const Row& row = rows_[active[a]];
      if (row.body_a >= 0) {
        J.block<1, 6>(a, 6 * row.body_a) += row.Ja.transpose();
        MinvJt.block<6, 1>(6 * row.body_a, a) += minv_a[a];
      }
      if (row.body_b >= 0) {
        J.block<1, 6>(a, 6 * row.body_b) += row.Jb.transpose();
        MinvJt.block<6, 1>(6 * row.body_b, a) += minv_b[a];
      }
    }
    Eigen::MatrixXd A = J * MinvJt;
    A.diagonal() += diag;
    x = detail::solve_direct(A, b);
  } else {
    // A v = diag v + Ĵ (M⁻¹ Ĵᵀ v), row by row: each row touches at most two bodies, so this costs
    // O(rows) where the dense product costs O(rows²).
    Eigen::VectorXd diagonal = diag;
    for (int a = 0; a < m; ++a) {
      const Row& row = rows_[active[a]];
      if (row.body_a >= 0) diagonal[a] += row.Ja.dot(minv_a[a]);
      if (row.body_b >= 0) diagonal[a] += row.Jb.dot(minv_b[a]);
      if (row.body_a >= 0 && row.body_a == row.body_b) diagonal[a] += row.Ja.dot(minv_b[a]) + row.Jb.dot(minv_a[a]);
    }
    std::vector<Spatial> w(nb);
    const auto apply = [&](const Eigen::VectorXd& v) -> Eigen::VectorXd {
      std::fill(w.begin(), w.end(), Spatial::Zero());
      for (int a = 0; a < m; ++a) {
        const Row& row = rows_[active[a]];
        if (row.body_a >= 0) w[row.body_a] += minv_a[a] * v[a];
        if (row.body_b >= 0) w[row.body_b] += minv_b[a] * v[a];
      }
      Eigen::VectorXd out = diag.cwiseProduct(v);
      for (int a = 0; a < m; ++a) {
        const Row& row = rows_[active[a]];
        if (row.body_a >= 0) out[a] += row.Ja.dot(w[row.body_a]);
        if (row.body_b >= 0) out[a] += row.Jb.dot(w[row.body_b]);
      }
      return out;
    };
    x = detail::solve_pcr(diagonal, apply, b, config_.linear_max_iters, config_.linear_tol, config_.linear_atol);
  }

  dlambda_ = Eigen::VectorXd::Zero(n);
  for (int a = 0; a < m; ++a) dlambda_[active[a]] = x[a];

  // Back-substitution Δu = M⁻¹(dt Ĵᵀ Δλ − h_d) (spec §4.6).
  std::vector<Spatial> Jt_x(nb, Spatial::Zero());
  for (int a = 0; a < m; ++a) {
    const Row& row = rows_[active[a]];
    if (row.body_a >= 0) Jt_x[row.body_a] += row.Ja * x[a];
    if (row.body_b >= 0) Jt_x[row.body_b] += row.Jb * x[a];
  }
  du_.resize(nb);
  for (int i = 0; i < nb; ++i) du_[i] = minv(i, dt * Jt_x[i] - h_d_[i]);
}

Eigen::VectorXd Engine::stack_residual() const {
  const int nb = static_cast<int>(model_.bodies.size());
  Eigen::VectorXd R(6 * nb + h_c_.size());
  for (int i = 0; i < nb; ++i) R.segment<6>(6 * i) = h_d_[i];
  R.tail(h_c_.size()) = h_c_;
  return R;
}

}  // namespace ostrich_cpu
