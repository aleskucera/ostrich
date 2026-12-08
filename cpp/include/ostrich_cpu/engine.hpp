#pragma once

#include <vector>

#include <Eigen/Dense>

#include "ostrich_cpu/model.hpp"

namespace ostrich_cpu {

enum class LinearSolver {
  Pcr,     // Jacobi-preconditioned conjugate residual, as the Warp engine (parity mode)
  Direct,  // dense LDLT of the Schur complement
};

// Mirrors the OstrichEngineConfig subset that the forward step uses. Defaults are the dataclass
// defaults of the Warp engine (see docs/forward_step_spec.md §7).
struct EngineConfig {
  int nr_max_iters = 16;
  int nr_min_iters = 2;  // nr.backtrack_min_iter: also the first iterate eligible for selection
  double nr_atol = 1e-3;
  double w_relaxation = 0.5;

  LinearSolver linear_solver = LinearSolver::Pcr;
  int linear_max_iters = 16;
  double linear_tol = 1e-5;
  double linear_atol = 1e-5;
  double regularization = 1e-6;

  double joint_compliance = 1e-5;
  double contact_compliance = 1e-6;
  double friction_compliance = 1e-6;
  double contact_fb_eps_sq = 1e-8;
  double contact_fb_alpha = 1.0;
  double friction_load_gate = 1e-6;
  bool gyro = true;
};

struct StepInfo {
  int iterations = 0;      // Newton iterations run
  int chosen = 0;          // index of the selected iterate (0-based, iterate k+1 = slot k)
  double residual_sq = 0;  // ||R||^2 of the selected iterate
  std::vector<double> residual_sq_history;  // ||R||^2 of every iterate, in order
};

// Constraint-row layout, same order as the Warp engine:
// [joint rows | control rows | contact normal rows | friction rows (t1, t2 interleaved per contact)].
struct RowLayout {
  int joint = 0;
  int control = 0;
  int contacts = 0;
  int joint_offset() const { return 0; }
  int control_offset() const { return joint; }
  int normal_offset() const { return joint + control; }
  int friction_offset() const { return joint + control + contacts; }
  int total() const { return joint + control + 3 * contacts; }
};

class Engine {
 public:
  explicit Engine(Model model, EngineConfig config = {});

  // One time step. `out` may alias `in`.
  StepInfo step(const State& in, const Control& control, const std::vector<Contact>& contacts,
                double dt, State& out);

  const Model& model() const { return model_; }
  const EngineConfig& config() const { return config_; }

  // Constraint forces and residual of the selected iterate of the last step.
  const RowLayout& layout() const { return layout_; }
  const Eigen::VectorXd& lambda() const { return lambda_; }
  const Eigen::VectorXd& residual() const { return residual_; }

 private:
  struct Row {
    int body_a = -1, body_b = -1;
    Spatial Ja = Spatial::Zero(), Jb = Spatial::Zero();
    double C = 0.0;
    bool active = false;
  };

  // Evaluates h_d and all rows at (q_, u_, lambda_) with lambda_prev_. Advances friction_w_.
  // When `linear_system` is true it also applies the Warp linear-system side effect: the forces
  // of gated friction rows are set to zero.
  void assemble(bool linear_system);
  void solve_linear();  // fills dlambda_ and du_
  Eigen::VectorXd stack_residual() const;

  Model model_;
  EngineConfig config_;
  RowLayout layout_;
  std::vector<int> joint_row_offset_;    // per joint, -1 if no rows
  std::vector<int> control_row_offset_;  // per joint, -1 if no control row

  // Per-step inputs.
  const State* prev_ = nullptr;
  const Control* control_ = nullptr;
  const std::vector<Contact>* contacts_ = nullptr;
  double dt_ = 0.0;

  // Iterate and work buffers.
  std::vector<Transform> q_;
  std::vector<Spatial> u_;
  Eigen::VectorXd lambda_, lambda_prev_, dlambda_, residual_;
  std::vector<Vec2> friction_w_;
  std::vector<Spatial> h_d_, du_;
  std::vector<Mat3> inv_inertia_prev_;  // world inverse inertia at the start-of-step poses
  Eigen::VectorXd h_c_;
  std::vector<Row> rows_;
};

}  // namespace ostrich_cpu
