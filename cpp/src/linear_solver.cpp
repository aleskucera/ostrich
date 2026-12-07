#include "linear_solver.hpp"

#include <algorithm>

namespace ostrich_cpu::detail {

namespace {
constexpr double kFltMin = 1.1754944e-38;  // the Warp solver's denormal guard (pcr_solver.py:13)
constexpr double kJacobiEps = 1e-6;        // preconditioner.py:50, on top of the regularisation in A
}  // namespace

Eigen::VectorXd solve_pcr(const Eigen::MatrixXd& A, const Eigen::VectorXd& b, int max_iters, double tol,
                          double atol) {
  const Eigen::Index n = b.size();
  Eigen::VectorXd x = Eigen::VectorXd::Zero(n);
  if (n == 0) return x;
  const Eigen::VectorXd P = (A.diagonal().array() + kJacobiEps).inverse().matrix();

  Eigen::VectorXd r = b;
  Eigen::VectorXd z = P.cwiseProduct(r);
  Eigen::VectorXd Az = A * z;
  Eigen::VectorXd p = z, Ap = Az;
  double rho = z.dot(Az);
  const double stop_sq = std::max(atol * atol, tol * tol * b.squaredNorm());

  for (int it = 0; it < max_iters; ++it) {
    const double rho_old = rho;
    const Eigen::VectorXd y = P.cwiseProduct(Ap);
    const double yAp = y.dot(Ap);
    const double alpha = yAp > kFltMin ? rho_old / yAp : 0.0;
    x += alpha * p;
    r -= alpha * Ap;
    z -= alpha * y;
    Az = A * z;
    rho = z.dot(Az);
    const double beta = rho_old > kFltMin ? rho / rho_old : 0.0;
    p = z + beta * p;
    Ap = Az + beta * Ap;
    if (r.squaredNorm() <= stop_sq) break;
  }
  return x;
}

Eigen::VectorXd solve_direct(const Eigen::MatrixXd& A, const Eigen::VectorXd& b) {
  if (b.size() == 0) return Eigen::VectorXd();
  return A.ldlt().solve(b);
}

}  // namespace ostrich_cpu::detail
