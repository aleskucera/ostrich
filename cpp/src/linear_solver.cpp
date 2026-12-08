#include "linear_solver.hpp"

namespace ostrich_cpu::detail {

Eigen::VectorXd solve_pcr(const Eigen::MatrixXd& A, const Eigen::VectorXd& b, int max_iters, double tol,
                          double atol) {
  return solve_pcr(
      A.diagonal(), [&](const Eigen::VectorXd& v) -> Eigen::VectorXd { return A * v; }, b, max_iters, tol, atol);
}

Eigen::VectorXd solve_direct(const Eigen::MatrixXd& A, const Eigen::VectorXd& b) {
  if (b.size() == 0) return Eigen::VectorXd();
  return A.ldlt().solve(b);
}

}  // namespace ostrich_cpu::detail
