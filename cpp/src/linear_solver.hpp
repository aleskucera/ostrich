#pragma once

#include <Eigen/Dense>
#include <algorithm>

namespace ostrich_cpu::detail {

// Jacobi-preconditioned conjugate residual from x0 = 0, step for step as optim/pcr_solver.py
// (spec §4.4-4.5): returns the last iterate after at most `max_iters` iterations. The matrix is
// given by its diagonal and `apply(v)` = A v, so it never has to be formed.
template <class Apply>
Eigen::VectorXd solve_pcr(const Eigen::VectorXd& diagonal, Apply&& apply, const Eigen::VectorXd& b,
                          int max_iters, double tol, double atol) {
  constexpr double kFltMin = 1.1754944e-38;  // the Warp solver's denormal guard (pcr_solver.py:13)
  constexpr double kJacobiEps = 1e-6;        // preconditioner.py:50, on top of the regularisation in A
  const Eigen::Index n = b.size();
  Eigen::VectorXd x = Eigen::VectorXd::Zero(n);
  if (n == 0) return x;
  const Eigen::VectorXd P = (diagonal.array() + kJacobiEps).inverse().matrix();

  Eigen::VectorXd r = b;
  Eigen::VectorXd z = P.cwiseProduct(r);
  Eigen::VectorXd Az = apply(z);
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
    Az = apply(z);
    rho = z.dot(Az);
    const double beta = rho_old > kFltMin ? rho / rho_old : 0.0;
    p = z + beta * p;
    Ap = Az + beta * Ap;
    if (r.squaredNorm() <= stop_sq) break;
  }
  return x;
}

// The same with a dense matrix.
Eigen::VectorXd solve_pcr(const Eigen::MatrixXd& A, const Eigen::VectorXd& b, int max_iters, double tol,
                          double atol);

// Dense LDLT of the symmetric positive definite Schur complement.
Eigen::VectorXd solve_direct(const Eigen::MatrixXd& A, const Eigen::VectorXd& b);

}  // namespace ostrich_cpu::detail
