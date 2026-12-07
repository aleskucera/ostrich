#pragma once

#include <Eigen/Dense>

namespace ostrich_cpu::detail {

// Jacobi-preconditioned conjugate residual from x0 = 0, step for step as optim/pcr_solver.py
// (spec §4.4-4.5): returns the last iterate after at most `max_iters` iterations.
Eigen::VectorXd solve_pcr(const Eigen::MatrixXd& A, const Eigen::VectorXd& b, int max_iters, double tol,
                          double atol);

// Dense LDLT of the symmetric positive definite Schur complement.
Eigen::VectorXd solve_direct(const Eigen::MatrixXd& A, const Eigen::VectorXd& b);

}  // namespace ostrich_cpu::detail
