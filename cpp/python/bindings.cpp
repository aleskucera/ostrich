// Python module `_ostrich_cpu`: a thin NumPy interface for parity tests and experiments.
// Arrays use the Warp layouts: body_q (n, 7) [p, q_xyzw], body_qd and body_f (n, 6) [lin, ang].
#include <nanobind/nanobind.h>
#include <nanobind/eigen/dense.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <chrono>

#include "ostrich_cpu/collision.hpp"
#include "ostrich_cpu/engine.hpp"

namespace nb = nanobind;
using namespace ostrich_cpu;

namespace {

using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

std::vector<Transform> to_poses(const RowMat& q) {
  if (q.cols() != 7) throw std::invalid_argument("body_q must have shape (n, 7)");
  std::vector<Transform> out(q.rows());
  for (Eigen::Index i = 0; i < q.rows(); ++i) {
    out[i].p = q.row(i).head<3>().transpose();
    out[i].q = Quat(q(i, 6), q(i, 3), q(i, 4), q(i, 5));
  }
  return out;
}

std::vector<Spatial> to_spatial(const RowMat& v, const char* name) {
  if (v.cols() != 6) throw std::invalid_argument(std::string(name) + " must have shape (n, 6)");
  std::vector<Spatial> out(v.rows());
  for (Eigen::Index i = 0; i < v.rows(); ++i) out[i] = v.row(i).transpose();
  return out;
}

RowMat from_poses(const std::vector<Transform>& q) {
  RowMat out(q.size(), 7);
  for (size_t i = 0; i < q.size(); ++i)
    out.row(i) << q[i].p.transpose(), q[i].q.x(), q[i].q.y(), q[i].q.z(), q[i].q.w();
  return out;
}

RowMat from_spatial(const std::vector<Spatial>& v) {
  RowMat out(v.size(), 6);
  for (size_t i = 0; i < v.size(); ++i) out.row(i) = v[i].transpose();
  return out;
}

std::vector<Contact> to_contacts(const Eigen::VectorXi& shape0, const Eigen::VectorXi& shape1,
                                 const RowMat& point0, const RowMat& point1, const RowMat& normal,
                                 const Eigen::VectorXd& thickness0, const Eigen::VectorXd& thickness1) {
  const Eigen::Index n = shape0.size();
  if (shape1.size() != n || point0.rows() != n || point1.rows() != n || normal.rows() != n ||
      thickness0.size() != n || thickness1.size() != n)
    throw std::invalid_argument("contact arrays must all have the same length");
  std::vector<Contact> out(n);
  for (Eigen::Index i = 0; i < n; ++i) {
    out[i].shape0 = shape0[i];
    out[i].shape1 = shape1[i];
    out[i].point0 = point0.row(i).transpose();
    out[i].point1 = point1.row(i).transpose();
    out[i].normal = normal.row(i).transpose();
    out[i].thickness0 = thickness0[i];
    out[i].thickness1 = thickness1[i];
  }
  return out;
}

}  // namespace

NB_MODULE(_ostrich_cpu, m) {
  m.doc() = "C++ CPU implementation of the Ostrich engine";

  nb::enum_<LinearSolver>(m, "LinearSolver")
      .value("PCR", LinearSolver::Pcr)
      .value("DIRECT", LinearSolver::Direct);

  nb::class_<EngineConfig>(m, "EngineConfig")
      .def(nb::init<>())
      .def_rw("nr_max_iters", &EngineConfig::nr_max_iters)
      .def_rw("nr_min_iters", &EngineConfig::nr_min_iters)
      .def_rw("nr_atol", &EngineConfig::nr_atol)
      .def_rw("w_relaxation", &EngineConfig::w_relaxation)
      .def_rw("linear_solver", &EngineConfig::linear_solver)
      .def_rw("linear_max_iters", &EngineConfig::linear_max_iters)
      .def_rw("linear_tol", &EngineConfig::linear_tol)
      .def_rw("linear_atol", &EngineConfig::linear_atol)
      .def_rw("regularization", &EngineConfig::regularization)
      .def_rw("joint_compliance", &EngineConfig::joint_compliance)
      .def_rw("contact_compliance", &EngineConfig::contact_compliance)
      .def_rw("friction_compliance", &EngineConfig::friction_compliance)
      .def_rw("contact_fb_eps_sq", &EngineConfig::contact_fb_eps_sq)
      .def_rw("contact_fb_alpha", &EngineConfig::contact_fb_alpha)
      .def_rw("friction_load_gate", &EngineConfig::friction_load_gate)
      .def_rw("gyro", &EngineConfig::gyro);

  nb::class_<Model>(m, "Model")
      .def_prop_ro("body_count", [](const Model& md) { return md.bodies.size(); })
      .def_prop_ro("joint_count", [](const Model& md) { return md.joints.size(); })
      .def_prop_ro("shape_count", [](const Model& md) { return md.shapes.size(); })
      .def_ro("dof_count", &Model::dof_count);
  m.def("load_model", &load_model);
  m.def(
      "collide",
      [](const Model& md, const RowMat& body_q, int max_per_pair) {
        const auto cs = collide(md, to_poses(body_q), CollisionConfig{max_per_pair});
        const Eigen::Index n = static_cast<Eigen::Index>(cs.size());
        Eigen::VectorXi s0(n), s1(n);
        RowMat p0(n, 3), p1(n, 3), nrm(n, 3);
        Eigen::VectorXd t0(n), t1(n);
        for (Eigen::Index i = 0; i < n; ++i) {
          s0[i] = cs[i].shape0;
          s1[i] = cs[i].shape1;
          p0.row(i) = cs[i].point0.transpose();
          p1.row(i) = cs[i].point1.transpose();
          nrm.row(i) = cs[i].normal.transpose();
          t0[i] = cs[i].thickness0;
          t1[i] = cs[i].thickness1;
        }
        nb::dict d;  // copy: the locals die on return
        d["shape0"] = nb::cast(s0, nb::rv_policy::copy);
        d["shape1"] = nb::cast(s1, nb::rv_policy::copy);
        d["point0"] = nb::cast(p0, nb::rv_policy::copy);
        d["point1"] = nb::cast(p1, nb::rv_policy::copy);
        d["normal"] = nb::cast(nrm, nb::rv_policy::copy);
        d["thickness0"] = nb::cast(t0, nb::rv_policy::copy);
        d["thickness1"] = nb::cast(t1, nb::rv_policy::copy);
        return d;
      },
      nb::arg("model"), nb::arg("body_q"), nb::arg("max_per_pair") = 8,
      "Contacts at poses body_q, as keyword arguments for Engine.step (shape0, ..., thickness1).");
  m.def("parse_model", &parse_model);

  nb::class_<Engine>(m, "Engine")
      .def(nb::init<Model, EngineConfig>(), nb::arg("model"), nb::arg("config") = EngineConfig{})
      .def(
          "step",
          [](Engine& e, const RowMat& body_q, const RowMat& body_qd, const RowMat& body_f,
             const Eigen::VectorXd& target_pos, const Eigen::VectorXd& target_vel,
             const Eigen::VectorXi& shape0, const Eigen::VectorXi& shape1, const RowMat& point0,
             const RowMat& point1, const RowMat& normal, const Eigen::VectorXd& thickness0,
             const Eigen::VectorXd& thickness1, double dt) {
            State in;
            in.body_q = to_poses(body_q);
            in.body_qd = to_spatial(body_qd, "body_qd");
            in.body_f = to_spatial(body_f, "body_f");
            Control c;
            c.joint_target_pos.assign(target_pos.data(), target_pos.data() + target_pos.size());
            c.joint_target_vel.assign(target_vel.data(), target_vel.data() + target_vel.size());
            if (static_cast<int>(c.joint_target_vel.size()) != e.model().dof_count ||
                static_cast<int>(c.joint_target_pos.size()) != e.model().dof_count)
              throw std::invalid_argument("joint targets must have length dof_count");
            const auto contacts = to_contacts(shape0, shape1, point0, point1, normal, thickness0, thickness1);
            State out;
            const StepInfo info = e.step(in, c, contacts, dt, out);
            return nb::make_tuple(from_poses(out.body_q), from_spatial(out.body_qd), info.iterations,
                                  info.chosen, info.residual_sq_history);
          },
          nb::arg("body_q"), nb::arg("body_qd"), nb::arg("body_f"), nb::arg("target_pos"),
          nb::arg("target_vel"), nb::arg("shape0"), nb::arg("shape1"), nb::arg("point0"),
          nb::arg("point1"), nb::arg("normal"), nb::arg("thickness0"), nb::arg("thickness1"),
          nb::arg("dt"),
          "One step. Returns (body_q, body_qd, iterations, chosen_iterate, residual_sq_history).")
      .def(
          "time_step",
          [](Engine& e, const RowMat& body_q, const RowMat& body_qd, const RowMat& body_f,
             const Eigen::VectorXd& target_pos, const Eigen::VectorXd& target_vel,
             const Eigen::VectorXi& shape0, const Eigen::VectorXi& shape1, const RowMat& point0,
             const RowMat& point1, const RowMat& normal, const Eigen::VectorXd& thickness0,
             const Eigen::VectorXd& thickness1, double dt, int repeats) {
            State in;
            in.body_q = to_poses(body_q);
            in.body_qd = to_spatial(body_qd, "body_qd");
            in.body_f = to_spatial(body_f, "body_f");
            Control c;
            c.joint_target_pos.assign(target_pos.data(), target_pos.data() + target_pos.size());
            c.joint_target_vel.assign(target_vel.data(), target_vel.data() + target_vel.size());
            const auto contacts = to_contacts(shape0, shape1, point0, point1, normal, thickness0, thickness1);
            State out;
            nb::gil_scoped_release release;
            const auto t0 = std::chrono::steady_clock::now();
            for (int k = 0; k < repeats; ++k) e.step(in, c, contacts, dt, out);
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / repeats;
          },
          nb::arg("body_q"), nb::arg("body_qd"), nb::arg("body_f"), nb::arg("target_pos"),
          nb::arg("target_vel"), nb::arg("shape0"), nb::arg("shape1"), nb::arg("point0"),
          nb::arg("point1"), nb::arg("normal"), nb::arg("thickness0"), nb::arg("thickness1"),
          nb::arg("dt"), nb::arg("repeats"),
          "Mean wall time in seconds of `repeats` identical steps (benchmarking).")
      .def_prop_ro("constraint_force", [](const Engine& e) { return e.lambda(); })
      .def_prop_ro("residual", [](const Engine& e) { return e.residual(); })
      .def_prop_ro("row_layout", [](const Engine& e) {
        const RowLayout& l = e.layout();
        return nb::make_tuple(l.joint, l.control, l.contacts);
      });
}
