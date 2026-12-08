#include <fstream>
#include <sstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

#include "ostrich_cpu/model.hpp"
#include "mesh.hpp"

namespace ostrich_cpu {

namespace {

using nlohmann::json;

Vec3 vec3(const json& j) { return Vec3(j.at(0), j.at(1), j.at(2)); }

Mat3 mat3(const json& j) {  // row-major, 9 numbers
  Mat3 m;
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) m(r, c) = j.at(3 * r + c);
  return m;
}

Transform transform(const json& j) {  // [px, py, pz, qx, qy, qz, qw] as warp.transform
  Transform t;
  t.p = Vec3(j.at(0), j.at(1), j.at(2));
  t.q = Quat(j.at(6).get<double>(), j.at(3).get<double>(), j.at(4).get<double>(), j.at(5).get<double>());
  return t;
}

Spatial spatial6(const json& j) {
  Spatial s;
  for (int i = 0; i < 6; ++i) s[i] = j.at(i);
  return s;
}

}  // namespace

Model parse_model(const std::string& json_text) {
  const json j = json::parse(json_text);
  if (j.at("format") != "ostrich_cpu_model" || j.at("version") != 1)
    throw std::runtime_error("not an ostrich_cpu model file (format/version)");

  Model m;
  m.gravity = vec3(j.at("gravity"));
  m.dof_count = j.at("dof_count");

  for (const auto& b : j.at("bodies")) {
    Body body;
    body.mass = b.at("mass");
    body.inv_mass = b.at("inv_mass");
    body.inertia = mat3(b.at("inertia"));
    body.inv_inertia = mat3(b.at("inv_inertia"));
    body.com = vec3(b.at("com"));
    m.bodies.push_back(body);
  }

  const int nb = static_cast<int>(m.bodies.size());
  for (const auto& jj : j.at("joints")) {
    Joint joint;
    joint.type = static_cast<JointType>(jj.at("type").get<int>());
    joint.parent = jj.at("parent");
    joint.child = jj.at("child");
    joint.X_p = transform(jj.at("X_p"));
    joint.X_c = transform(jj.at("X_c"));
    joint.axis = vec3(jj.at("axis"));
    joint.qd_start = jj.at("qd_start");
    joint.mode = static_cast<JointMode>(jj.at("mode").get<int>());
    joint.target_ke = jj.at("target_ke");
    joint.target_kd = jj.at("target_kd");
    joint.effort_limit = jj.at("effort_limit");
    joint.compliance = jj.at("compliance");
    joint.enabled = jj.at("enabled");
    if (joint.child < 0 || joint.child >= nb || joint.parent >= nb)
      throw std::runtime_error("joint body index out of range");
    switch (joint.type) {
      case JointType::Free:
      case JointType::Revolute:
        break;
      default:
        throw std::runtime_error("joint type " + std::to_string(static_cast<int>(joint.type)) +
                                 " is not supported yet (free and revolute only)");
    }
    m.joints.push_back(joint);
  }

  for (const auto& s : j.at("shapes")) {
    Shape shape;
    shape.body = s.at("body");
    shape.type = s.at("type");
    shape.X = transform(s.at("X"));
    shape.scale = vec3(s.at("scale"));
    shape.margin = s.at("margin");
    shape.gap = s.at("gap");
    shape.mu = s.at("mu");
    shape.mu_perp = s.at("mu_perp");
    shape.friction_axis_local = vec3(s.at("friction_axis_local"));
    if (s.contains("mesh")) {
      shape.mesh = s.at("mesh");
      shape.aabb_lower = vec3(s.at("aabb_lower"));
      shape.aabb_upper = vec3(s.at("aabb_upper"));
      shape.voxel_resolution = s.at("voxel_resolution").get<std::array<int, 3>>();
    }
    if (shape.body >= nb) throw std::runtime_error("shape body index out of range");
    m.shapes.push_back(shape);
  }

  for (const auto& jm : j.value("meshes", nlohmann::json::array())) {
    TriMesh mesh;
    for (const auto& v : jm.at("vertices")) mesh.vertices.push_back(vec3(v));
    const int nv = static_cast<int>(mesh.vertices.size());
    for (const auto& t : jm.at("indices")) {
      const auto tri = t.get<std::array<int, 3>>();
      for (int i : tri)
        if (i < 0 || i >= nv) throw std::runtime_error("mesh vertex index out of range");
      mesh.triangles.push_back(tri);
    }
    build_bvh(mesh);
    m.meshes.push_back(std::move(mesh));
  }
  for (const auto& shape : m.shapes)
    if ((shape.mesh >= 0 && shape.type != geo::kMesh) || shape.mesh >= static_cast<int>(m.meshes.size()))
      throw std::runtime_error("invalid mesh index");

  const int ns = static_cast<int>(m.shapes.size());
  for (const auto& pr : j.at("contact_pairs")) {
    const std::array<int, 2> pair{pr.at(0).get<int>(), pr.at(1).get<int>()};
    if (pair[0] < 0 || pair[0] >= ns || pair[1] < 0 || pair[1] >= ns)
      throw std::runtime_error("contact pair shape index out of range");
    for (int s : pair)  // visual-only meshes are exported without their triangles
      if (m.shapes[s].type == geo::kMesh && m.shapes[s].mesh < 0)
        throw std::runtime_error("mesh shape in a contact pair without mesh data");
    m.contact_pairs.push_back(pair);
  }

  const auto& st = j.at("initial_state");
  for (const auto& q : st.at("body_q")) m.initial_state.body_q.push_back(transform(q));
  for (const auto& qd : st.at("body_qd")) m.initial_state.body_qd.push_back(spatial6(qd));
  if (static_cast<int>(m.initial_state.body_q.size()) != nb ||
      static_cast<int>(m.initial_state.body_qd.size()) != nb)
    throw std::runtime_error("initial_state size does not match the body count");
  m.initial_state.body_f.assign(nb, Spatial::Zero());
  return m;
}

Model load_model(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return parse_model(ss.str());
}

State Model::state() const {
  State s = initial_state;
  s.body_f.assign(bodies.size(), Spatial::Zero());
  return s;
}

Control Model::control() const {
  Control c;
  c.joint_target_pos.assign(dof_count, 0.0);
  c.joint_target_vel.assign(dof_count, 0.0);
  return c;
}

}  // namespace ostrich_cpu
