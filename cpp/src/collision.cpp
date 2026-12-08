#include "ostrich_cpu/collision.hpp"

#include "convex.hpp"
#include "mesh.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace ostrich_cpu {
namespace {

// collision_primitive.py: CYLINDER_FLAT_MODE_DEG
const double kCylinderFlatModeCos = std::cos(22.5 * M_PI / 180.0);

// Up to four contact candidates of one shape pair, before the gap check.
struct Candidates {
  int count = 0;
  double dist[4];
  Vec3 pos[4];  // midpoint between the two surfaces
  void add(double d, const Vec3& p) {
    dist[count] = d;
    pos[count] = p;
    ++count;
  }
};

// collide_plane_sphere
Candidates plane_sphere(const Vec3& n, const Vec3& plane_pos, const Vec3& center, double radius) {
  Candidates c;
  const double d = (center - plane_pos).dot(n) - radius;
  c.add(d, center - n * (radius + 0.5 * d));
  return c;
}

// collide_plane_box: the (up to) four deepest corners within `margin` of the plane, in the order
// Newton keeps them.
Candidates plane_box(const Vec3& n, const Vec3& plane_pos, const Vec3& center, const Mat3& R,
                     const Vec3& half, double margin) {
  Candidates c;
  const double center_dist = (center - plane_pos).dot(n);
  int worst = 0;
  for (int i = 0; i < 8; ++i) {
    const Vec3 local((i & 1) ? half.x() : -half.x(), (i & 2) ? half.y() : -half.y(),
                     (i & 4) ? half.z() : -half.z());
    const Vec3 corner = R * local;
    const double d = center_dist + n.dot(corner);
    if (d > margin) continue;
    const Vec3 p = corner + center - 0.5 * n * d;
    if (c.count < 4) {
      if (c.count == 0 || d > c.dist[worst]) worst = c.count;
      c.add(d, p);
    } else if (d < c.dist[worst]) {
      c.dist[worst] = d;
      c.pos[worst] = p;
      worst = 0;
      for (int k = 1; k < 4; ++k)
        if (c.dist[k] > c.dist[worst]) worst = k;
    }
  }
  return c;
}

// collide_plane_cylinder: deepest rim point, then either a world-anchored tripod on the near cap
// (near upright) or the rolling set (two side generators and the cap rim point facing the plane),
// each kept only if it is not within 1% of the size of the deepest point.
Candidates plane_cylinder(const Vec3& n, const Vec3& plane_pos, const Vec3& center, Vec3 axis,
                          double radius, double half_height) {
  Candidates c;
  double dot_na = n.dot(axis);
  if (dot_na > 0.0) {
    axis = -axis;
    dot_na = -dot_na;
  }
  const Vec3 cap_center = center + axis * half_height;

  Vec3 perp_align = -n + axis * dot_na;
  const double align_len_sq = perp_align.squaredNorm();
  const bool has_align = align_len_sq > 1e-10;
  if (has_align) perp_align *= 1.0 / std::sqrt(align_len_sq);

  Vec3 ref(1.0, 0.0, 0.0);
  if (std::abs(axis.dot(ref)) > 0.9) ref = Vec3(0.0, 1.0, 0.0);
  const Vec3 perp_fixed = (ref - axis * axis.dot(ref)).normalized();

  const bool flat_mode = -dot_na >= kCylinderFlatModeCos;
  const Vec3 deepest_perp = has_align ? perp_align : perp_fixed;
  const Vec3 deepest_pt = cap_center + deepest_perp * radius;
  const double deepest_d = (deepest_pt - plane_pos).dot(n);
  const Vec3 deepest_pos = deepest_pt - n * (deepest_d * 0.5);
  c.add(deepest_d, deepest_pos);

  const double merge = 0.01 * std::max(radius, half_height);
  const auto try_add = [&](const Vec3& pt) {
    const double d = (pt - plane_pos).dot(n);
    const Vec3 pos = pt - n * (d * 0.5);
    if (c.count < 4 && (pos - deepest_pos).squaredNorm() > merge * merge) c.add(d, pos);
  };

  if (flat_mode) {
    const Vec3 u = perp_fixed * radius;
    const Vec3 v = axis.cross(perp_fixed) * radius;
    const double c120 = -0.5, s120 = 0.8660254;
    try_add(cap_center + u);
    try_add(cap_center + c120 * u + s120 * v);
    try_add(cap_center + c120 * u - s120 * v);
  } else {
    const Vec3 u = deepest_perp * radius;
    const Vec3 v = axis.cross(deepest_perp) * radius;
    try_add(center + axis * half_height + u);
    try_add(center - axis * half_height + u);
    const Vec3 pt_pos_v = cap_center + v, pt_neg_v = cap_center - v;
    const double d_pos_v = (pt_pos_v - plane_pos).dot(n), d_neg_v = (pt_neg_v - plane_pos).dot(n);
    try_add(d_pos_v <= d_neg_v ? pt_pos_v : pt_neg_v);
  }
  return c;
}

Transform shape_world(const Model& m, const std::vector<Transform>& body_q, int s) {
  const Shape& sh = m.shapes[s];
  return sh.body < 0 ? sh.X : body_q[sh.body] * sh.X;
}

// Radius of a sphere around the shape origin that contains the shape; infinite if unknown.
double bounding_radius(const Model& m, const Shape& s) {
  const Vec3& k = s.scale;
  switch (s.type) {
    case geo::kMesh: return m.meshes[s.mesh].bounding_radius * k.cwiseAbs().maxCoeff();
    case geo::kSphere: return k.x();
    case geo::kBox: return k.norm();
    case geo::kCylinder:
    case geo::kCone: return std::hypot(k.x(), k.y());
    case geo::kCapsule: return k.x() + k.y();
    case geo::kEllipsoid: return k.maxCoeff();
    default: return std::numeric_limits<double>::infinity();
  }
}

Transform body_pose(const Model& m, const std::vector<Transform>& body_q, int s) {
  const int b = m.shapes[s].body;
  return b < 0 ? Transform{} : body_q[b];
}

Vec3 to_body(const Transform& X, const Vec3& x) { return X.q.conjugate() * (x - X.p); }

// collision/fps.py: per (body0, body1) pair, seed with the deepest contact, then repeatedly add
// the contact farthest (by midpoint) from those already kept. Kept contacts stay in input order.
std::vector<Contact> reduce_fps(const Model& m, const std::vector<Transform>& body_q,
                                const std::vector<Contact>& in, int K) {
  const size_t n = in.size();
  std::vector<int> b0(n), b1(n);
  std::vector<double> depth(n);
  std::vector<Vec3> mid(n);
  for (size_t i = 0; i < n; ++i) {
    const Contact& c = in[i];
    b0[i] = m.shapes[c.shape0].body;
    b1[i] = m.shapes[c.shape1].body;
    const Vec3 pa = body_pose(m, body_q, c.shape0).point(c.point0) - c.thickness0 * c.normal;
    const Vec3 pb = body_pose(m, body_q, c.shape1).point(c.point1) + c.thickness1 * c.normal;
    depth[i] = c.normal.dot(pb - pa);
    mid[i] = 0.5 * (pa + pb);
  }
  std::vector<char> keep(n, 0), done(n, 0);
  std::vector<size_t> group;
  for (size_t lead = 0; lead < n; ++lead) {
    if (done[lead]) continue;
    group.clear();
    for (size_t j = lead; j < n; ++j)
      if (b0[j] == b0[lead] && b1[j] == b1[lead]) {
        group.push_back(j);
        done[j] = 1;
      }
    size_t seed = group[0];  // strict '>' keeps the smallest index on ties
    for (size_t j : group)
      if (depth[j] > depth[seed]) seed = j;
    keep[seed] = 1;
    for (int picked = 1; picked < K; ++picked) {
      long best = -1;
      double best_d = -1.0;
      for (size_t j : group) {
        if (keep[j]) continue;
        double dmin = 1e30;
        for (size_t k : group)
          if (keep[k]) dmin = std::min(dmin, (mid[j] - mid[k]).squaredNorm());
        if (dmin > best_d) {
          best_d = dmin;
          best = static_cast<long>(j);
        }
      }
      if (best < 0) break;
      keep[best] = 1;
    }
  }
  std::vector<Contact> out;
  for (size_t i = 0; i < n; ++i)
    if (keep[i]) out.push_back(in[i]);
  return out;
}

}  // namespace

std::vector<Contact> collide(const Model& m, const std::vector<Transform>& body_q,
                             const CollisionConfig& config) {
  std::vector<Contact> contacts;
  for (auto [a, b] : m.contact_pairs) {
    if (m.shapes[a].type > m.shapes[b].type) std::swap(a, b);  // Newton orders pairs by type
    if (m.shapes[b].type == geo::kMesh) std::swap(a, b);       // except that a mesh comes first
    const Shape& sa = m.shapes[a];
    const Shape& sb = m.shapes[b];
    const Transform Xa = shape_world(m, body_q, a), Xb = shape_world(m, body_q, b);
    const Transform Ba = body_pose(m, body_q, a), Bb = body_pose(m, body_q, b);
    const double gap_sum = sa.gap + sb.gap;

    // write_contact: surface points on each shape (centre -+ half the distance along the normal,
    // pushed out by radius_eff), thickness = radius_eff + margin; dropped beyond the gap.
    const auto write = [&](const Vec3& center, const Vec3& normal_ab, double dist, double radius_b) {
      if (dist - sa.margin - sb.margin > gap_sum) return;
      const Vec3 n = normal_ab.normalized();
      Contact c;
      c.shape0 = a;
      c.shape1 = b;
      c.point0 = to_body(Ba, center - n * (0.5 * dist));
      c.point1 = to_body(Bb, center + n * (0.5 * dist + radius_b));
      c.normal = -n;  // Ostrich: from shape 1 towards shape 0
      c.thickness0 = sa.margin;
      c.thickness1 = radius_b + sb.margin;
      contacts.push_back(c);
    };

    const bool infinite_plane = sa.type == geo::kPlane && sa.scale.x() == 0.0 && sa.scale.y() == 0.0;
    if (infinite_plane &&
        (sb.type == geo::kSphere || sb.type == geo::kBox || sb.type == geo::kCylinder)) {
      const Vec3 n = Xa.q * Vec3::UnitZ();  // from shape a (the plane) into shape b
      double radius_b = 0.0;  // Newton's radius_eff: spheres are their centre plus a radius
      Candidates cand;
      if (sb.type == geo::kSphere) {
        radius_b = sb.scale.x();
        cand = plane_sphere(n, Xa.p, Xb.p, radius_b);
      } else if (sb.type == geo::kBox) {
        cand = plane_box(n, Xa.p, Xb.p, Xb.q.toRotationMatrix(), sb.scale, gap_sum);
      } else {
        cand = plane_cylinder(n, Xa.p, Xb.p, Xb.q * Vec3::UnitZ(), sb.scale.x(), sb.scale.y());
      }
      for (int k = 0; k < cand.count; ++k) write(cand.pos[k], n, cand.dist[k], radius_b);
      continue;
    }

    // Bounding spheres farther apart than the gaps: no contact, as in Newton's broad phase.
    const double reach = bounding_radius(m, sa) + bounding_radius(m, sb) + sa.margin + sb.margin + gap_sum;
    if ((Xa.p - Xb.p).norm() > reach) continue;

    if (sa.type == geo::kMesh && convex::supported(sb.type)) {
      for (const auto& c : mesh::collide(m.meshes[sa.mesh], sa, Xa, {sb.type, sb.scale}, Xb, gap_sum,
                                         sa.margin + sb.margin))
        write(c.center, c.normal, c.distance, 0.0);
      continue;
    }
    if (convex::supported(sa.type) && convex::supported(sb.type)) {
      const double margin_sum = sa.margin + sb.margin;
      for (const auto& c : convex::collide({sa.type, sa.scale}, Xa, {sb.type, sb.scale}, Xb, margin_sum,
                                           gap_sum + margin_sum))
        write(c.center, c.normal, c.distance, 0.0);
      continue;
    }
    throw std::runtime_error("collision between shape types " + std::to_string(sa.type) + " and " +
                             std::to_string(sb.type) +
                             " came within contact range; supported: infinite plane vs sphere, box "
                             "and cylinder, and box, cylinder or triangle mesh vs box/cylinder");
  }
  if (config.max_per_pair > 0) contacts = reduce_fps(m, body_q, contacts, config.max_per_pair);
  return contacts;
}

}  // namespace ostrich_cpu
