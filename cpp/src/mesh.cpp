// Triangle mesh vs convex shape: Newton's mesh path (newton/_src/geometry/collision_core.py
// mesh_vs_convex_midphase, contact_reduction_global.py mesh_triangle_contacts_to_reducer_kernel,
// reduce_contact_in_hashtable and export_reduced_contacts_kernel, contact_reduction.py).
//
// Newton reduces in a GPU hashtable with atomic max; a tie between equal scores goes to the
// contact written last, and the write order depends on GPU threads. Here contacts are numbered
// in triangle order, so the result is deterministic but may pick a different one of two tied
// contacts than a given Warp run.
#include "mesh.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace ostrich_cpu::mesh {
namespace {

// ---- AABB tree -----------------------------------------------------------------------------
constexpr int kLeafSize = 4;

struct Bounds {
  Vec3 lower = Vec3::Constant(INFINITY), upper = Vec3::Constant(-INFINITY);
  void grow(const Vec3& p) {
    lower = lower.cwiseMin(p);
    upper = upper.cwiseMax(p);
  }
};

Bounds triangle_bounds(const TriMesh& m, int t) {
  Bounds b;
  for (int i : m.triangles[t]) b.grow(m.vertices[i]);
  return b;
}

int build(TriMesh& m, const std::vector<Vec3>& centroid, int first, int count) {
  const int index = static_cast<int>(m.nodes.size());
  m.nodes.emplace_back();
  Bounds b, cb;
  for (int i = first; i < first + count; ++i) {
    const Bounds tb = triangle_bounds(m, m.order[i]);
    b.grow(tb.lower);
    b.grow(tb.upper);
    cb.grow(centroid[m.order[i]]);
  }
  m.nodes[index].lower = b.lower;
  m.nodes[index].upper = b.upper;
  if (count <= kLeafSize) {
    m.nodes[index].first = first;
    m.nodes[index].count = count;
    return index;
  }
  int axis;  // split at the median centroid along the widest centroid extent
  (cb.upper - cb.lower).maxCoeff(&axis);
  const int half = count / 2;
  std::nth_element(m.order.begin() + first, m.order.begin() + first + half, m.order.begin() + first + count,
                   [&](int x, int y) { return centroid[x][axis] < centroid[y][axis]; });
  const int left = build(m, centroid, first, half);
  const int right = build(m, centroid, first + half, count - half);
  m.nodes[index].left = left;
  m.nodes[index].right = right;
  return index;
}

bool overlap(const Vec3& lo_a, const Vec3& hi_a, const Vec3& lo_b, const Vec3& hi_b) {
  return (lo_a.array() <= hi_b.array()).all() && (lo_b.array() <= hi_a.array()).all();
}

// ---- contact_reduction.py ------------------------------------------------------------------
constexpr int kNormalBins = 20;  // icosahedron faces
constexpr int kSpatialDirections = 6;
constexpr int kVoxelSlots = 100;
constexpr double kBeta = 1.0e-4;  // contact_reduction_global.py BETA_THRESHOLD

const double kIcosahedron[kNormalBins][3] = {
    {0.49112338, 0.79465455, 0.35682216},    {-0.18759243, 0.79465450, 0.57735026},
    {-0.60706190, 0.79465450, 0.0},          {-0.18759237, 0.79465450, -0.57735026},
    {0.49112340, 0.79465455, -0.35682210},   {0.98224690, -0.18759257, 0.0},
    {0.79465440, 0.18759239, -0.57735030},   {0.30353096, -0.18759252, 0.93417233},
    {0.79465440, 0.18759243, 0.57735030},    {-0.79465450, -0.18759249, 0.57735030},
    {-0.30353105, 0.18759243, 0.93417240},   {-0.79465440, -0.18759240, -0.57735030},
    {-0.98224690, 0.18759254, 0.0},          {0.30353096, -0.18759250, -0.93417233},
    {-0.30353084, 0.18759246, -0.93417240},  {0.18759249, -0.79465440, 0.57735026},
    {-0.49112338, -0.79465450, 0.35682213},  {-0.49112338, -0.79465455, -0.35682213},
    {0.18759243, -0.79465440, -0.57735026},  {0.60706200, -0.79465440, 0.0},
};

Vec3 face_normal(int i) { return Vec3(kIcosahedron[i][0], kIcosahedron[i][1], kIcosahedron[i][2]); }

int get_slot(const Vec3& n) {  // the closest face normal; the search range is split on n.y
  int start = 0, end = kNormalBins;
  if (n.y() > 0.65) {
    end = 5;
  } else if (n.y() < -0.65) {
    start = 15;
  } else if (n.y() >= 0.0) {
    end = 15;
  } else {
    start = 5;
  }
  int best = start;
  double max_dot = n.dot(face_normal(start));
  for (int i = start + 1; i < end; ++i) {
    const double d = n.dot(face_normal(i));
    if (d > max_dot) {
      max_dot = d;
      best = i;
    }
  }
  return best;
}

Eigen::Vector2d project_point_to_plane(int bin, const Vec3& p) {
  const Vec3 fn = face_normal(bin);
  const Vec3 ref = std::abs(fn.y()) < 0.9 ? Vec3::UnitY() : Vec3::UnitX();
  const Vec3 u = (ref - ref.dot(fn) * fn).normalized();
  const Vec3 v = fn.cross(u);
  return {p.dot(u), p.dot(v)};
}

int voxel_index(const Vec3& p, const Vec3& lower, const Vec3& upper, const std::array<int, 3>& res) {
  const Vec3 size = upper - lower;
  int v[3];
  for (int k = 0; k < 3; ++k) {
    const double rel = size[k] > 1e-6 ? (p[k] - lower[k]) / size[k] : 0.0;
    v[k] = std::clamp(static_cast<int>(rel * res[k]), 0, res[k] - 1);
  }
  return v[0] + v[1] * res[0] + v[2] * res[0] * res[1];
}

// One reduction slot: the highest score wins, ties go to the later contact (atomic max on
// (score, contact_id)).
struct Slot {
  double score = -INFINITY;
  int id = -1;
  void offer(double s, int i) {
    if (id < 0 || s > score || (s == score && i > id)) {
      score = s;
      id = i;
    }
  }
};

std::vector<convex::RawContact> reduce(const std::vector<convex::RawContact>& in, const Shape& mesh_shape,
                                       const Transform& Xa) {
  Slot bins[kNormalBins][kSpatialDirections + 1];
  Slot voxels[kVoxelSlots];
  const double beta = kBeta * (mesh_shape.aabb_upper - mesh_shape.aabb_lower).norm();
  for (int i = 0; i < static_cast<int>(in.size()); ++i) {
    const auto& c = in[i];
    const int bin = get_slot(c.normal);
    if (c.distance < beta) {  // spatial extremes of the support polygon: near-touching contacts only
      const Eigen::Vector2d p2 = project_point_to_plane(bin, c.center);
      for (int d = 0; d < kSpatialDirections; ++d) {
        const double angle = d * (2.0 * M_PI / kSpatialDirections);
        bins[bin][d].offer(p2.dot(Eigen::Vector2d(std::cos(angle), std::sin(angle))), i);
      }
    }
    bins[bin][kSpatialDirections].offer(-c.distance, i);  // deepest per normal bin
    const Vec3 local = Xa.q.conjugate() * (c.center - Xa.p);
    const int v = std::clamp(voxel_index(local, mesh_shape.aabb_lower, mesh_shape.aabb_upper,
                                         mesh_shape.voxel_resolution),
                             0, kVoxelSlots - 1);
    voxels[v].offer(-c.distance, i);  // deepest per voxel of the mesh's local AABB
  }
  std::vector<convex::RawContact> out;
  std::vector<char> exported(in.size(), 0);
  const auto take = [&](const Slot& s) {
    if (s.id >= 0 && !exported[s.id]) {
      exported[s.id] = 1;
      out.push_back(in[s.id]);
    }
  };
  for (const auto& bin : bins)
    for (const auto& s : bin) take(s);
  for (const auto& s : voxels) take(s);
  return out;
}

}  // namespace

void build_bvh(TriMesh& m) {
  const int n = static_cast<int>(m.triangles.size());
  m.nodes.clear();
  m.order.resize(n);
  std::iota(m.order.begin(), m.order.end(), 0);
  m.bounding_radius = 0.0;
  for (const auto& v : m.vertices) m.bounding_radius = std::max(m.bounding_radius, v.norm());
  if (n == 0) return;
  std::vector<Vec3> centroid(n);
  for (int t = 0; t < n; ++t)
    centroid[t] = (m.vertices[m.triangles[t][0]] + m.vertices[m.triangles[t][1]] + m.vertices[m.triangles[t][2]]) / 3.0;
  m.nodes.reserve(2 * n / kLeafSize + 1);
  build(m, centroid, 0, n);
}

std::vector<int> query(const TriMesh& m, const Vec3& lower, const Vec3& upper) {
  std::vector<int> out;
  if (m.nodes.empty()) return out;
  int stack[64];
  int top = 0;
  stack[top++] = 0;
  while (top > 0) {
    const TriMesh::Node& node = m.nodes[stack[--top]];
    if (!overlap(node.lower, node.upper, lower, upper)) continue;
    if (node.left < 0) {
      for (int i = node.first; i < node.first + node.count; ++i) {
        const Bounds tb = triangle_bounds(m, m.order[i]);
        if (overlap(tb.lower, tb.upper, lower, upper)) out.push_back(m.order[i]);
      }
    } else {
      stack[top++] = node.left;
      stack[top++] = node.right;
    }
  }
  std::sort(out.begin(), out.end());
  return out;
}

std::vector<convex::RawContact> collide(const TriMesh& m, const Shape& mesh_shape, const Transform& Xa,
                                        const convex::Shape& b, const Transform& Xb, double gap_sum,
                                        double margin_sum) {
  // Midphase: B's tight AABB in the mesh frame, grown by the gap. Newton queries the BVH of the
  // unscaled mesh points with it (the shape's scale is applied only to the triangles below).
  const Quat q = Xa.q.conjugate() * Xb.q;
  const Vec3 p = Xa.q.conjugate() * (Xb.p - Xa.p);
  const Mat3 Rt = q.toRotationMatrix().transpose();
  Vec3 lower, upper;
  for (int k = 0; k < 3; ++k) {
    const Vec3 axis = Rt.col(k);  // mesh axis k in B's frame
    upper[k] = axis.dot(convex::support(b, axis));
    lower[k] = axis.dot(convex::support(b, -axis));
  }
  lower += p - Vec3::Constant(gap_sum);
  upper += p + Vec3::Constant(gap_sum);

  std::vector<convex::RawContact> raw;
  for (int t : query(m, lower, upper)) {
    Vec3 v[3];
    for (int k = 0; k < 3; ++k) v[k] = Xa.q * m.vertices[m.triangles[t][k]].cwiseProduct(mesh_shape.scale) + Xa.p;
    const convex::Shape tri{convex::kTriangle, v[1] - v[0], v[2] - v[0]};
    if (tri.scale.cross(tri.aux).dot(Xb.p - v[0]) < 0.0) continue;  // B's centre behind the face
    for (const auto& c : convex::collide(tri, Transform{v[0], Quat::Identity()}, b, Xb, margin_sum,
                                         gap_sum + margin_sum))
      raw.push_back(c);
  }
  return reduce(raw, mesh_shape, Xa);
}

}  // namespace ostrich_cpu::mesh
