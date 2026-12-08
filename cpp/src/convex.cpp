// Port of Newton's general convex narrow phase. Names and control flow follow the Warp source
// (newton/_src/geometry/{mpr,simplex_solver,multicontact,collision_convex,collision_core,
// support_function}.py) so the two can be read side by side; Warp works in float32, this in double.
#include "convex.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "ostrich_cpu/model.hpp"

namespace ostrich_cpu::convex {
namespace {

using Vec2d = Eigen::Vector2d;

Vec3 normalize(const Vec3& v) {  // wp.normalize: zero stays zero
  const double n = v.norm();
  return n > 0.0 ? Vec3(v / n) : Vec3::Zero();
}

// ---- support_function.py: support_map (box, cylinder, triangle) -------------------------------
constexpr double kBoxSupportDeadband = 1.0e-10;

// support_function.py closest_point_on_triangle
Vec3 closest_point_on_triangle(const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c) {
  const Vec3 ab = b - a, ac = c - a;
  const double ab_sq = ab.dot(ab), ac_sq = ac.dot(ac), EPS2 = 1.0e-20;
  if (ab.cross(ac).squaredNorm() < EPS2) {  // degenerate: the longest edge (or a vertex)
    const Vec3 bc = c - b;
    const double bc_sq = bc.dot(bc);
    if (ab_sq >= ac_sq && ab_sq >= bc_sq) {
      if (ab_sq < EPS2) return a;
      return a + std::clamp((p - a).dot(ab) / ab_sq, 0.0, 1.0) * ab;
    }
    if (ac_sq >= bc_sq) return a + std::clamp((p - a).dot(ac) / ac_sq, 0.0, 1.0) * ac;
    return b + std::clamp((p - b).dot(bc) / bc_sq, 0.0, 1.0) * bc;
  }
  const Vec3 ap = p - a;
  const double d1 = ab.dot(ap), d2 = ac.dot(ap);
  if (d1 <= 0.0 && d2 <= 0.0) return a;
  const Vec3 bp = p - b;
  const double d3 = ab.dot(bp), d4 = ac.dot(bp);
  if (d3 >= 0.0 && d4 <= d3) return b;
  const Vec3 cp = p - c;
  const double d5 = ab.dot(cp), d6 = ac.dot(cp);
  if (d6 >= 0.0 && d5 <= d6) return c;
  const double vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) return a + d1 / (d1 - d3) * ab;
  const double vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) return a + d2 / (d2 - d6) * ac;
  const double va = d3 * d6 - d5 * d4;
  if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0)
    return b + (d4 - d3) / ((d4 - d3) + (d5 - d6)) * (c - b);
  const double denom = 1.0 / (va + vb + vc);
  return a + vb * denom * ab + vc * denom * ac;
}

}  // namespace

Vec3 support(const Shape& g, const Vec3& d) {
  const double eps = 1.0e-12;
  if (g.type == kTriangle) {
    const double da = 0.0, db = g.scale.dot(d), dc = g.aux.dot(d);
    if (da >= db && da >= dc) return Vec3::Zero();
    return db >= dc ? g.scale : g.aux;
  }
  if (g.type == geo::kBox) {
    const double threshold = kBoxSupportDeadband * d.norm();
    return Vec3((d.x() >= -threshold ? 1.0 : -1.0) * g.scale.x(),
                (d.y() >= -threshold ? 1.0 : -1.0) * g.scale.y(),
                (d.z() >= -threshold ? 1.0 : -1.0) * g.scale.z());
  }
  // cylinder: radius scale.x, half height scale.y, axis +z
  const double radius = g.scale.x(), half_height = g.scale.y();
  const Vec3 dir_xy(d.x(), d.y(), 0.0);
  Vec3 lateral(radius, 0.0, 0.0);
  if (dir_xy.squaredNorm() > eps) {
    const Vec3 n = dir_xy.normalized();
    lateral = Vec3(n.x() * radius, n.y() * radius, 0.0);
  }
  if (d.z() > 0.0) return Vec3(lateral.x(), lateral.y(), half_height);
  if (d.z() < 0.0) return Vec3(lateral.x(), lateral.y(), -half_height);
  return lateral;
}

namespace {

// ---- mpr.py: support maps in A's frame (A at the origin, B relative) -------------------------
struct Vert {
  Vec3 B = Vec3::Zero();     // point on B
  Vec3 BtoA = Vec3::Zero();  // A - B
  Vec3 a() const { return B + BtoA; }
};

struct Pair {
  const Shape& A;
  const Shape& Bs;
  Quat qb;  // B relative to A
  Vec3 pb;

  Vec3 support_b(const Vec3& d) const { return qb * support(Bs, qb.conjugate() * d) + pb; }

  Vert minkowski(const Vec3& d, double extend) const {
    Vert v;
    Vec3 point_a = support(A, d);
    v.B = support_b(-d);
    if (extend != 0.0) {
      const Vec3 off = normalize(d) * extend * 0.5;
      point_a += off;
      v.B -= off;
    }
    v.BtoA = point_a - v.B;
    return v;
  }

  Vert center() const {  // mpr.py geometric_center
    Vec3 center_a = Vec3::Zero();
    if (A.type == kTriangle) {  // B's centre projected onto the triangle, 1% towards its centroid
      const Vec3 proj = closest_point_on_triangle(pb, Vec3::Zero(), A.scale, A.aux);
      const Vec3 centroid = (A.scale + A.aux) / 3.0;
      center_a = proj + 0.01 * (centroid - proj);
    }
    Vert c;
    c.B = pb;
    c.BtoA = center_a - pb;
    return c;
  }
};

struct Hit {
  bool collision;
  Vec3 point_a, point_b, normal;
  double value;  // MPR: penetration; GJK: distance
};

// solve_mpr_core
Hit mpr(const Pair& P, double extend) {
  const int MAX_ITER = 30;
  const double COLLIDE_EPSILON = 1e-5, NUMERIC_EPSILON = 1e-16;
  double penetration = 0.0;
  Vec3 point_a = Vec3::Zero(), point_b = Vec3::Zero(), normal;

  Vert v0 = P.center();
  normal = v0.BtoA;
  if (normal.squaredNorm() < NUMERIC_EPSILON) {
    double best_dot = -1.0e30;
    Vec3 best_dir(1.0, 0.0, 0.0);
    for (int k = 0; k < 3; ++k) {
      const Vec3 probe = Vec3::Unit(k);
      const Vert sv = P.minkowski(probe, extend);
      const double d = sv.BtoA.dot(probe);
      if (d > best_dot) {
        best_dot = d;
        best_dir = probe;
      }
    }
    v0.BtoA = best_dir * 1e-05;
  }
  normal = -v0.BtoA;
  Vert v1 = P.minkowski(normal, extend);
  point_a = v1.a();
  point_b = v1.B;
  if (v1.BtoA.dot(normal) <= 0.0) return {false, point_a, point_b, normal, penetration};
  normal = v1.BtoA.cross(v0.BtoA);
  if (normal.squaredNorm() < NUMERIC_EPSILON * NUMERIC_EPSILON) {
    normal = normalize(v1.BtoA - v0.BtoA);
    penetration = v1.BtoA.dot(normal);
    return {true, point_a, point_b, normal, penetration};
  }
  Vert v2 = P.minkowski(normal, extend);
  if (v2.BtoA.dot(normal) <= 0.0) return {false, point_a, point_b, normal, penetration};
  Vec3 temp1 = v1.BtoA - v0.BtoA, temp2 = v2.BtoA - v0.BtoA;
  normal = temp1.cross(temp2);
  if (normal.dot(v0.BtoA) > 0.0) {
    std::swap(v1, v2);
    normal = -normal;
  }

  int phase1 = 0, phase2 = 0;
  bool hit = false;
  Vert v3;
  while (true) {
    if (phase1 > MAX_ITER) return {false, point_a, point_b, normal, penetration};
    ++phase1;
    v3 = P.minkowski(normal, extend);
    if (v3.BtoA.dot(normal) <= 0.0) return {false, point_a, point_b, normal, penetration};
    if (v1.BtoA.cross(v3.BtoA).dot(v0.BtoA) < 0.0) {
      v2 = v3;
      normal = (v1.BtoA - v0.BtoA).cross(v3.BtoA - v0.BtoA);
      continue;
    }
    if (v3.BtoA.cross(v2.BtoA).dot(v0.BtoA) < 0.0) {
      v1 = v3;
      normal = (v3.BtoA - v0.BtoA).cross(v2.BtoA - v0.BtoA);
      continue;
    }
    break;
  }

  while (true) {
    ++phase2;
    temp1 = v2.BtoA - v1.BtoA;
    temp2 = v3.BtoA - v1.BtoA;
    normal = temp1.cross(temp2);
    const double normal_sq = normal.squaredNorm();
    if (normal_sq < NUMERIC_EPSILON * NUMERIC_EPSILON) return {false, point_a, point_b, normal, penetration};
    if (!hit) hit = normal.dot(v1.BtoA) >= 0.0;
    const Vert v4 = P.minkowski(normal, extend);
    const double delta = (v4.BtoA - v3.BtoA).dot(normal);
    penetration = v4.BtoA.dot(normal);
    if (delta * delta <= COLLIDE_EPSILON * COLLIDE_EPSILON * normal_sq || penetration <= 0.0 || phase2 > MAX_ITER) {
      if (hit) {
        const double inv_normal = 1.0 / std::sqrt(normal_sq);
        penetration *= inv_normal;
        normal *= inv_normal;
        const double gamma = v1.BtoA.cross(temp1).dot(normal) * inv_normal;
        const double beta = temp2.cross(v1.BtoA).dot(normal) * inv_normal;
        const double alpha = 1.0 - gamma - beta;
        point_a = alpha * v1.a() + beta * v2.a() + gamma * v3.a();
        point_b = alpha * v1.B + beta * v2.B + gamma * v3.B;
      }
      return {hit, point_a, point_b, normal, penetration};
    }
    const Vec3 t = v4.BtoA.cross(v0.BtoA);
    if (t.dot(v1.BtoA) >= 0.0) {
      if (t.dot(v2.BtoA) >= 0.0)
        v1 = v4;
      else
        v3 = v4;
    } else {
      if (t.dot(v3.BtoA) >= 0.0)
        v2 = v4;
      else
        v1 = v4;
    }
  }
}

// ---- simplex_solver.py: GJK distance ----------------------------------------------------------
constexpr double kGjkEps = 1e-8;  // EPSILON

struct Simplex {
  Vert v[4];
  double bc[4] = {0, 0, 0, 0};
  uint32_t mask = 0;
};

struct Closest {
  Vec3 point;
  double bc[4];
  uint32_t mask;
};

Closest closest_segment(const Simplex& s, int i0, int i1) {
  const Vec3 a = s.v[i0].BtoA, b = s.v[i1].BtoA;
  const Vec3 edge = b - a;
  const double vsq = edge.squaredNorm();
  const bool degenerate = vsq < kGjkEps;
  const double t = -a.dot(edge) / (degenerate ? kGjkEps : vsq);
  double l0 = 1.0 - t, l1 = t;
  uint32_t mask = (1u << i0) | (1u << i1);
  Closest r{Vec3::Zero(), {0, 0, 0, 0}, 0};
  if (l0 < 0.0 || degenerate) {
    mask = 1u << i1;
    l0 = 0.0;
    l1 = 1.0;
  } else if (l1 < 0.0) {
    mask = 1u << i0;
    l0 = 1.0;
    l1 = 0.0;
  }
  r.bc[i0] = l0;
  r.bc[i1] = l1;
  r.point = l0 * a + l1 * b;
  r.mask = mask;
  return r;
}

// Shared pattern of closest_triangle / closest_tetrahedron: try each face whose barycentric is
// negative (or all if degenerate), keep the closest.
void consider(Closest& best, double& best_distance, const Closest& c) {
  const double dist = c.point.squaredNorm();
  if (dist < best_distance) {
    best = c;
    best_distance = dist;
  }
}

Closest closest_triangle(const Simplex& s, int i0, int i1, int i2) {
  const Vec3 a = s.v[i0].BtoA, b = s.v[i1].BtoA, c = s.v[i2].BtoA;
  const Vec3 u = a - b, w = a - c;
  const Vec3 normal = u.cross(w);
  const double t = normal.squaredNorm();
  const bool degenerate = t < kGjkEps;
  const double it = 1.0 / (degenerate ? kGjkEps : t);
  const double l2 = u.cross(a).dot(normal) * it;
  const double l1 = a.cross(w).dot(normal) * it;
  const double l0 = 1.0 - l2 - l1;
  double best_distance = 1e30;
  Closest best{Vec3::Zero(), {0, 0, 0, 0}, 0};
  if (l0 < 0.0 || degenerate) consider(best, best_distance, closest_segment(s, i1, i2));
  if (l1 < 0.0 || degenerate) consider(best, best_distance, closest_segment(s, i0, i2));
  if (l2 < 0.0 || degenerate) consider(best, best_distance, closest_segment(s, i0, i1));
  if (best.mask != 0) return best;
  Closest r{l0 * a + l1 * b + l2 * c, {0, 0, 0, 0}, (1u << i0) | (1u << i1) | (1u << i2)};
  r.bc[i0] = l0;
  r.bc[i1] = l1;
  r.bc[i2] = l2;
  return r;
}

double determinant(const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& d) {
  return (b - a).dot((c - a).cross(d - a));
}

Closest closest_tetrahedron(const Simplex& s) {
  const Vec3 v0 = s.v[0].BtoA, v1 = s.v[1].BtoA, v2 = s.v[2].BtoA, v3 = s.v[3].BtoA;
  const double det_t = determinant(v0, v1, v2, v3);
  const bool degenerate = std::abs(det_t) < kGjkEps;
  const double inv = 1.0 / (degenerate ? kGjkEps : det_t);
  const Vec3 z = Vec3::Zero();
  const double l0 = determinant(z, v1, v2, v3) * inv;
  const double l1 = determinant(v0, z, v2, v3) * inv;
  const double l2 = determinant(v0, v1, z, v3) * inv;
  const double l3 = 1.0 - l0 - l1 - l2;
  double best_distance = 1e30;
  Closest best{Vec3::Zero(), {0, 0, 0, 0}, 0};
  if (l0 < 0.0 || degenerate) consider(best, best_distance, closest_triangle(s, 1, 2, 3));
  if (l1 < 0.0 || degenerate) consider(best, best_distance, closest_triangle(s, 0, 2, 3));
  if (l2 < 0.0 || degenerate) consider(best, best_distance, closest_triangle(s, 0, 1, 3));
  if (l3 < 0.0 || degenerate) consider(best, best_distance, closest_triangle(s, 0, 1, 2));
  if (best.mask != 0) return best;
  return {z, {l0, l1, l2, l3}, 15u};
}

void simplex_closest(const Simplex& s, Vec3& pa, Vec3& pb) {
  pa = pb = Vec3::Zero();
  for (int i = 0; i < 4; ++i) {
    if (!(s.mask & (1u << i))) continue;
    pa += s.bc[i] * s.v[i].a();
    pb += s.bc[i] * s.v[i].B;
  }
}

// solve_closest_distance_core with extend = 0. Returns collision = "separated".
Hit gjk(const Pair& P) {
  const int MAX_ITER = 30;
  const double COLLIDE_EPSILON = 1e-4;
  Simplex s;
  Vec3 pa, pb;
  Vec3 v = P.center().BtoA;
  double dist_sq = v.squaredNorm();
  Vec3 last_search_dir(1.0, 0.0, 0.0);
  for (int iter = MAX_ITER; iter > 0; --iter) {
    if (dist_sq < COLLIDE_EPSILON * COLLIDE_EPSILON) {
      simplex_closest(s, pa, pb);
      return {false, pa, pb, Vec3::Zero(), 0.0};
    }
    const Vec3 search_dir = -v;
    last_search_dir = search_dir;
    const Vert w = P.minkowski(search_dir, 0.0);
    if (v.dot(v - w.BtoA) < COLLIDE_EPSILON * std::sqrt(dist_sq)) break;
    bool duplicate = false;
    for (int i = 0; i < 4; ++i)
      if ((s.mask & (1u << i)) && (s.v[i].BtoA - w.BtoA).squaredNorm() < COLLIDE_EPSILON * COLLIDE_EPSILON) {
        duplicate = true;
        break;
      }
    if (duplicate) break;

    int use_count = 0, free_slot = 0, indices[4] = {0, 0, 0, 0};
    for (int i = 0; i < 4; ++i) {
      if (s.mask & (1u << i))
        indices[use_count++] = i;
      else
        free_slot = i;
    }
    indices[use_count++] = free_slot;
    s.v[free_slot] = w;

    Vec3 closest = Vec3::Zero();
    bool success = true;
    if (use_count == 1) {
      closest = s.v[indices[0]].BtoA;
      s.mask = 1u << indices[0];
      s.bc[indices[0]] = 1.0;
    } else {
      Closest c;
      if (use_count == 2)
        c = closest_segment(s, indices[0], indices[1]);
      else if (use_count == 3)
        c = closest_triangle(s, indices[0], indices[1], indices[2]);
      else
        c = closest_tetrahedron(s);
      closest = c.point;
      std::copy(c.bc, c.bc + 4, s.bc);
      s.mask = c.mask;
      if (use_count == 4) success = c.mask != 15u;
    }
    if (!success) {
      simplex_closest(s, pa, pb);
      return {false, pa, pb, Vec3::Zero(), 0.0};
    }
    v = closest;
    dist_sq = v.squaredNorm();
  }
  const double distance = std::sqrt(dist_sq);
  simplex_closest(s, pa, pb);
  const Vec3 delta = pb - pa;
  const double delta_len_sq = delta.squaredNorm();
  Vec3 normal;
  if (delta_len_sq > kGjkEps * kGjkEps)
    normal = delta * (1.0 / std::sqrt(delta_len_sq));
  else if (distance > COLLIDE_EPSILON)
    normal = v * (-1.0 / distance);
  else if (last_search_dir.squaredNorm() > 0.0)
    normal = last_search_dir.normalized();
  else
    normal = Vec3(1.0, 0.0, 0.0);
  return {true, pa, pb, normal, distance};
}

// ---- multicontact.py ---------------------------------------------------------------------------
constexpr double EPS = 0.00001;
const double SIN_TILT = std::sin(2.0 * M_PI / 180.0);
const double COS_TILT = std::cos(2.0 * M_PI / 180.0);
const double COS_DEEPEST = std::cos(0.1 * M_PI / 180.0);

double signed_area(const Vec2d& a, const Vec2d& b, const Vec2d& q) {
  return (b.x() - a.x()) * (q.y() - a.y()) - (b.y() - a.y()) * (q.x() - a.x());
}

struct Projector {
  double plane_d = 0.0;
  Vec3 normal = Vec3::Zero();
  Vec3 project(const Vec3& x, const Vec3& dir) const {  // ray_plane_intersection
    const double denom = dir.dot(normal);
    if (std::abs(denom) < 1.0e-12) return x;
    return x + dir * (-(x.dot(normal) + plane_d) / denom);
  }
};

struct PlaneTracker {
  Vec3 reference = Vec3::Zero(), previous = Vec3::Zero(), normal = Vec3::Zero();
  double largest_area_sq = 0.0;
  void update(const Vec3& p, int id) {
    if (id == 0) {
      reference = p;
      largest_area_sq = 0.0;
    } else if (id == 1) {
      previous = p;
    } else {
      const Vec3 cross = (previous - reference).cross(p - reference);
      const double area_sq = cross.dot(cross);
      if (area_sq > largest_area_sq) {
        largest_area_sq = area_sq;
        normal = cross;
      }
      previous = p;
    }
  }
};

Vec3 segment_projector_normal(const Vec3& dir, const Vec3& ref) {
  const Vec3 n = dir.cross(ref).cross(dir);
  const double len = n.norm();
  return len > 1.0e-12 ? Vec3(n / len) : ref;
}

void create_projectors(const PlaneTracker& ta, const Vec3& anchor_a, const PlaneTracker& tb,
                       const Vec3& anchor_b, const Vec3& contact_normal, Projector& pa, Projector& pb) {
  if (ta.largest_area_sq == 0.0 && tb.largest_area_sq == 0.0) {
    const Vec3 mid_a = 0.5 * (ta.reference + ta.previous), mid_b = 0.5 * (tb.reference + tb.previous);
    pa.normal = segment_projector_normal(ta.previous - ta.reference, contact_normal);
    pa.plane_d = -mid_a.dot(pa.normal);
    pb.normal = segment_projector_normal(tb.previous - tb.reference, contact_normal);
    pb.plane_d = -mid_b.dot(pb.normal);
    return;
  }
  if (ta.largest_area_sq > 0.0) {
    pa.normal = ta.normal / std::sqrt(std::max(1.0e-12, ta.largest_area_sq));
    pa.plane_d = -anchor_a.dot(pa.normal);
  }
  if (tb.largest_area_sq > 0.0) {
    pb.normal = tb.normal / std::sqrt(std::max(1.0e-12, tb.largest_area_sq));
    pb.plane_d = -anchor_b.dot(pb.normal);
  }
  if (ta.largest_area_sq == 0.0) {
    const Vec3 mid = 0.5 * (ta.reference + ta.previous);
    pa.normal = segment_projector_normal(ta.previous - ta.reference, pb.normal);
    pa.plane_d = -mid.dot(pa.normal);
  }
  if (tb.largest_area_sq == 0.0) {
    const Vec3 mid = 0.5 * (tb.reference + tb.previous);
    pb.normal = segment_projector_normal(tb.previous - tb.reference, pa.normal);
    pb.plane_d = -mid.dot(pb.normal);
  }
}

Vec2d intersection_point(const Vec2d& s, const Vec2d& e, const Vec2d& a, const Vec2d& b) {
  const double sa = signed_area(s, e, a), sb = signed_area(s, e, b);
  const double t = std::abs(sa) / std::abs(sa - sb);
  return (1.0 - t) * a + t * b;
}

// `loop` and `trim` point into one 10-slot buffer (b_buffer, a_buffer = b_buffer + 5), exactly as
// in Warp: a clipped loop longer than 5 overwrites the trimming polygon.
void insert_vec2(Vec2d* arr, int count, int index, const Vec2d& e) {
  for (int i = count; i > index; --i) arr[i] = arr[i - 1];
  arr[index] = e;
}

int trim_in_place(const Vec2d s, const Vec2d e, Vec2d* loop, int loop_count) {
  if (loop_count < 3) return loop_count;
  Vec2d ia(0, 0), ib(0, 0);
  int change_a = -1, change_b = -1;
  bool keep = false;
  bool prev_outside = signed_area(s, e, loop[0]) <= 0.0;
  for (int i = 0; i < loop_count; ++i) {
    const int next = (i + 1) % loop_count;
    const bool outside = signed_area(s, e, loop[next]) <= 0.0;
    if (outside != prev_outside) {
      const Vec2d x = intersection_point(s, e, loop[i], loop[next]);
      if (change_a < 0) {
        change_a = i;
        keep = !prev_outside;
        ia = x;
      } else {
        change_b = i;
        ib = x;
      }
    }
    prev_outside = outside;
  }
  int new_count;
  if (change_a >= 0 && change_b >= 0) {
    int idx = -1;
    new_count = loop_count;
    int i = 0;
    while (i < loop_count) {
      if (keep) loop[++idx] = loop[i];
      if (i == change_a || i == change_b) {
        const Vec2d pt = i == change_a ? ia : ib;
        if (idx == i && !keep) {
          ++idx;
          insert_vec2(loop, new_count, idx, pt);
          ++new_count;
          ++i;
          ++change_b;
          ++loop_count;
        } else {
          loop[++idx] = pt;
        }
        keep = !keep;
      }
      ++i;
    }
    new_count = idx + 1;
  } else if (prev_outside) {
    new_count = 0;
  } else {
    new_count = loop_count;
  }
  return new_count;
}

void widen_segment(Vec2d* p) {  // a 2-point polygon becomes a thin rectangle (move_distance 1e-5)
  const Vec2d p0 = p[0], p1 = p[1];
  const Vec2d d = p1 - p0;
  const double len = d.norm();
  const Vec2d off = Vec2d(-d.y() / len, d.x() / len) * 1e-5;
  p[0] = p0 - off;
  p[1] = p1 - off;
  p[2] = p1 + off;
  p[3] = p0 + off;
}

int trim_all_in_place(Vec2d* trim, int trim_count, Vec2d* loop, int loop_count) {
  if (trim_count <= 1) return std::min(1, loop_count);
  if (trim_count == 2) {
    if ((trim[1] - trim[0]).norm() > 1e-10) {
      widen_segment(trim);
      trim_count = 4;
    } else {
      return std::min(1, loop_count);
    }
  }
  if (loop_count == 2) {
    if ((loop[1] - loop[0]).norm() > 1e-10) {
      widen_segment(loop);
      loop_count = 4;
    } else {
      return std::min(1, loop_count);
    }
  }
  int count = loop_count;
  const Vec2d trim0 = trim[0];
  for (int i = 0; i < trim_count; ++i) {
    const Vec2d s = trim[i];
    const Vec2d e = i == trim_count - 1 ? trim0 : trim[i + 1];
    count = trim_in_place(s, e, loop, count);
  }
  return count;
}

void max_quadrilateral(const Vec2d* hull, int n, int out[4]) {  // approx_max_quadrilateral_area_with_calipers
  int p1 = 0, p3 = 1;
  double max_dist_sq = (hull[p1] - hull[p3]).squaredNorm();
  const double tie = 1.0e-3;
  int j = 1;
  for (int i = 0; i < n; ++i) {
    const Vec2d hi = hull[i], hi1 = hull[(i + 1) % n];
    while (signed_area(hi, hi1, hull[(j + 1) % n]) > signed_area(hi, hi1, hull[j])) j = (j + 1) % n;
    const double d1 = (hull[i] - hull[j]).squaredNorm();
    if (d1 > max_dist_sq * (1.0 + tie)) {
      max_dist_sq = d1;
      p1 = i;
      p3 = j;
    }
    const double d2 = (hull[(i + 1) % n] - hull[j]).squaredNorm();
    if (d2 > max_dist_sq * (1.0 + tie)) {
      max_dist_sq = d2;
      p1 = (i + 1) % n;
      p3 = j;
    }
  }
  int p2 = 0, p4 = 0;
  double a1 = 0.0, a2 = 0.0;
  for (int i = 0; i < n; ++i) {
    const double area = signed_area(hull[p1], hull[p3], hull[i]);
    if (area > a1 * (1.0 + tie)) {
      a1 = area;
      p2 = i;
    } else if (-area > a2 * (1.0 + tie)) {
      a2 = -area;
      p4 = i;
    }
  }
  out[0] = p1;
  out[1] = p2;
  out[2] = p3;
  out[3] = p4;
}

int remove_zero_length_edges(Vec2d* loop, int count, double eps) {
  if (count < 2) return 0;
  int w = 0;
  for (int r = 1; r < count; ++r)
    if ((loop[r] - loop[w]).squaredNorm() > eps) loop[++w] = loop[r];
  int n;
  if (w > 0)
    n = (loop[w] - loop[0]).squaredNorm() < eps ? w : w + 1;
  else
    n = w + 1;
  return n < 2 ? 0 : n;
}

bool add_avoid_duplicates(Vec2d* arr, int& count, const Vec2d& v, double eps) {
  if (count > 0 && (arr[0] - v).squaredNorm() < eps) return false;
  if (count > 1 && (arr[count - 1] - v).squaredNorm() < eps) return false;
  arr[count++] = v;
  return true;
}

void orthonormal_basis(const Vec3& n, Vec3& b1, Vec3& b2) {  // newton.math.orthonormal_basis
  if (n.z() < 0.0) {
    const double a = 1.0 / (1.0 - n.z()), b = n.x() * n.y() * a;
    b1 = Vec3(1.0 - n.x() * n.x() * a, -b, n.x());
    b2 = Vec3(b, n.y() * n.y() * a - 1.0, -n.y());
  } else {
    const double a = 1.0 / (1.0 + n.z()), b = -n.x() * n.y() * a;
    b1 = Vec3(1.0 - n.x() * n.x() * a, b, -n.x());
    b2 = Vec3(b, 1.0 - n.y() * n.y() * a, -n.y());
  }
}

// ---- collision_core.py: post_process_axial_on_discrete_contact (no spheres/capsules here) ------
bool is_discrete(int t) { return t == geo::kBox || t == geo::kPlane || t == kTriangle; }
bool is_axial(int t) { return t == geo::kCylinder || t == geo::kCone; }

RawContact post_process(RawContact c, const Shape& A, const Transform& Xa, const Shape& B, const Transform& Xb) {
  const bool da = is_discrete(A.type), db = is_discrete(B.type), xa = is_axial(A.type), xb = is_axial(B.type);
  if (!((da && xb) || (db && xa))) return c;
  Vec3 axis, pos, axial_normal;
  if (da && xb) {
    axis = Xb.q * Vec3::UnitZ();
    pos = Xb.p;
    axial_normal = c.normal;
  } else {
    axis = Xa.q * Vec3::UnitZ();
    pos = Xa.p;
    axial_normal = -c.normal;
  }
  // Cylinders only (cones are not supported here): rolling when the axis lies in the contact plane.
  if (std::abs(axis.dot(axial_normal)) <= std::sin(2.0 * M_PI / 180.0)) {
    const Vec3 plane_n = normalize(axis.cross(axial_normal));
    c.center -= plane_n * (c.center - pos).dot(plane_n);
  }
  return c;
}

// multicontact.py: build_manifold + extract_4_point_contact_manifolds, all in A's frame.
void build_manifold(const Shape& A, const Shape& B, const Transform& Xa, const Pair& P, const Vec3& p_a,
                    const Vec3& p_b, const Vec3& normal, const Transform& Xb, std::vector<RawContact>& out) {
  const double c_k[5] = {1.0, std::cos(2 * M_PI / 5), std::cos(4 * M_PI / 5), std::cos(6 * M_PI / 5),
                         std::cos(8 * M_PI / 5)};
  const double s_k[5] = {0.0, std::sin(2 * M_PI / 5), std::sin(4 * M_PI / 5), std::sin(6 * M_PI / 5),
                         std::sin(8 * M_PI / 5)};
  Vec3 ta, tb;
  orthonormal_basis(normal, ta, tb);
  PlaneTracker tr_a, tr_b;
  const Vec3 center = 0.5 * (p_a + p_b);
  Vec2d b_buffer[12];  // Warp: 10 slots; two spare so a pathological clip cannot leave the stack array
  for (auto& x : b_buffer) x.setZero();
  Vec2d* a_buffer = b_buffer + 5;
  int a_count = 0, b_count = 0;
  const Vec3 ln_b = P.qb.conjugate() * (-normal), lta_b = P.qb.conjugate() * (-ta),
             ltb_b = P.qb.conjugate() * (-tb);
  for (int e = 0; e < 5; ++e) {
    const double c_sin = c_k[e] * SIN_TILT, s_sin = s_k[e] * SIN_TILT;
    const Vec3 pa3 = support(A, normal * COS_TILT + c_sin * ta + s_sin * tb);
    const Vec3 qa = pa3 - center;
    if (add_avoid_duplicates(a_buffer, a_count, Vec2d(ta.dot(qa), tb.dot(qa)), EPS)) tr_a.update(pa3, a_count - 1);
    const Vec3 pb3 = P.qb * support(B, ln_b * COS_TILT + c_sin * lta_b + s_sin * ltb_b) + P.pb;
    const Vec3 qb = pb3 - center;
    if (add_avoid_duplicates(b_buffer, b_count, Vec2d(ta.dot(qb), tb.dot(qb)), EPS)) tr_b.update(pb3, b_count - 1);
  }
  const Vec3 normal_world = Xa.q * normal;
  const auto emit = [&](const Vec3& center_local, double distance) {
    RawContact c{Xa.q * center_local + Xa.p, normal_world, distance};
    out.push_back(post_process(c, A, Xa, B, Xb));
  };

  int count_out = 0;
  double normal_dot = 0.0;
  if (a_count >= 2 && b_count >= 2) {
    Projector pr_a, pr_b;
    create_projectors(tr_a, p_a, tr_b, p_b, normal, pr_a, pr_b);
    const bool excess = std::abs(normal.dot(pr_a.normal)) < COS_TILT || std::abs(normal.dot(pr_b.normal)) < COS_TILT;
    if (!excess) {
      normal_dot = std::abs(pr_a.normal.dot(pr_b.normal));
      int loop_count = trim_all_in_place(a_buffer, a_count, b_buffer, b_count);
      loop_count = remove_zero_length_edges(b_buffer, loop_count, EPS);
      if (loop_count > 1) {
        int idx[4] = {0, 1, 2, 3};
        if (loop_count > 4) {
          max_quadrilateral(b_buffer, loop_count, idx);
          loop_count = 4;
        }
        for (int i = 0; i < loop_count; ++i) {
          const Vec2d m = b_buffer[idx[i]];
          const Vec3 p_local = m.x() * ta + m.y() * tb + center;
          const Vec3 a = pr_a.project(p_local, normal), b = pr_b.project(p_local, normal);
          emit(0.5 * (a + b), (b - a).dot(normal));
        }
      } else {
        normal_dot = 0.0;
        loop_count = 0;
      }
      count_out = std::min(loop_count, 4);
    }
  }
  if (normal_dot < COS_DEEPEST || count_out == 0) emit(0.5 * (p_a + p_b), (p_b - p_a).dot(normal));
}

}  // namespace

bool supported(int type) { return type == geo::kBox || type == geo::kCylinder; }

// collision_convex.py: solve_convex_multi_contact (skip_multi_contact only for spheres/ellipsoids).
std::vector<RawContact> collide(const Shape& A, const Transform& Xa, const Shape& B, const Transform& Xb,
                                double margin_sum, double contact_threshold) {
  const Pair P{A, B, Xa.q.conjugate() * Xb.q, Xa.q.conjugate() * (Xb.p - Xa.p)};
  const double eps = 1.0e-4;
  const double enlarge = margin_sum <= 0.0 ? eps : (margin_sum < eps ? 2.0 * eps : 0.0);
  Hit h = mpr(P, enlarge);
  double signed_distance;
  if (h.collision) {
    signed_distance = -h.value + enlarge;
    h.point_a -= h.normal * (enlarge * 0.5);
    h.point_b += h.normal * (enlarge * 0.5);
  } else {
    h = gjk(P);
    signed_distance = h.value;
  }
  std::vector<RawContact> out;
  if (signed_distance > contact_threshold) {
    RawContact c{Xa.q * (0.5 * (h.point_a + h.point_b)) + Xa.p, Xa.q * h.normal, signed_distance};
    out.push_back(post_process(c, A, Xa, B, Xb));
    return out;
  }
  build_manifold(A, B, Xa, P, h.point_a, h.point_b, h.normal, Xb, out);
  return out;
}

}  // namespace ostrich_cpu::convex
