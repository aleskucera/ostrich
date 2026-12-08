#pragma once

#include <vector>

#include "convex.hpp"
#include "ostrich_cpu/model.hpp"

namespace ostrich_cpu::mesh {

// Builds mesh.nodes and mesh.order (and the bounding radius) from the vertices and triangles.
void build_bvh(TriMesh& mesh);

// Indices of the triangles whose bounds overlap the box [lower, upper] (mesh frame, unscaled),
// in ascending order.
std::vector<int> query(const TriMesh& mesh, const Vec3& lower, const Vec3& upper);

// Contacts between a mesh shape (A) and a box or cylinder (B), as Newton's mesh path produces
// them: the triangles near B (collision_core.py mesh_vs_convex_midphase), back faces skipped, the
// convex narrow phase per triangle, then Newton's global contact reduction
// (contact_reduction_global.py). Normals point from the mesh into B; no gap check yet.
std::vector<convex::RawContact> collide(const TriMesh& mesh, const Shape& mesh_shape, const Transform& Xa,
                                        const convex::Shape& b, const Transform& Xb, double gap_sum,
                                        double margin_sum);

}  // namespace ostrich_cpu::mesh

namespace ostrich_cpu {
using mesh::build_bvh;
}
