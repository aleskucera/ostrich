#pragma once

#include <vector>

#include "ostrich_cpu/types.hpp"

namespace ostrich_cpu::convex {

// A convex shape for the support-function path: newton.GeoType and Newton's scale.
struct Shape {
  int type;
  Vec3 scale;
};

bool supported(int type);  // box, cylinder

// One contact before Newton's writer: midpoint between the surfaces, normal from A to B (world),
// signed distance (negative: penetration).
struct RawContact {
  Vec3 center;
  Vec3 normal;
  double distance;
};

// Port of Newton's general convex narrow phase (collision_core.py compute_gjk_mpr_contacts with
// multi-contact and post_process_axial_on_discrete_contact; collision_convex.py, mpr.py,
// simplex_solver.py, multicontact.py, support_function.py). Shape A must not have a larger
// GeoType than shape B. `margin_sum` is margin_a + margin_b, `contact_threshold` is
// gap_sum + margin_sum. Contacts are returned before the gap check.
std::vector<RawContact> collide(const Shape& a, const Transform& Xa, const Shape& b,
                                const Transform& Xb, double margin_sum, double contact_threshold);

}  // namespace ostrich_cpu::convex
