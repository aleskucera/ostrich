#pragma once

#include <vector>

#include "ostrich_cpu/model.hpp"

namespace ostrich_cpu {

struct CollisionConfig {
  int max_per_pair = 8;  // FPS reduction: contacts kept per (body0, body1) pair; <= 0 disables it
};

// Contacts for the bodies at poses `body_q`, in the Ostrich convention the engine consumes.
//
// A port of Newton's narrow phase for the pairs in model.contact_pairs: the closed-form functions
// for an infinite plane vs sphere, box and cylinder (collision_primitive.py), and the general
// convex path (MPR/GJK + multi-contact manifold, src/convex.cpp) for box and cylinder vs box and
// cylinder, and the same per triangle for a triangle mesh vs box or cylinder, followed by Newton's
// mesh contact reduction (src/mesh.cpp); then Newton's contact writer (sim/collide.py:write_contact), Ostrich's normal flip
// (core/contacts.py) and farthest-point reduction (collision/fps.py). Other pairs produce no
// contacts while their bounding spheres are out of range; once in range, std::runtime_error is
// thrown rather than contacts being missed.
std::vector<Contact> collide(const Model& model, const std::vector<Transform>& body_q,
                             const CollisionConfig& config = {});

}  // namespace ostrich_cpu
