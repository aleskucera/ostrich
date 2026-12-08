"""Export a finalized Newton model to the model file of the C++ engine (ostrich-cpp, DESIGN.md §5).

The tables are read through `OstrichModel`, i.e. exactly as the Warp engine sees them: per-world
body and joint indices, and the per-world shape table with global shapes (such as a shared ground
plane) appended after the world's own shapes. Contact shape indices from `OstrichContacts`
therefore index the exported shape list directly.
"""

import json

import newton
import numpy as np
from ostrich.core.model import OstrichModel

FORMAT = "ostrich_cpu_model"
VERSION = 1


def _row(arr, world):
    return arr.numpy()[world]


def export_model(model: newton.Model, state: newton.State | None = None, world: int = 0) -> str:
    """Return the model of one world as a JSON string.

    `state` gives the initial body poses and velocities; when omitted they come from the model's
    joint coordinates via forward kinematics.
    """
    om = OstrichModel(model)
    nb = om.body_count

    if state is None:
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    body_q = state.body_q.numpy().reshape(om.num_worlds, nb, 7)[world]
    body_qd = state.body_qd.numpy().reshape(om.num_worlds, nb, 6)[world]

    mass, inv_mass = _row(om.body_mass, world), _row(om.body_inv_mass, world)
    inertia, inv_inertia = _row(om.body_inertia, world), _row(om.body_inv_inertia, world)
    com = _row(om.body_com, world)
    bodies = [
        {
            "mass": float(mass[i]),
            "inv_mass": float(inv_mass[i]),
            "inertia": inertia[i].reshape(9).tolist(),
            "inv_inertia": inv_inertia[i].reshape(9).tolist(),
            "com": com[i].tolist(),
        }
        for i in range(nb)
    ]

    jt = _row(om.joint_type, world)
    parent, child = _row(om.joint_parent, world), _row(om.joint_child, world)
    X_p, X_c = _row(om.joint_X_p, world), _row(om.joint_X_c, world)
    qd_start = _row(om.joint_qd_start, world)
    axis, mode = _row(om.joint_axis, world), _row(om.joint_dof_mode, world)
    ke, kd = _row(om.joint_target_ke, world), _row(om.joint_target_kd, world)
    effort = _row(om.joint_effort_limit, world)
    compliance, enabled = _row(om.joint_compliance, world), _row(om.joint_enabled, world)
    joints = []
    for j in range(om.joint_count):
        d = int(qd_start[j])
        has_dof = d < om.joint_dof_count
        joints.append(
            {
                "type": int(jt[j]),
                "parent": int(parent[j]),
                "child": int(child[j]),
                "X_p": X_p[j].tolist(),
                "X_c": X_c[j].tolist(),
                "qd_start": d,
                "axis": axis[d].tolist() if has_dof else [1.0, 0.0, 0.0],
                "mode": int(mode[d]) if has_dof else 0,
                "target_ke": float(ke[d]) if has_dof else 0.0,
                "target_kd": float(kd[d]) if has_dof else 0.0,
                "effort_limit": float(effort[d]) if has_dof else 0.0,
                "compliance": float(compliance[j]),
                "enabled": bool(enabled[j]),
            }
        )

    # Shape geometry is not broadcast by OstrichModel; rebuild the same (world shapes, then
    # global shapes) order from Newton's flat arrays.
    G, S = om.num_global_shapes, om.shape_count_per_world
    flat = np.concatenate([G + world * S + np.arange(S), np.arange(G)]).astype(int)
    geo_type, X = model.shape_type.numpy(), model.shape_transform.numpy()
    scale, margin, gap = model.shape_scale.numpy(), model.shape_margin.numpy(), model.shape_gap.numpy()
    body = _row(om.shape_body, world)
    mu, mu_perp = _row(om.shape_material_mu, world), _row(om.shape_mu_perp, world)
    friction_axis = _row(om.shape_friction_axis_local, world)
    # Newton's filtered candidate pairs (collision groups, same-body and joint filters), restricted
    # to this world's shapes and the global ones, in exported indices.
    exported = {int(f): s for s, f in enumerate(flat)}
    pairs = model.shape_contact_pairs.numpy() if model.shape_contact_pair_count else np.zeros((0, 2), int)
    contact_pairs = [[exported[int(a)], exported[int(b)]] for a, b in pairs if a in exported and b in exported]
    colliding = {int(f) for pair in contact_pairs for f in flat[pair]}

    # Triangle meshes that can collide (not visual-only ones), each stored once, with the per-shape
    # data Newton's mesh contact reduction uses (local AABB and voxel grid,
    # geometry/contact_reduction_global.py).
    meshes, mesh_index = [], {}
    aabb_lo, aabb_hi = model.shape_collision_aabb_lower.numpy(), model.shape_collision_aabb_upper.numpy()
    voxels = model._shape_voxel_resolution.numpy()

    # Heightfields as the collision kernels read them (utils/heightfield.py HeightfieldData, scale
    # baked in; elevations normalised to [0, 1], row-major).
    heightfields = []
    if getattr(model, "has_heightfields", False):
        hf_index, hf_data = model.shape_heightfield_index.numpy(), model.heightfield_data.numpy()
        hf_elev = model.heightfield_elevations.numpy()

    def mesh_fields(f):
        if f not in colliding:
            return {}
        if geo_type[f] == newton.GeoType.HFIELD:
            d = hf_data[hf_index[f]]
            n = int(d["nrow"]) * int(d["ncol"])
            heightfields.append({
                "nrow": int(d["nrow"]), "ncol": int(d["ncol"]), "hx": float(d["hx"]), "hy": float(d["hy"]),
                "min_z": float(d["min_z"]), "max_z": float(d["max_z"]),
                "elevation": hf_elev[int(d["data_offset"]): int(d["data_offset"]) + n].astype(float).tolist(),
            })
            return {"heightfield": len(heightfields) - 1, "aabb_lower": aabb_lo[f].tolist(),
                    "aabb_upper": aabb_hi[f].tolist(), "voxel_resolution": voxels[f].tolist()}
        if geo_type[f] != newton.GeoType.MESH:
            return {}
        src = model.shape_source[f]
        if id(src) not in mesh_index:
            mesh_index[id(src)] = len(meshes)
            meshes.append({"vertices": src.vertices.tolist(), "indices": src.indices.reshape(-1, 3).tolist(),
                           "edges": src.edges.tolist()})  # Newton's order; mesh-mesh contacts walk them
        return {"mesh": mesh_index[id(src)], "aabb_lower": aabb_lo[f].tolist(), "aabb_upper": aabb_hi[f].tolist(),
                "voxel_resolution": voxels[f].tolist()}

    shapes = [
        {
            "body": int(body[s]),
            "type": int(geo_type[f]),
            "X": X[f].tolist(),
            "scale": scale[f].tolist(),
            "margin": float(margin[f]),
            "gap": float(gap[f]),
            "mu": float(mu[s]),
            "mu_perp": float(mu_perp[s]),
            "friction_axis_local": friction_axis[s].tolist(),
            **mesh_fields(f),
        }
        for s, f in enumerate(flat)
    ]

    return json.dumps(
        {
            "format": FORMAT,
            "version": VERSION,
            "gravity": model.gravity.numpy()[0].tolist(),
            "dof_count": om.joint_dof_count,
            "bodies": bodies,
            "joints": joints,
            "shapes": shapes,
            "meshes": meshes,
            "heightfields": heightfields,
            "contact_pairs": contact_pairs,
            "initial_state": {"body_q": body_q.tolist(), "body_qd": body_qd.tolist()},
        }
    )
