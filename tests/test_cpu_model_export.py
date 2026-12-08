"""The model file for the C++ engine (ostrich-cpp): one world's tables as the Warp engine sees them.

The numerical parity of the exported model is tested in ostrich-cpp (parity/); these tests only
check the file's structure: indices in range, meshes and heightfields complete, worlds selected.
"""

import json

import newton
import numpy as np
import warp as wp
from ostrich.core.model_builder import OstrichModelBuilder
from ostrich.export import export_model

wp.init()


def _scene(num_worlds):
    b = OstrichModelBuilder()
    b.add_ground_plane()
    z = np.outer(np.linspace(0.0, 0.1, 5), np.ones(7))  # 5 rows x 7 columns, sloped along y
    b.add_shape_heightfield(xform=wp.transform(wp.vec3(3.0, 0.0, 0.0), wp.quat_identity()),
                            heightfield=newton.Heightfield(z, nrow=5, ncol=7, hx=1.0, hy=0.5))
    rock = newton.Mesh.create_sphere(0.1, num_latitudes=4, num_longitudes=6)
    body = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity()))
    b.add_shape_mesh(body, mesh=rock)
    arm = b.add_link(xform=wp.transform(wp.vec3(1.0, 0.0, 0.5), wp.quat_identity()))
    b.add_shape_box(arm, hx=0.2, hy=0.05, hz=0.05)
    joint = b.add_joint_revolute(parent=-1, child=arm, axis=(0.0, 0.0, 1.0),
                                 parent_xform=wp.transform(wp.vec3(1.0, 0.0, 0.5), wp.quat_identity()),
                                 target_ke=10.0, actuator_mode=newton.JointTargetMode.POSITION)
    b.add_articulation([joint])
    return b.finalize_replicated(num_worlds=num_worlds, gravity=-9.81), rock


def test_structure():
    model, rock = _scene(1)
    m = json.loads(export_model(model))
    assert (m["format"], m["dof_count"]) == ("ostrich_cpu_model", model.joint_dof_count)
    assert len(m["bodies"]) == 2 and len(m["joints"]) == 2
    assert len(m["initial_state"]["body_q"]) == 2

    types = [s["type"] for s in m["shapes"]]
    for t in (newton.GeoType.PLANE, newton.GeoType.HFIELD, newton.GeoType.MESH, newton.GeoType.BOX):
        assert int(t) in types
    n = len(m["shapes"])
    assert m["contact_pairs"] and all(0 <= a < n and 0 <= b < n for a, b in m["contact_pairs"])

    mesh_shape = m["shapes"][types.index(int(newton.GeoType.MESH))]
    mesh = m["meshes"][mesh_shape["mesh"]]
    np.testing.assert_allclose(mesh["vertices"], rock.vertices)
    np.testing.assert_array_equal(mesh["indices"], rock.indices.reshape(-1, 3))
    np.testing.assert_array_equal(mesh["edges"], rock.edges)
    assert len(mesh_shape["voxel_resolution"]) == 3

    hf = m["heightfields"][m["shapes"][types.index(int(newton.GeoType.HFIELD))]["heightfield"]]
    assert (hf["nrow"], hf["ncol"], hf["hx"], hf["hy"]) == (5, 7, 1.0, 0.5)
    assert len(hf["elevation"]) == 35 and 0.0 <= min(hf["elevation"]) and max(hf["elevation"]) <= 1.0

    revolute = [j for j in m["joints"] if j["type"] == int(newton.JointType.REVOLUTE)]
    assert len(revolute) == 1 and revolute[0]["axis"] == [0.0, 0.0, 1.0] and revolute[0]["target_ke"] == 10.0


def test_worlds_export_the_same_tables():
    model, _ = _scene(2)
    a, b = (json.loads(export_model(model, world=w)) for w in (0, 1))
    assert len(a["shapes"]) == len(b["shapes"]) and a["contact_pairs"] == b["contact_pairs"]
    assert [s["type"] for s in a["shapes"]] == [s["type"] for s in b["shapes"]]
    # Static shapes (ground, heightfield) belong to no body; bodies index the world's own bodies.
    assert [s["body"] for s in a["shapes"]] == [s["body"] for s in b["shapes"]] == [-1, -1, 0, 1]
