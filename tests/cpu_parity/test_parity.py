"""Single-step parity of the C++ engine (`cpp/`) against the Warp engine.

Every step starts both engines from the Warp engine's state, and the C++ engine gets the contacts
the Warp engine used, so each comparison isolates one step of the solver (cpp/DESIGN.md §7).

Tolerances come from the Warp engine's own float32 noise: the same Warp step on CPU and on GPU
differs by up to ~2e-4 in velocity once friction is active, because the lagged friction fixed point
amplifies roundoff. Iteration-limited and converged comparisons are tighter.

Skipped when the `_ostrich_cpu` module has not been built
(cmake -S cpp -B cpp/build-py -DOSTRICH_CPU_PYTHON=ON -DPython_EXECUTABLE=$(which python)).
"""

import pathlib
import sys

import numpy as np
import pytest
import warp as wp

sys.path.insert(0, str(pathlib.Path(__file__).parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "examples"))

from harness import BUILD_DIRS  # noqa: E402

if not any(any(d.glob("_ostrich_cpu*.so")) for d in BUILD_DIRS):
    pytest.skip("C++ engine module _ostrich_cpu not built", allow_module_level=True)

from harness import Pair  # noqa: E402
from harness import warp_config  # noqa: E402
from helhest.common import create_helhest_model  # noqa: E402
from ostrich.core.model_builder import OstrichModelBuilder  # noqa: E402

import newton  # noqa: E402

wp.init()

DT = 0.01
WHEEL_DOFS = slice(6, 9)


def helhest(aniso=False, effort_limit=None):
    b = OstrichModelBuilder()
    b.rigid_gap = 0.1
    b.add_ground_plane()
    kw = dict(friction_long_left_right=0.9, friction_long_rear=0.6) if aniso else {}
    create_helhest_model(b, xform=wp.transform(wp.vec3(0, 0, 0.4), wp.quat_identity()), is_visible=False,
                         control_mode="velocity", k_p=150.0, k_d=0.0, **kw)
    model = b.finalize_replicated(num_worlds=1, gravity=-9.81)
    if effort_limit is not None:
        e = model.joint_effort_limit.numpy()
        e[WHEEL_DOFS] = effort_limit
        model.joint_effort_limit.assign(e)
    return model


def sliding_box():
    b = OstrichModelBuilder()
    b.rigid_gap = 0.1
    b.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
    body = b.add_body(xform=wp.transform(wp.vec3(0, 0, 0.11), wp.quat_rpy(0.0, 0.0, 0.3)))
    b.add_shape_box(body, hx=0.2, hy=0.15, hz=0.1, cfg=newton.ModelBuilder.ShapeConfig(density=500.0, mu=0.5))
    return b.finalize_replicated(num_worlds=1, gravity=-9.81)


def dropped_shapes():
    """A sphere, a nearly upright cylinder (tripod contacts) and a tilted box falling onto the ground."""
    b = OstrichModelBuilder()
    b.rigid_gap = 0.1
    b.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.6))
    cfg = newton.ModelBuilder.ShapeConfig(density=500.0, mu=0.6)
    body = b.add_body(xform=wp.transform(wp.vec3(0, 0, 0.2), wp.quat_identity()))
    b.add_shape_sphere(body, radius=0.1, cfg=cfg)
    body = b.add_body(xform=wp.transform(wp.vec3(1, 0, 0.25), wp.quat_rpy(0.15, 0.1, 0.0)))
    b.add_shape_cylinder(body, radius=0.15, half_height=0.1, cfg=cfg)
    body = b.add_body(xform=wp.transform(wp.vec3(-1, 0, 0.3), wp.quat_rpy(0.4, 0.3, 0.2)))
    b.add_shape_box(body, hx=0.2, hy=0.15, hz=0.1, cfg=cfg)
    return b.finalize_replicated(num_worlds=1, gravity=-9.81)


def pendulum():
    b = OstrichModelBuilder()
    body = b.add_link(xform=wp.transform(wp.vec3(0.5, 0, 1.0), wp.quat_identity()))
    b.add_shape_capsule(body, radius=0.05, half_height=0.25,
                        xform=wp.transform(wp.vec3(), wp.quat_rpy(0.0, 1.5708, 0.0)),
                        cfg=newton.ModelBuilder.ShapeConfig(density=1000.0))
    joint = b.add_joint_revolute(parent=-1, child=body, axis=(0.0, 1.0, 0.0),
                                 parent_xform=wp.transform(wp.vec3(0, 0, 1.0), wp.quat_identity()),
                                 child_xform=wp.transform(wp.vec3(-0.5, 0, 0), wp.quat_identity()))
    b.add_articulation([joint])
    return b.finalize_replicated(num_worlds=1, gravity=-9.81)


def scene(name):
    if name == "helhest_turn":
        return helhest(), [2.0, 8.0, 5.0], None
    if name == "helhest_aniso":
        return helhest(aniso=True), [2.0, 8.0, 5.0], None
    if name == "helhest_effort_cap":  # 8 rad/s demanded, 15 Nm allowed: the cap binds
        return helhest(effort_limit=15.0), [8.0, 8.0, 8.0], None
    if name == "sliding_box":
        return sliding_box(), None, [2.0, 0.5, 0.0, 0.0, 0.0, 0.0]
    if name == "dropped_shapes":
        return dropped_shapes(), None, None
    if name == "pendulum":
        return pendulum(), None, None
    raise ValueError(name)


def run(name, wcfg, steps, solver="pcr"):
    model, wheel_targets, initial_qd = scene(name)
    pair = Pair(model, wcfg, solver=solver)
    if wheel_targets is not None:
        tv = np.zeros((1, model.joint_dof_count), np.float32)
        tv[0, WHEEL_DOFS] = wheel_targets
        wp.copy(pair.control.joint_target_vel, wp.array(tv, dtype=wp.float32))
    results = []
    for k in range(steps):
        if k == 10 and initial_qd is not None:  # after landing, kick the body
            qd = pair.state.body_qd.numpy()
            qd[0] = initial_qd
            pair.state.body_qd.assign(qd)
        results.append(pair.step(DT))
    return results


def worst(results):
    return {key: max(r[key] for r in results) for key in ("pos", "rot", "vel", "lam")}


SCENES = ["helhest_turn", "helhest_aniso", "helhest_effort_cap", "sliding_box", "pendulum"]


@pytest.mark.parametrize("name", SCENES)
def test_first_iteration(name):
    """One Newton iteration: residuals, Jacobians, linear system and integrator, no friction yet.

    Most steps agree to ~1e-7. The bound is set by touchdown steps, where the single unconverged
    linear solve is ill-conditioned: there Warp on CPU and Warp on GPU differ by 6e-5 in velocity
    from identical inputs, and the C++ engine (double precision) by 2.6e-4 (helhest_effort_cap,
    step 13; the neighbouring steps agree to ~1e-8).
    """
    d = worst(run(name, warp_config(nr_max_iters=1, nr_min_iters=0), steps=30))
    assert d["pos"] < 1e-5 and d["rot"] < 1e-5, d
    assert d["vel"] < 5e-4, d
    assert d["lam"] < 5e-3, d


@pytest.mark.parametrize("name", SCENES)
def test_default_config(name):
    """The default engine configuration, as simulations run it.

    With 16 Newton iterations, Newton often does not converge (Helhest landing: 4 of the first 40
    steps reach ||R||^2 <= atol^2). Both engines then follow the same iterates until roundoff,
    amplified by the lagged friction fixed point, splits the sequence, and each selects the best
    of its own iterates. A single step can then differ by ~1 mm (helhest_turn, step 15), and Warp
    on CPU vs GPU splits the same way. So: typical steps must agree to roundoff, outliers must stay
    small. Exact agreement is tested where it is deterministic, in the other two tests.
    """
    results = run(name, warp_config(), steps=40)
    vel = np.array([r["vel"] for r in results])
    assert np.median(vel) < 3e-4, f"median velocity difference {np.median(vel):.2e}"
    d = worst(results)
    assert d["pos"] < 2e-3 and d["rot"] < 4e-3, d
    assert d["vel"] < 0.1, d


@pytest.mark.parametrize("solver", ["pcr", "direct"])
@pytest.mark.parametrize("name", ["helhest_turn", "helhest_aniso", "sliding_box"])
def test_converged(name, solver):
    """Newton run to a tight tolerance: both engines must find the same root, with either solver.

    Only steps where the C++ engine converged are compared. Through contact transitions (Helhest
    landing, steps 5-13) Newton stalls at ||R||^2 ~ 1e-5 even in double precision with an exact
    linear solve: the lagged friction weight is a relaxed fixed point, not a Newton update.
    Warp in float32 never reaches the tolerance; its best iterate sits within ~1e-10 of the root.
    """
    cfg = warp_config(nr_max_iters=60, nr_min_iters=2, nr_atol=1e-7, linear_max_iters=200, linear_tol=1e-9,
                      linear_atol=1e-10)
    results = run(name, cfg, steps=15, solver=solver)
    k_min = cfg.nr.backtrack_min_iter
    done = [r for r in results if np.min(r["cpp_energies"][min(k_min, len(r["cpp_energies"]) - 1):]) <= cfg.nr.atol**2]
    assert len(done) >= 3, f"only {len(done)} of {len(results)} steps converged"
    d = worst(done)
    assert d["pos"] < 2e-6 and d["rot"] < 2e-6, d
    assert d["vel"] < 1e-4, d
    assert d["lam"] < 5e-3, d


def _world_contacts(c, body_q, shape_body):
    """Contacts as (shape0, shape1, world point0, world point1, normal, t0, t1), sorted for matching."""

    def to_world(b, p):
        if b < 0:
            return np.asarray(p, float)
        x, y, z, w = body_q[b, 3:]
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        return R @ np.asarray(p, float) + body_q[b, :3]

    rows = []
    for i in range(len(c["shape0"])):
        s0, s1 = int(c["shape0"][i]), int(c["shape1"][i])
        rows.append((s0, s1, to_world(shape_body[s0], c["point0"][i]), to_world(shape_body[s1], c["point1"][i]),
                     np.asarray(c["normal"][i], float), float(c["thickness0"][i]), float(c["thickness1"][i])))
    return sorted(rows, key=lambda r: (r[0], r[1], round(r[2][0], 3), round(r[2][1], 3), round(r[2][2], 3)))


@pytest.mark.parametrize("name", ["helhest_turn", "sliding_box", "dropped_shapes"])
def test_collision(name):
    """The C++ collide() reproduces the contacts the Warp engine used, along a Warp run.

    Typical agreement is ~1e-7 (float32). One known exception: a cylinder resting almost exactly
    upright (dropped_shapes, steps 19-20). Newton picks the deepest rim point by normalising a
    vector of length sin(tilt) ~ 3e-5, so float32 roundoff puts Warp's point ~2 mm off the
    cylinder surface; the C++ point (double) lies on it. Hence: median 1e-6, max 1 cm.
    """
    import json

    from ostrich.export import export_model

    model, wheel_targets, kick = scene(name)
    pair = Pair(model, warp_config())
    if wheel_targets is not None:
        tv = np.zeros((1, model.joint_dof_count), np.float32)
        tv[0, WHEEL_DOFS] = wheel_targets
        wp.copy(pair.control.joint_target_vel, wp.array(tv, dtype=wp.float32))
    text = export_model(model)
    cm = pair.cpu.parse_model(text)
    shape_body = [s["body"] for s in json.loads(text)["shapes"]]
    errors = []
    for k in range(80):
        if k == 10 and kick is not None:
            qd = pair.state.body_qd.numpy()
            qd[0] = kick
            pair.state.body_qd.assign(qd)
        body_q = pair.state.body_q.numpy().astype(float)
        mine = _world_contacts(pair.cpu.collide(cm, body_q), body_q, shape_body)
        pair.step(DT)
        theirs = _world_contacts(pair.contacts(), body_q, shape_body)
        assert [r[:2] for r in mine] == [r[:2] for r in theirs], f"step {k}: different contact sets"
        for a, b in zip(mine, theirs):
            errors.append(max(np.abs(a[2] - b[2]).max(), np.abs(a[3] - b[3]).max(), np.abs(a[4] - b[4]).max(),
                              abs(a[5] - b[5]), abs(a[6] - b[6])))
    assert len(errors) > 0
    assert np.median(errors) < 1e-6, np.median(errors)
    assert max(errors) < 1e-2, max(errors)


def test_standalone_trajectory():
    """Helhest drives a 3 s turn on the C++ engine alone (its own collision) and on Warp alone.

    Measured: the chassis stays within ~1.3 mm and 0.01 deg of the Warp run, with no growth."""
    from harness import cpu_config

    from ostrich.export import export_model

    model, targets, _ = scene("helhest_turn")
    pair = Pair(model, warp_config())
    tv = np.zeros((1, model.joint_dof_count), np.float32)
    tv[0, WHEEL_DOFS] = targets
    wp.copy(pair.control.joint_target_vel, wp.array(tv, dtype=wp.float32))
    cpu = pair.cpu
    cm = cpu.parse_model(export_model(model))
    engine = cpu.Engine(cm, cpu_config(cpu, warp_config(), "pcr"))
    body_q = pair.state.body_q.numpy().astype(float)
    body_qd = pair.state.body_qd.numpy().astype(float)
    zeros_f, zeros_pos = np.zeros_like(body_qd), np.zeros(model.joint_dof_count)
    for _ in range(300):
        body_q, body_qd, *_ = engine.step(body_q, body_qd, zeros_f, zeros_pos, tv[0].astype(float),
                                          **cpu.collide(cm, body_q), dt=DT)
        pair.step(DT)
    w = pair.state.body_q.numpy()[0]
    assert np.linalg.norm(body_q[0, :3] - w[:3]) < 5e-3
    assert abs(abs(np.dot(body_q[0, 3:], w[3:])) - 1.0) < 1e-6  # ~0.1 deg
