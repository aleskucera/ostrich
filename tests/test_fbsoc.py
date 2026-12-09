"""nr.friction_model="fbsoc" (optim/fbsoc.py): the residual's derivatives,
analytic box scenes, the linear contact gap, moving shapes and driven belts,
and the configurations it refuses."""
import dataclasses

import newton
import numpy as np
import pytest
import warp as wp
from ostrich import JointMode
from ostrich.core.engine import OstrichEngine
from ostrich.core.engine_config import OstrichEngineConfig
from ostrich.core.logging_config import LoggingConfig
from ostrich.core.model_builder import OstrichModelBuilder
from ostrich.optim.fbsoc import fbsoc_residual

G_ACC = 9.81


def _config(**nr):
    base = OstrichEngineConfig()
    nr = dict(dict(friction_model="fbsoc", contact_gap="linear", atol=1e-4, max_iters=16), **nr)
    return dataclasses.replace(
        base,
        nr=dataclasses.replace(base.nr, **nr),
        linear=dataclasses.replace(base.linear, solver="gmres", max_iters=30, tol=1e-6, atol=1e-9),
    )


def _engine(model, cfg, steps):
    return OstrichEngine(model=model, sim_steps=steps, config=cfg, logging_config=LoggingConfig())


def _box_inertia(m, hx, hy, hz):
    return wp.mat33(m * (hy * hy + hz * hz) / 3.0, 0.0, 0.0,
                    0.0, m * (hx * hx + hz * hz) / 3.0, 0.0,
                    0.0, 0.0, m * (hx * hx + hy * hy) / 3.0)


# --------------------------------------------------------------------------
# The cone function: G and E against central differences
# --------------------------------------------------------------------------
@wp.kernel
def _residual_kernel(p: wp.array(dtype=wp.float32, ndim=2), dt: float, rho: float, c_n: float, c_t: float,
                     mu: float, res: wp.array(dtype=wp.vec3), G: wp.array(dtype=wp.mat33),
                     E: wp.array(dtype=wp.mat33)):
    i = wp.tid()
    # p: (fn, f1, f2, s, v1, v2)
    r, g, e = fbsoc_residual(mu, p[i, 0], wp.vec2(p[i, 1], p[i, 2]), p[i, 3], wp.vec2(p[i, 4], p[i, 5]),
                             dt, rho, c_n, c_t)
    res[i] = r
    G[i] = g
    E[i] = e


def _residual_and_finite_differences(c_n, c_t, dt=0.01, rho=100.0, mu=0.5, n=32):
    """G, E at random generic points and the central differences of res."""
    rng = np.random.default_rng(0)
    p0 = np.column_stack([rng.uniform(0.0, 20.0, n), rng.uniform(-10.0, 10.0, (n, 2)),
                          rng.uniform(-0.01, 0.01, n), rng.uniform(-1.0, 1.0, (n, 2))]).astype(np.float32)
    h = np.array([1e-2, 1e-2, 1e-2, 1e-5, 1e-3, 1e-3], np.float32)  # per input, in its units

    def evaluate(p):
        res = wp.zeros(len(p), dtype=wp.vec3)
        G, E = wp.zeros(len(p), dtype=wp.mat33), wp.zeros(len(p), dtype=wp.mat33)
        wp.launch(_residual_kernel, dim=len(p), inputs=[wp.array(p, dtype=wp.float32), dt, rho, c_n, c_t, mu],
                  outputs=[res, G, E])
        return res.numpy().astype(np.float64), G.numpy(), E.numpy()

    _, G, E = evaluate(p0)
    fd = np.zeros((n, 3, 6))
    for j in range(6):
        dp = np.zeros_like(p0)
        dp[:, j] = h[j]
        fd[:, :, j] = (evaluate(p0 + dp)[0] - evaluate(p0 - dp)[0]) / (2.0 * h[j])
    # G = d res / d(v_n, v_t), v_n entering through the gap s = ... + dt v_n;
    # E = d res / d(lambda_n, lambda_f)
    G_fd = np.concatenate([fd[:, :, 3:4] * dt, fd[:, :, 4:]], axis=2)
    return G, G_fd, E, fd[:, :, :3]


@pytest.mark.parametrize("c_n, c_t", [(0.0, 0.0), (0.05, 0.02)])  # compliances / dt
def test_residual_derivatives_match_finite_differences(c_n, c_t):
    G, G_fd, E, E_fd = _residual_and_finite_differences(c_n, c_t)
    np.testing.assert_allclose(G, G_fd, rtol=1e-2, atol=1e-3 * np.abs(G_fd).max())
    np.testing.assert_allclose(E, E_fd, rtol=1e-2, atol=1e-3 * np.abs(E_fd).max())


# --------------------------------------------------------------------------
# Boxes: analytic sliding speed, a heavy stack at rest
# --------------------------------------------------------------------------
@wp.kernel
def _push(body_f: wp.array(dtype=wp.spatial_vector), f: wp.spatial_vector):
    body_f[wp.tid()] = f


def _boxes(masses, mu=0.5):
    b = OstrichModelBuilder()
    b.rigid_gap = 0.01
    b.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=mu))
    for i, m in enumerate(masses):
        body = b.add_body(mass=m, inertia=_box_inertia(m, 0.1, 0.1, 0.1),
                          xform=wp.transform((0.0, 0.0, 0.1 * (2 * i + 1) + 1e-3 * (i + 1)), wp.quat_identity()))
        b.add_shape_box(body=body, hx=0.1, hy=0.1, hz=0.1, cfg=newton.ModelBuilder.ShapeConfig(mu=mu, density=0.0))
    return b.finalize_replicated(num_worlds=1, gravity=-G_ACC)


def test_pushed_box_slides_at_the_coulomb_rate():
    dt, settle, push, force, mu = 0.01, 50, 50, 8.0, 0.5
    model = _boxes([1.0], mu)
    e = _engine(model, _config(), settle + push)
    a, b = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, a)
    for k in range(settle + push):
        if k >= settle:
            wp.launch(_push, dim=1, inputs=[a.body_f, wp.spatial_vector(force, 0.0, 0.0, 0.0, 0.0, 0.0)])
        e.step(a, b, model.control(), model.collide(a), dt)
        a, b = b, a
    v_analytic = (force - mu * G_ACC) * push * dt  # 1.5475 m/s
    assert a.body_qd.numpy().reshape(-1, 6)[0, 0] == pytest.approx(v_analytic, abs=2e-3)


def test_heavy_stack_rests():
    model = _boxes([1.0, 10.0, 100.0, 1000.0])
    e = _engine(model, _config(), 60)
    a, b = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, a)
    iters = []
    for _ in range(60):
        e.step(a, b, model.control(), model.collide(a), 0.01)
        a, b = b, a
        iters.append(int(e.data.iter_count.numpy()[0]))
    q = a.body_q.numpy().reshape(-1, 7)
    z_rest = 0.1 * (2 * np.arange(4) + 1)
    assert np.abs(q[:, 2] - z_rest).max() < 5e-4
    assert np.abs(q[:, :2]).max() < 1e-4
    assert np.mean(iters) < 8


# --------------------------------------------------------------------------
# Linear gap: a rolling wheel does not sink
# --------------------------------------------------------------------------
def _rolling_wheel_sink(contact_gap):
    r, dt, v = 0.3, 0.05, 1.08  # 0.18 rad per step
    b = OstrichModelBuilder()
    b.rigid_gap = 0.05
    b.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=1.0))
    i = 0.4 * r * r
    body = b.add_body(mass=1.0, inertia=wp.mat33(i, 0.0, 0.0, 0.0, i, 0.0, 0.0, 0.0, i),
                      xform=wp.transform((0.0, 0.0, r), wp.quat_identity()))
    axis_y = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.5 * np.pi)
    b.add_shape_cylinder(body=body, xform=wp.transform((0.0, 0.0, 0.0), axis_y), radius=r, half_height=0.05,
                         cfg=newton.ModelBuilder.ShapeConfig(mu=1.0, density=0.0))
    model = b.finalize_replicated(num_worlds=1, gravity=-G_ACC)
    # Rigid (fbsoc_normal = 0), the wheel's two rim contacts leave the load
    # split undetermined and Newton can hunt between splits (mm bounces).
    cfg = _config(contact_gap=contact_gap)
    cfg = dataclasses.replace(cfg, compliance=dataclasses.replace(cfg.compliance, fbsoc_normal=1e-6))
    e = _engine(model, cfg, 40)
    a, c = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, a)
    wp.copy(a.body_qd, wp.array([[v, 0.0, 0.0, 0.0, v / r, 0.0]], dtype=wp.spatial_vector).reshape(a.body_qd.shape))
    z = []
    for _ in range(40):
        e.step(a, c, model.control(), model.collide(a), dt)
        a, c = c, a
        z.append(a.body_q.numpy().reshape(-1, 7)[0, 2])
    return r - min(z)


def test_linear_gap_keeps_a_rolling_wheel_on_the_ground():
    # Nonlinear gap: the body-fixed contact point rotates up by r(1 - cos θ)
    # within the step, the gap looks open, and the wheel sinks by about that.
    assert _rolling_wheel_sink("nonlinear") > 3e-3
    assert _rolling_wheel_sink("linear") < 2e-4


# --------------------------------------------------------------------------
# Moving shapes and driven belts: a sled whose underside is a belt
# --------------------------------------------------------------------------
SLED_MASS, MU = 10.0, 1.0


def _sled(driven=False, force_cap=1e6, wall=False):
    """A sled (box) with a thinner box underneath as its belt; optionally a
    slider body whose x velocity is the belt speed and a wall ahead."""
    b = OstrichModelBuilder()
    b.rigid_gap = 0.05
    g = newton.ModelBuilder.ShapeConfig(mu=MU)
    b.add_ground_plane(cfg=g)
    sled = b.add_body(mass=SLED_MASS, inertia=_box_inertia(SLED_MASS, 0.2, 0.15, 0.05),
                      xform=wp.transform((0.0, 0.0, 0.081), wp.quat_identity()))
    b.add_shape_box(body=sled, hx=0.2, hy=0.15, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(mu=MU, density=0.0))
    belt_shape = b.add_shape_box(body=sled, xform=wp.transform((0.0, 0.0, -0.06), wp.quat_identity()),
                                 hx=0.15, hy=0.15, hz=0.02, cfg=newton.ModelBuilder.ShapeConfig(mu=MU, density=0.0))
    belt = joint = None
    if driven:
        belt = b.add_link(xform=wp.transform((0.0, 0.0, -5.0), wp.quat_identity()), mass=1.0,
                          inertia=wp.mat33(0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01))
        joint = b.add_joint_prismatic(parent=-1, child=belt, parent_xform=wp.transform((0.0, 0.0, -5.0),
                                                                                       wp.quat_identity()),
                                      axis=(1.0, 0.0, 0.0), target_ke=4000.0, target_kd=0.0, effort_limit=force_cap,
                                      limit_lower=-1e9, limit_upper=1e9,
                                      custom_attributes={"joint_dof_mode": [JointMode.TARGET_VELOCITY]})
        b.add_articulation([joint])
    if wall:
        b.add_shape_box(-1, wp.transform((0.6, 0.0, 0.5), wp.quat_identity()), hx=0.1, hy=1.0, hz=0.5, cfg=g)
    return b.finalize_replicated(num_worlds=1, gravity=-G_ACC), sled, belt_shape, belt, joint


def _set_shape(arr, shape, value):
    a = arr.numpy()
    a[:, shape] = value
    wp.copy(arr, wp.array(a, dtype=arr.dtype, device=arr.device))


def _drive(model, e, ctrl, steps, dt=0.02):
    a, b = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, a)
    for _ in range(steps):
        e.step(a, b, ctrl, model.collide(a), dt)
        a, b = b, a
    return a.body_q.numpy().reshape(-1, 7), a.body_qd.numpy().reshape(-1, 6)


def test_moving_shape_drives_its_body():
    model, sled, belt_shape, _, _ = _sled()
    e = _engine(model, _config(), 100)
    # The belt's material runs backwards at 0.5 m/s relative to the sled; with
    # it sticking to the ground, the sled moves forward at 0.5 m/s.
    _set_shape(e.fbsoc.motion.lin, belt_shape, (-0.5, 0.0, 0.0))
    _, qd = _drive(model, e, model.control(), 100)
    assert qd[sled, 0] == pytest.approx(0.5, abs=5e-3)


def _driven_belt(force_cap, wall, target=0.5, steps=100):
    model, sled, belt_shape, belt, joint = _sled(driven=True, force_cap=force_cap, wall=wall)
    e = _engine(model, _config(), steps)
    m = e.fbsoc.motion
    _set_shape(m.belt_body, belt_shape, belt)
    _set_shape(m.belt_dir, belt_shape, (-1.0, 0.0, 0.0))  # material runs backwards at the belt speed
    ctrl = model.control()
    tv = ctrl.joint_target_vel.numpy().reshape(-1)
    tv[model.joint_qd_start.numpy().reshape(-1)[joint]] = target
    wp.copy(ctrl.joint_target_vel, wp.array(tv, dtype=wp.float32).reshape(ctrl.joint_target_vel.shape))
    q, qd = _drive(model, e, ctrl, steps)
    return q[sled], qd[sled, 0], qd[belt, 0]


def test_driven_belt_runs_at_the_commanded_speed():
    _, v_sled, s = _driven_belt(force_cap=1e6, wall=False)
    assert s == pytest.approx(0.5, abs=1e-2)
    assert v_sled == pytest.approx(s, abs=1e-2)


def test_driven_belt_stalls_against_a_wall_when_the_motor_is_weaker_than_traction():
    # Traction mu m g = 98 N > 30 N motor: the belt sticks to the ground and stops.
    q, v_sled, s = _driven_belt(force_cap=30.0, wall=True)
    assert q[0] > 0.25 - 1e-3  # at the wall (its face at x = 0.5, the sled's half length 0.2)
    assert abs(v_sled) < 1e-2
    assert abs(s) < 2e-2


def test_driven_belt_slips_against_a_wall_when_the_motor_is_stronger_than_traction():
    # 500 N motor > 98 N traction: the belt slides on the ground near full speed,
    # the drive delivering the traction force (servo error 98 N / 4000 N s/m).
    _, v_sled, s = _driven_belt(force_cap=500.0, wall=True)
    assert abs(v_sled) < 1e-2
    assert s == pytest.approx(0.5 - MU * SLED_MASS * G_ACC / 4000.0, abs=1e-2)


# --------------------------------------------------------------------------
# What fbsoc refuses
# --------------------------------------------------------------------------
def test_refuses_anisotropic_friction():
    b = OstrichModelBuilder()
    b.add_ground_plane()
    body = b.add_body(mass=1.0, xform=wp.transform((0.0, 0.0, 0.1), wp.quat_identity()))
    b.add_shape_box(body=body, hx=0.1, hy=0.1, hz=0.1,
                    cfg=newton.ModelBuilder.ShapeConfig(mu=0.5),
                    custom_attributes={"friction_axis_local": wp.vec3(0.0, 1.0, 0.0), "mu_perp": 0.2})
    model = b.finalize_replicated(num_worlds=1, gravity=-G_ACC)
    with pytest.raises(NotImplementedError, match="isotropic"):
        _engine(model, _config(), 1)


def test_refuses_step_backward():
    model = _boxes([1.0])
    e = _engine(model, _config(), 1)
    with pytest.raises(NotImplementedError, match="step_backward"):
        e.step_backward()
