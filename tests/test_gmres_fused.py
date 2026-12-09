"""linear.solver="gmres_fused" (one-launch GMRES for nr.friction_model="fbsoc")
gives the same simulation as linear.solver="gmres": a stack of two boxes,
kicked into sliding, under the fbsoc friction model."""
import dataclasses

import newton
import numpy as np
import pytest
import warp as wp
from ostrich.core.engine import OstrichEngine
from ostrich.core.engine_config import OstrichEngineConfig
from ostrich.core.logging_config import LoggingConfig
from ostrich.core.model_builder import OstrichModelBuilder

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="gmres_fused is CUDA only")

DT = 0.01


def _build():
    b = OstrichModelBuilder()
    b.rigid_gap = 0.01
    b.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
    for k in range(2):
        body = b.add_body(mass=1.0, xform=wp.transform(wp.vec3(0.03 * k, 0.0, 0.05 + 0.1 * k), wp.quat_identity()))
        b.add_shape_box(body=body, hx=0.2, hy=0.15, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
    return b.finalize_replicated(num_worlds=1, gravity=-9.81)


def _run(model, solver):
    base = OstrichEngineConfig()
    cfg = dataclasses.replace(
        base,
        nr=dataclasses.replace(base.nr, friction_model="fbsoc", max_iters=12, atol=1e-5),
        linear=dataclasses.replace(base.linear, solver=solver, max_iters=30, tol=1e-6, atol=1e-9),
        compliance=dataclasses.replace(base.compliance, contact=0.0),
    )
    engine = OstrichEngine(model=model, sim_steps=35, config=cfg, logging_config=LoggingConfig())
    s_in, s_out = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s_in)
    ctrl = model.control()
    for step in range(35):  # ends mid-slide
        if step == 20:  # kick the bottom box sideways
            qd = s_in.body_qd.numpy()
            qd.reshape(-1, 6)[0, 0] = 2.0
            wp.copy(s_in.body_qd, wp.array(qd, dtype=wp.spatial_vector).reshape(s_in.body_qd.shape))
        engine.step(s_in, s_out, ctrl, model.collide(s_in), DT)
        s_in, s_out = s_out, s_in
    return s_in.body_q.numpy().reshape(-1, 7), s_in.body_qd.numpy().reshape(-1, 6)


def test_gmres_fused_matches_gmres():
    model = _build()
    q_ref, qd_ref = _run(model, "gmres")
    q, qd = _run(model, "gmres_fused")
    assert np.all(np.isfinite(q))
    np.testing.assert_allclose(q[:, :3], q_ref[:, :3], atol=1e-4)
    np.testing.assert_allclose(qd, qd_ref, atol=1e-3)
    assert qd_ref[0, 0] > 0.1  # the bottom box is actually sliding
