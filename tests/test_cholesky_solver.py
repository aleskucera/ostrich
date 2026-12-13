"""Direct Cholesky solve (linear.solver="cholesky") against dense solves.

Same scene and helpers as test_deflation.py: a velocity-controlled 3-link chain next to a
box resting on the ground (joint, control and contact rows).
"""
import newton
import numpy as np
import pytest
import warp as wp
from ostrich.core.engine_config import LinearSolverConfig
from ostrich.optim import DirectCholesky
from ostrich.simulation.trajectory_buffer import TrajectoryBuffer

from test_deflation import DT, SolveRecorder, _backward, build_chain_and_box, dense_system, make_engine, rollout

pytestmark = pytest.mark.skipif(not wp.get_cuda_device_count(), reason="needs a CUDA device")


@pytest.fixture(scope="module")
def model():
    return build_chain_and_box()


def _cholesky_engine(model, steps, refine_steps=1, block_size=None, precision="float64", **kwargs):
    engine = make_engine(model, steps, LinearSolverConfig(solver="cholesky", cholesky_refine_steps=refine_steps,
                                                          cholesky_precision=precision), **kwargs)
    if block_size is not None:                     # several blocks on this small system
        direct = DirectCholesky(engine, engine.config.linear.regularization, block_size=block_size,
                                precision=precision)
        engine.direct = engine.preconditioner.direct = engine.cr_solver.direct = direct
    return engine


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("block_size", [None, 8])
@pytest.mark.parametrize("refine_steps", [0, 1])
def test_cholesky_matches_dense_solve(model, refine_steps, block_size, precision):
    engine = _cholesky_engine(model, 10, refine_steps, block_size, precision)
    rec = SolveRecorder(engine)
    rollout(model, engine, 10)
    errors = np.array([e for e, _ in rec.records])
    assert any(n > 0 for _, n in rec.records), "scene must produce contact rows"
    if block_size is not None:
        assert int(engine.direct.n_blocks.numpy().max()) >= 3, "the test needs several blocks"
    assert errors.max() < 1e-4, f"max rel. error vs dense solve {errors.max():.1e}"
    assert int(engine.direct.factor_failure.numpy().max()) == 0
    assert int(engine.cr_solver.iter_count.numpy()[0]) == 1 + refine_steps


def test_cholesky_factor_of_active_block(model):
    """L Lᵀ equals the dense active block of A in the order of perm; identity on the padding."""
    engine = _cholesky_engine(model, 10, block_size=8)
    rollout(model, engine, 10)
    engine.preconditioner.update()
    d = engine.direct
    Ad, _, act = dense_system(engine.A_op, engine.data.rhs)
    n = int(d.n_act.numpy()[0])
    perm = d.perm.numpy()[0][:n]
    assert np.array_equal(perm, act)
    m = int(d.n_blocks.numpy()[0]) * d.B
    L = np.tril(d.L.numpy()[0][:m, :m].astype(np.float64))
    LLt = L @ L.T
    np.testing.assert_allclose(LLt[:n, :n], Ad, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(LLt[n:, n:], np.eye(m - n), atol=1e-6)


def test_cholesky_step_under_graph_capture(model):
    engine = _cholesky_engine(model, 2)
    state_in, state_out = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
    control = model.control()
    contacts = model.collide(state_in)
    engine.step(state_in, state_out, control, contacts, DT)       # compile kernels before capture
    with wp.ScopedCapture() as capture:
        engine.step(state_in, state_out, control, contacts, DT)
    wp.capture_launch(capture.graph)
    assert np.all(np.isfinite(state_out.body_qd.numpy()))


def test_cholesky_adjoint_matches_dense_adjoint(model):
    steps = 8
    engine = _cholesky_engine(model, steps)
    buffer = TrajectoryBuffer(data=engine.data, contacts=engine.ostrich_contacts, dims=engine.dims,
                              num_steps=steps, device=model.device)
    rollout(model, engine, steps, buffer)
    seed = np.random.default_rng(0).standard_normal(engine.data.body_vel_grad.numpy().shape).astype(np.float32)
    g = _backward(engine, buffer, steps, seed)

    def dense_solve(A, b, x, preconditioner, iters, tol, atol, log=False):
        Ad, bd, act = dense_system(A, b)
        full = np.zeros(x.shape, dtype=np.float32)
        full[0, act] = np.linalg.solve(Ad, bd)
        x.assign(full)

    engine.cr_solver.solve = dense_solve
    try:
        g_ref = _backward(engine, buffer, steps, seed)
    finally:
        del engine.cr_solver.solve
    rel = np.linalg.norm(g - g_ref) / np.linalg.norm(g_ref)
    assert rel < 1e-3, f"rel. gradient error {rel:.1e}"


def test_cholesky_config_validation():
    with pytest.raises(ValueError):
        LinearSolverConfig(solver="cholesky", deflation="joint_control")
    with pytest.raises(ValueError):
        LinearSolverConfig(solver="lu")
    with pytest.raises(ValueError):
        LinearSolverConfig(solver="cholesky", cholesky_precision="float16")
