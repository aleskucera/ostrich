"""Stiffness-from-bodies (linear.deflation="stiffness_from_bodies") against dense solves.

Scenes: the chain and box of test_deflation.py, and the same with a second box stacked on the
first, which adds contacts between two moving bodies.
"""
import newton
import numpy as np
import pytest
import warp as wp
from ostrich.core.engine_config import AdjointConfig, LinearSolverConfig
from ostrich.optim.body_deflation import E_SHIFT, MOTIONS
from ostrich.simulation.trajectory_buffer import TrajectoryBuffer

from test_deflation import (DT, TIGHT, SolveRecorder, _backward, build_chain_and_box, dense_system, make_engine,
                            rollout)

BODIES = dict(deflation="stiffness_from_bodies")


@pytest.fixture(scope="module", params=[False, True], ids=["box", "stacked"])
def model(request):
    return build_chain_and_box(stacked=request.param)


def test_matches_dense_solve(model):
    engine = make_engine(model, 10, LinearSolverConfig(**BODIES, **TIGHT))
    rec = SolveRecorder(engine)
    rollout(model, engine, 10)
    errors = np.array([e for e, _ in rec.records])
    assert any(n > 0 for _, n in rec.records), "scene must produce contact rows"
    assert errors.max() < 1e-3, f"max rel. error vs dense solve {errors.max():.1e}"
    assert int(engine.deflation.factor_failure.numpy().max()) == 0


def test_build_matches_dense_reference(model):
    """D, span(Z₂), A_F Z₂ and the factor of E₂ equal a dense float64 construction."""
    engine = make_engine(model, 10, LinearSolverConfig(**BODIES))
    rollout(model, engine, 10)
    engine.preconditioner.update()
    df, nf = engine.deflation, engine.dims.offset_n
    A, _, act = dense_system(engine.A_op, engine.data.rhs)
    S, F = act < nf, act >= nf
    A_F = A[np.ix_(F, F)] - A[np.ix_(F, S)] @ np.linalg.solve(A[np.ix_(S, S)], A[np.ix_(S, F)])
    d = np.diag(A_F)
    np.testing.assert_allclose(df.inv_d.numpy()[0, act[F]], 1.0 / d, rtol=1e-3)

    data = engine.A_op.data
    J, bidx = data.J_values.numpy()[0], data.constraint_body_idx.numpy()[0]
    Iinv, minv, T = data.world_inv_inertia.numpy()[0], data.body_inv_mass.numpy()[0], df.T.numpy()[0]
    if model.body_count > 4:
        assert np.any((bidx[act[F]] >= 0).all(axis=1)), "stacked scene must have contacts between two bodies"
    Z = np.zeros((F.sum(), df.k2))
    for b, body in enumerate(df.slot_body.numpy()):
        Jb = np.zeros((F.sum(), 6))
        for i, r in enumerate(act[F]):
            for s in (0, 1):
                if bidx[r, s] == body:
                    Jb[i] += J[r, s]
        Z[:, MOTIONS * b:MOTIONS * (b + 1)] = (Jb / d[:, None]) @ T[b]
        # the motions capture as much stiffness as the top eigenvectors of L_bᵀ J_bᵀ D⁻¹ J_b L_b
        Lb = np.linalg.cholesky(np.block([[minv[body] * np.eye(3), np.zeros((3, 3))], [np.zeros((3, 3)), Iinv[body]]]))
        G = Lb.T @ (Jb.T / d) @ Jb @ Lb
        V = np.linalg.qr(np.linalg.solve(Lb, T[b].astype(np.float64)))[0]
        assert np.trace(V.T @ G @ V) > 0.99 * np.sort(np.linalg.eigvalsh(G))[-MOTIONS:].sum()
    D_gram = Z.T @ (d[:, None] * Z)
    for b in range(df.B):                                         # orthonormal within each body
        block = slice(MOTIONS * b, MOTIONS * (b + 1))
        np.testing.assert_allclose(D_gram[block, block], np.eye(MOTIONS), atol=1e-3)
    AZ = A_F @ Z
    np.testing.assert_allclose(df.AZt.numpy()[0][:, act[F]].T, AZ, atol=1e-3 * np.abs(AZ).max())
    assert not df.AZt.numpy()[0][:, act[S]].any()
    L = np.tril(df.L.numpy()[0]).astype(np.float64)
    E = Z.T @ AZ + E_SHIFT * np.eye(df.k2)
    np.testing.assert_allclose(L @ L.T, E, atol=1e-3 * np.abs(E).max())


def test_failed_world_falls_back_to_joint_control(model):
    """A non-finite E₂ switches Z₂ off; the solve is then plain joint/control DPCR and still right."""
    engine = make_engine(model, 10, LinearSolverConfig(**BODIES, **TIGHT))
    rollout(model, engine, 10)
    df, cholesky = engine.deflation, engine.deflation._tile_cholesky
    df._tile_cholesky = _nan_factor
    try:
        engine.preconditioner.update()
    finally:
        df._tile_cholesky = cholesky
    assert df.factor_failure.numpy().tolist() == [1]
    b = wp.clone(engine.data.rhs)
    x = wp.zeros_like(b)
    engine.cr_solver.solve(A=engine.A_op, b=b, x=x, preconditioner=engine.preconditioner, iters=64, tol=1e-6,
                           atol=1e-8)
    A, bd, act = dense_system(engine.A_op, b)
    ref = np.linalg.solve(A, bd)
    assert np.linalg.norm(x.numpy()[0, act] - ref) < 1e-3 * np.linalg.norm(ref)


@wp.kernel(module="unique", enable_backward=False)
def _nan_factor(E: wp.array(dtype=wp.float32, ndim=3), L: wp.array(dtype=wp.float32, ndim=3)):
    w, i = wp.tid()
    if i == 0:
        L[w, 0, 0] = wp.nan


@pytest.mark.skipif(not wp.get_cuda_device_count(), reason="needs a CUDA device")
def test_step_under_graph_capture(model):
    engine = make_engine(model, 2, LinearSolverConfig(**BODIES))
    state_in, state_out = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
    control, contacts = model.control(), model.collide(state_in)
    engine.step(state_in, state_out, control, contacts, DT)       # compile kernels before capture
    eager = state_out.body_qd.numpy()
    engine = make_engine(model, 2, LinearSolverConfig(**BODIES))
    with wp.ScopedCapture() as capture:
        engine.step(state_in, state_out, control, contacts, DT)
    wp.capture_launch(capture.graph)
    np.testing.assert_allclose(state_out.body_qd.numpy(), eager, atol=1e-3)


def test_adjoint_matches_dense_adjoint(model):
    steps = 8
    engine = make_engine(model, steps, LinearSolverConfig(**BODIES, **TIGHT))
    buffer = TrajectoryBuffer(data=engine.data, contacts=engine.ostrich_contacts, dims=engine.dims,
                              num_steps=steps, device=model.device)
    rollout(model, engine, steps, buffer)
    seed = np.random.default_rng(0).standard_normal(engine.data.body_vel_grad.numpy().shape).astype(np.float32)
    g = _backward(engine, buffer, steps, seed)

    def dense_solve(A, b, x, **_):
        Ad, bd, act = dense_system(A, b)
        full = np.zeros(x.shape, dtype=np.float32)
        full[0, act] = np.linalg.solve(Ad, bd)
        x.assign(full)

    engine.cr_solver.solve = dense_solve
    g_ref = _backward(engine, buffer, steps, seed)
    rel = np.linalg.norm(g - g_ref) / np.linalg.norm(g_ref)
    assert rel < 1e-3, f"rel. gradient error {rel:.1e}"


def test_unsupported_options_raise(model):
    with pytest.raises(ValueError, match="strength_rows"):
        LinearSolverConfig(**BODIES, deflation_strength_rows=4)
    with pytest.raises(ValueError, match="reuse_deflation_factor"):
        make_engine(model, 2, LinearSolverConfig(**BODIES), AdjointConfig(reuse_deflation_factor=True))
