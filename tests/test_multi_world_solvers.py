"""The linear solvers on a batch of different worlds: every world against its own dense solve.

Scene of test_deflation.py in 4 worlds that differ in the box pose (resting, tilted, in the
air, shifted) and in the chain's target velocities, so the worlds have different systems and
different numbers of active rows.
"""
import newton
import numpy as np
import pytest
import warp as wp
from ostrich.core.engine_config import LinearSolverConfig
from ostrich.optim import DirectCholesky

from test_deflation import DT, KAPORIN, LINKS, RHO_PIVOTED, TIGHT, build_chain_and_box, dense_system, make_engine

pytestmark = pytest.mark.skipif(not wp.get_cuda_device_count(), reason="needs a CUDA device")

W, STEPS = 4, 6
BOX_POSE = [(3.0, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0),
            (3.0, 0.0, 0.21, 0.0, 0.0499792, 0.0, 0.9987503),        # 0.1 rad about y: rests on an edge
            (3.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),                     # in the air: no contact rows
            (2.5, 0.4, 0.2, 0.0, 0.0, 0.0, 1.0)]
CHAIN_VEL = [(1.0, -0.5, 0.5), (0.0, 0.0, 0.0), (2.0, 1.0, -1.0), (-1.0, 0.3, 0.8)]


@pytest.fixture(scope="module")
def model():
    model = build_chain_and_box(W)
    q = model.joint_q.numpy().reshape(W, -1)
    q[:, LINKS:LINKS + 7] = BOX_POSE
    model.joint_q.assign(q.ravel())
    return model


def solve_errors(model, linear, block_size=None):
    """Rel. error against the dense solve (solves, W), and the active row counts (solves, W)."""
    engine = make_engine(model, STEPS, linear)
    if block_size is not None:
        engine.direct = engine.preconditioner.direct = engine.cr_solver.direct = DirectCholesky(
            engine, linear.regularization, block_size=block_size)
    orig, errors, n_act = engine.cr_solver.solve, [], []

    def checked(A, b, x, **kwargs):
        orig(A=A, b=b, x=x, **kwargs)
        err, n = [], []
        for w in range(W):
            Ad, bd, act = dense_system(A, b, w)
            xr = np.linalg.solve(Ad, bd)
            err.append(np.linalg.norm(x.numpy()[w, act] - xr) / max(np.linalg.norm(xr), 1e-30))
            n.append(len(act))
        errors.append(err)
        n_act.append(n)

    engine.cr_solver.solve = checked
    states = [model.state() for _ in range(STEPS + 1)]
    newton.eval_fk(model, model.joint_q, model.joint_qd, states[0])
    control = model.control()
    targets = np.zeros((W, model.joint_dof_count // W), dtype=np.float32)
    targets[:, :LINKS] = CHAIN_VEL
    control.joint_target_vel.assign(targets.ravel())
    for i in range(STEPS):
        states[i].clear_forces()
        engine.step(states[i], states[i + 1], control, model.collide(states[i]), DT)
    return engine, np.array(errors), np.array(n_act)


@pytest.mark.parametrize("linear, block_size, bound", [
    (dict(deflation="joint_control", deflation_strength_rows=4, deflation_row_score="rho", **TIGHT), None, 1e-3),
    (dict(deflation="joint_control", deflation_strength_rows=4, **TIGHT), None, 1e-3),
    (dict(**RHO_PIVOTED, **TIGHT), None, 1e-3),
    (dict(**KAPORIN, **TIGHT), None, 1e-3),
    (dict(deflation="stiffness_from_bodies", **TIGHT), None, 1e-3),
    (dict(solver="cholesky", cholesky_refine_steps=0), None, 1e-4),
    (dict(solver="cholesky", cholesky_refine_steps=0), 8, 1e-4),
], ids=["dpcr-rho", "dpcr-strength", "rho-pivoted", "kaporin", "bodies", "cholesky", "cholesky-B8"])
def test_every_world_matches_its_dense_solve(model, linear, block_size, bound):
    engine, errors, n_act = solve_errors(model, LinearSolverConfig(**linear), block_size)
    assert len(set(n_act[-1])) > 1, "the worlds must have different numbers of active rows"
    assert errors.max() < bound, f"max rel. error per world {errors.max(axis=0)}"
    if block_size is not None:
        assert len(set(engine.direct.n_blocks.numpy())) > 1, "the worlds must have different block counts"
