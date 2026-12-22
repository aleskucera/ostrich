"""Deflated PCR (linear.deflation="joint_control" and "rho_pivoted") against dense solves.

Scene: a velocity-controlled 3-link chain hanging from a fixed pivot next to a box
resting on the ground, so the system has joint, control and contact rows.
"""
from types import SimpleNamespace

import newton
import numpy as np
import pytest
import warp as wp
from ostrich import JointMode
from ostrich.core.engine_config import AdjointConfig, LinearSolverConfig, OstrichEngineConfig
from ostrich.core.logging_config import LoggingConfig
from ostrich.core.model_builder import OstrichModelBuilder
from ostrich.optim import RowDeflation
from ostrich.optim import deflation as deflation_module
from ostrich.simulation.trajectory_buffer import TrajectoryBuffer

wp.init()

DT = 0.01
LINKS = 3
TIGHT = dict(max_iters=64, tol=1e-6, atol=1e-8)


def build_chain_and_box(num_worlds=1, stacked=False):
    builder = OstrichModelBuilder()
    builder.add_ground_plane()
    no_collision = newton.ModelBuilder.ShapeConfig(has_shape_collision=False)
    rot = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), -wp.pi * 0.5)
    joints, parent = [], -1
    for k in range(LINKS):
        link = builder.add_link()
        builder.add_shape_box(link, hx=0.25, hy=0.05, hz=0.05, cfg=no_collision)
        pxf = (wp.transform(p=wp.vec3(0.0, 0.0, 2.0), q=rot) if parent < 0
               else wp.transform(p=wp.vec3(0.25, 0.0, 0.0), q=wp.quat_identity()))
        joints.append(builder.add_joint_revolute(
            parent=parent, child=link, axis=wp.vec3(0.0, 1.0, 0.0), parent_xform=pxf,
            child_xform=wp.transform(p=wp.vec3(-0.25, 0.0, 0.0), q=wp.quat_identity()),
            target_ke=100.0, target_kd=0.0,
            custom_attributes={"joint_dof_mode": [JointMode.TARGET_VELOCITY]}))
        parent = link
    builder.add_articulation(joints)
    box = builder.add_body(xform=wp.transform(wp.vec3(3.0, 0.0, 0.2), wp.quat_identity()))
    builder.add_shape_box(box, hx=0.2, hy=0.2, hz=0.2)
    if stacked:
        top = builder.add_body(xform=wp.transform(wp.vec3(3.0, 0.0, 0.55), wp.quat_identity()))
        builder.add_shape_box(top, hx=0.15, hy=0.15, hz=0.15)
    return builder.finalize_replicated(num_worlds=num_worlds, gravity=-9.81, requires_grad=True)


def make_engine(model, steps, linear, adjoint=AdjointConfig()):
    config = OstrichEngineConfig(linear=linear, adjoint=adjoint)
    return config.create_engine(model=model, sim_steps=steps, logging_config=LoggingConfig(),
                                differentiable_simulation=True)


def rollout(model, engine, steps, buffer=None):
    states = [model.state() for _ in range(steps + 1)]
    newton.eval_fk(model, model.joint_q, model.joint_qd, states[0])
    control = model.control()
    targets = np.zeros(control.joint_target_vel.shape, dtype=np.float32)
    targets[:LINKS] = (1.0, -0.5, 0.5)                          # the chain; the box's free joint has none
    wp.copy(control.joint_target_vel, wp.array(targets,
                                               dtype=wp.float32, device=model.device))
    for i in range(steps):
        states[i].clear_forces()
        engine.step(states[i], states[i + 1], control, model.collide(states[i]), DT)
        if buffer is not None:
            buffer.save_step(i, engine.data, engine.ostrich_contacts)
    return states


def dense_system(A, b, w=0):
    """Dense float64 A and b of world w on the active rows, and the active row indices."""
    d = A.data
    J, bidx = d.J_values.numpy()[w], d.constraint_body_idx.numpy()[w]
    C, minv, Iinv = d.C_values.numpy()[w], d.body_inv_mass.numpy()[w], d.world_inv_inertia.numpy()[w]
    act = np.nonzero(d.constraint_active_mask.numpy()[w] > 0.0)[0]
    Jm = np.zeros((len(act), 6 * d.N_b))
    for r, c in enumerate(act):
        for slot in (0, 1):
            body = int(bidx[c, slot])
            if body >= 0:
                Jm[r, 6 * body:6 * body + 6] += J[c, slot]
    Minv = np.zeros((6 * d.N_b, 6 * d.N_b))
    for k in range(d.N_b):
        Minv[6 * k:6 * k + 3, 6 * k:6 * k + 3] = minv[k] * np.eye(3)
        Minv[6 * k + 3:6 * k + 6, 6 * k + 3:6 * k + 6] = Iinv[k]
    Ad = Jm @ Minv @ Jm.T + np.diag(C[act].astype(np.float64) + A.regularization)
    return Ad, b.numpy()[w, act].astype(np.float64), act


class SolveRecorder:
    """Wraps engine.cr_solver.solve and checks every solve against a dense solve."""

    def __init__(self, engine):
        self.engine, self.orig, self.records = engine, engine.cr_solver.solve, []
        engine.cr_solver.solve = self

    def __call__(self, A, b, x, preconditioner, iters, tol, atol, log=False):
        self.orig(A=A, b=b, x=x, preconditioner=preconditioner, iters=iters, tol=tol, atol=atol, log=log)
        Ad, bd, act = dense_system(A, b)
        xr = np.linalg.solve(Ad, bd)
        xs = x.numpy()[0, act].astype(np.float64)
        n_contact = int(np.sum(act >= self.engine.dims.offset_n))
        self.records.append((np.linalg.norm(xs - xr) / max(np.linalg.norm(xr), 1e-30), n_contact))


@pytest.fixture(scope="module")
def model():
    return build_chain_and_box()


@pytest.mark.parametrize("strength_rows", [0, 4])
def test_dpcr_matches_dense_solve(model, strength_rows):
    engine = make_engine(model, 10, LinearSolverConfig(deflation="joint_control",
                                                       deflation_strength_rows=strength_rows, **TIGHT))
    rec = SolveRecorder(engine)
    rollout(model, engine, 10)
    errors = np.array([e for e, _ in rec.records])
    assert any(n > 0 for _, n in rec.records), "scene must produce contact rows"
    assert errors.max() < 1e-3, f"max rel. error vs dense solve {errors.max():.1e}"
    assert int(engine.deflation.factor_failure.numpy().max()) == 0


def pivoted_select(A, c, forced, tau, kmax):
    """Float64 reference of the rho-pivoted Cholesky: the forced rows, then repeatedly the
    row with the largest (d_i − c_i) / c_i, d = diagonal of the current Schur complement,
    while it is >= tau and fewer than kmax rows were added. Returns the added rows."""
    d, Lc, S = np.diag(A).copy(), np.zeros((len(c), 0)), []

    def add(p):
        nonlocal Lc, d
        col = (A[:, p] - Lc @ Lc[p]) / np.sqrt(d[p])
        Lc, d = np.hstack([Lc, col[:, None]]), d - col * col
        S.append(p)

    for p in forced:
        add(p)
    picked = []
    while len(picked) < kmax:
        rho = (d - c) / c
        rho[S] = -np.inf
        p = int(np.argmax(rho))
        if rho[p] < tau:
            break
        add(p)
        picked.append(p)
    return picked


RHO_PIVOTED = dict(deflation="rho_pivoted", deflation_max_pivots=8, deflation_rho_tau=10.0)  # box: 3 of its 4 normals


def test_rho_pivoted_matches_dense_solve(model):
    engine = make_engine(model, 10, LinearSolverConfig(**RHO_PIVOTED, **TIGHT))
    rec = SolveRecorder(engine)
    rollout(model, engine, 10)
    errors = np.array([e for e, _ in rec.records])
    assert any(n > 0 for _, n in rec.records), "scene must produce contact rows"
    assert errors.max() < 1e-3, f"max rel. error vs dense solve {errors.max():.1e}"
    assert int(engine.deflation.factor_failure.numpy().max()) == 0


def test_rho_pivoted_selection_matches_reference(model):
    """The GPU pivots equal the float64 reference pivoted Cholesky (same rows, same order),
    each pivot satisfies d_p >= (1 + tau) c_p, and the extended L is the factor of A_SS."""
    engine = make_engine(model, 10, LinearSolverConfig(**RHO_PIVOTED))
    rollout(model, engine, 10)
    engine.preconditioner.update()
    df, nf, tau = engine.deflation, engine.dims.offset_n, engine.deflation.rho_tau
    Ad, _, act = dense_system(engine.A_op, engine.data.rhs)
    c = engine.data.C_values.full.numpy()[0, act].astype(np.float64) + engine.A_op.regularization
    ref = pivoted_select(Ad, c, list(np.nonzero(act < nf)[0]), tau, df.max_pivots)
    rows = df.rows.numpy()[0]
    picked = [int(np.searchsorted(act, r)) for r in rows[nf:] if r >= 0]
    assert len(ref) > 0, "scene must have stiff contact rows"
    assert picked == ref
    assert np.all(rows[nf + len(picked):] == -1)

    mask = engine.data.constr_active_mask.full.numpy()[0]
    used = (rows >= 0) & (mask[np.maximum(rows, 0)] > 0)
    pos = np.searchsorted(act, rows[used])
    L = np.tril(df.L.numpy()[0].astype(np.float64))[np.ix_(used, used)]
    np.testing.assert_allclose(L @ L.T, Ad[np.ix_(pos, pos)], rtol=1e-3, atol=1e-5)
    diag_L = np.diag(L)[-len(picked):]
    assert np.all(diag_L ** 2 >= (1 + tau) * c[picked] * (1 - 1e-3))


def test_rho_rows_are_top_rho_rows(model):
    """row_score "rho": the strength slots hold the top rows by raw (A_rr − c_r) / c_r."""
    k = 8
    engine = make_engine(model, 10, LinearSolverConfig(deflation="joint_control", deflation_strength_rows=k,
                                                       deflation_row_score="rho"))
    rollout(model, engine, 10)
    engine.preconditioner.update()
    nf = engine.dims.offset_n
    Ad, _, act = dense_system(engine.A_op, engine.data.rhs)
    c = engine.data.C_values.full.numpy()[0, act].astype(np.float64) + engine.A_op.regularization
    rho = np.where(act >= nf, np.diag(Ad) / c - 1.0, -np.inf)
    ref = set(act[np.argsort(-rho)[:k]])
    assert len(ref) == k and np.sort(rho)[-k - 1] < 0.99 * np.sort(rho)[-k], "top k must be unambiguous"
    rows = engine.data.deflation_rows.numpy()[0]
    assert set(rows[nf:nf + k]) == ref
    assert np.all(rows[nf + k:] == -1), "padding slots must stay unused"


KAPORIN = dict(deflation="joint_control", deflation_strength_rows=8, deflation_row_score="kaporin")
needs_cuda = pytest.mark.skipif(not wp.get_device().is_cuda, reason="the Kaporin search needs a CUDA device")


def kaporin_gains(S, c, free):
    """−Σ_b log(1 − s_rb²) of every free row r of the current Schur complement S; −1 for the
    rows that may not be picked."""
    d = np.where(free, np.diag(S), 1.0)
    s2 = np.minimum(S ** 2 / np.outer(d, d), 1.0 - 1e-7) * np.outer(free, free)
    np.fill_diagonal(s2, 0.0)
    return np.where(free & (d >= (1.0 + deflation_module.KAPORIN_MIN_RHO) * c), -np.log1p(-s2).sum(axis=1), -1.0)


def log_kaporin(S, free):
    """log K = −log det of the free block of S, scaled to a unit diagonal."""
    F = np.nonzero(free)[0]
    d = np.sqrt(np.diag(S)[F])
    return -np.linalg.slogdet(S[np.ix_(F, F)] / np.outer(d, d))[1]


@needs_cuda
@pytest.mark.parametrize("block_dim", [256, 4])
def test_kaporin_picks_are_greedy(model, monkeypatch, block_dim):
    """Every pick has the largest gain of the current float64 Schur complement (up to float32
    ties), the gain is the exact drop of log K, and the extended L is the factor of A_SS. With
    4 threads each thread handles several rows, as with more than 256 active contact rows."""
    monkeypatch.setattr(deflation_module, "KAPORIN_BLOCK_DIM", block_dim)
    engine = make_engine(model, 10, LinearSolverConfig(**KAPORIN))
    rollout(model, engine, 10)
    engine.preconditioner.update()
    df, nf = engine.deflation, engine.dims.offset_n
    S, _, act = dense_system(engine.A_op, engine.data.rhs)
    A = S.copy()
    c = engine.data.C_values.full.numpy()[0, act].astype(np.float64) + engine.A_op.regularization
    free = np.ones(len(act), dtype=bool)

    def eliminate(p):
        S[:] = S - np.outer(S[:, p], S[p]) / S[p, p]
        free[p] = False

    for p in np.nonzero(act < nf)[0]:
        eliminate(p)
    assert free.sum() > block_dim or block_dim == 256
    rows = df.rows.numpy()[0]
    picked = [int(np.searchsorted(act, r)) for r in rows[nf:] if r >= 0]
    assert len(picked) > 1 and np.all(rows[nf + len(picked):] == -1)
    for p in picked:
        gains, before = kaporin_gains(S, c, free), log_kaporin(S, free)
        assert gains[p] > 0 and gains[p] >= gains.max() * (1 - 1e-3)
        gain = gains[p]
        eliminate(p)
        np.testing.assert_allclose(before - log_kaporin(S, free), gain, rtol=1e-4, atol=1e-6)
    if len(picked) < df.strength_rows:
        assert kaporin_gains(S, c, free).max() < 1e-3, "stopped although a row still has a gain"

    mask = engine.data.constr_active_mask.full.numpy()[0]
    used = (rows >= 0) & (mask[np.maximum(rows, 0)] > 0)
    pos = np.searchsorted(act, rows[used])
    L = np.tril(df.L.numpy()[0].astype(np.float64))[np.ix_(used, used)]
    np.testing.assert_allclose(L @ L.T, A[np.ix_(pos, pos)], rtol=1e-3, atol=1e-5)


@needs_cuda
def test_kaporin_matches_dense_solve(model):
    engine = make_engine(model, 10, LinearSolverConfig(**KAPORIN, **TIGHT))
    rec = SolveRecorder(engine)
    rollout(model, engine, 10)
    errors = np.array([e for e, _ in rec.records])
    assert any(n > 0 for _, n in rec.records), "scene must produce contact rows"
    assert errors.max() < 1e-3, f"max rel. error vs dense solve {errors.max():.1e}"
    assert int(engine.deflation.factor_failure.numpy().max()) == 0


def test_kaporin_needs_cuda():
    with wp.ScopedDevice("cpu"):
        with pytest.raises(ValueError, match="needs a CUDA device"):
            make_engine(build_chain_and_box(), 2, LinearSolverConfig(**KAPORIN))


@pytest.mark.parametrize("row_score", ["strength", "rho", pytest.param("kaporin", marks=needs_cuda)])
def test_strength_rows_are_active_contact_rows(model, row_score):
    engine = make_engine(model, 10, LinearSolverConfig(deflation="joint_control", deflation_strength_rows=4,
                                                       deflation_row_score=row_score))
    rollout(model, engine, 10)
    n_fixed = engine.dims.offset_n
    rows = engine.data.deflation_rows.numpy()[0]
    mask = engine.data.constr_active_mask.full.numpy()[0]
    assert np.array_equal(rows[:n_fixed], np.arange(n_fixed))
    picked = rows[n_fixed:][rows[n_fixed:] >= 0]
    assert len(picked) > 0 and len(set(picked)) == len(picked)
    assert np.all(picked >= n_fixed) and np.all(mask[picked] > 0)


def test_schur_jacobi_diagonal(model):
    engine = make_engine(model, 10, LinearSolverConfig(deflation="joint_control"))
    rollout(model, engine, 10)
    engine.preconditioner.update()
    Ad, _, act = dense_system(engine.A_op, engine.data.rhs)
    S = np.nonzero(act < engine.dims.offset_n)[0]
    F = np.nonzero(act >= engine.dims.offset_n)[0]
    assert len(F) > 0
    schur = np.diag(Ad)[F] - np.einsum("ij,ji->i", Ad[np.ix_(F, S)], np.linalg.solve(Ad[np.ix_(S, S)], Ad[np.ix_(S, F)]))
    p_inv = engine.preconditioner._P_inv_diag.numpy()[0, act[F]]
    np.testing.assert_allclose(1.0 / p_inv - 1e-6, schur, rtol=1e-3)


@pytest.mark.parametrize("strength_rows", [0, 4])
def test_tile_factorization_matches_loop(model, strength_rows):
    engine = make_engine(model, 10, LinearSolverConfig(deflation="joint_control",
                                                       deflation_strength_rows=strength_rows))
    rollout(model, engine, 10)
    df = engine.deflation
    if df.factor_mode == "loop":
        pytest.skip("no tile factorization on this device (CPU, no libmathdx, or too little shared memory)")
    results = {}
    df.einv_mode = "explicit"                                    # so that E⁻¹ is built
    for mode in (df.factor_mode, "loop"):
        df.factor_mode = mode
        df.update()
        results[mode] = {n: getattr(df, n).numpy().copy() for n in ("L", "Linv", "Einv")}
        assert int(df.factor_failure.numpy().max()) == 0
    loop = results.pop("loop")
    tile = results.popitem()[1]
    for n in ("L", "Linv", "Einv"):
        np.testing.assert_allclose(np.tril(tile[n]) if n == "L" else tile[n],
                                   np.tril(loop[n]) if n == "L" else loop[n], rtol=1e-4, atol=1e-5, err_msg=n)


def _force_factor_mode(df, mode):
    """Rebuild the factorization setup of `df` with factor_mode `mode`. "tile_blocked" is
    forced by a shared-memory margin that leaves room for 1.5 k x k tiles, "global_blocked"
    by one that leaves just less than one k x k tile."""
    dev = df.engine.device
    if mode == "loop":
        df.factor_mode = "loop"
        return
    room = {"tile": 8 * df.k * df.k + 4 * df.k, "tile_blocked": 6 * df.k * df.k, "global_blocked": 4 * df.k * df.k - 4}
    df._SMEM_MARGIN = dev.max_shared_memory_per_block - room[mode]
    df._init_factorization(dev)
    assert df.factor_mode == mode
    assert df.einv_mode == ("explicit" if mode == "global_blocked" else "triangular")


@pytest.mark.parametrize("strength_rows", [0, 4])
@pytest.mark.parametrize("factor_mode", ["tile", "tile_blocked", "loop"])
def test_triangular_solve_matches_explicit_and_dense(model, strength_rows, factor_mode):
    """E⁻¹ t by triangular solves with L (einv_mode "triangular") against the explicit E⁻¹
    and a dense float64 solve, for the L of every factor mode, refactored and reused."""
    engine = make_engine(model, 10, LinearSolverConfig(deflation="joint_control",
                                                       deflation_strength_rows=strength_rows))
    rollout(model, engine, 10)
    df = engine.deflation
    if df.einv_mode != "triangular":
        pytest.skip("no tile triangular solve on this device (CPU, no libmathdx, or too little shared memory)")
    _force_factor_mode(df, factor_mode)

    t = np.random.default_rng(1).standard_normal((1, df.k)).astype(np.float32)
    t_wp = wp.array(t, dtype=wp.float32, device=engine.device)
    s = {}
    for mode, refactor in (("explicit", True), ("triangular", True), ("triangular", False)):
        df.einv_mode = mode
        df.update(refactor=refactor)
        assert int(df.factor_failure.numpy().max()) == 0
        s[mode, refactor] = df._solve_rows(t_wp).numpy()[0].astype(np.float64)

    rows, AZt = df.rows.numpy()[0], df.AZt.numpy()[0].astype(np.float64)
    mask = engine.data.constr_active_mask.full.numpy()[0]
    used = (rows >= 0) & (mask[np.maximum(rows, 0)] > 0)
    assert used.any() and (strength_rows == 0 or used[df.num_fixed_rows:].any())
    E = np.eye(df.k)                                             # identity on unused slots, as _E_entry
    for a in np.nonzero(used)[0]:
        for b in np.nonzero(used)[0]:
            E[a, b] = AZt[b, rows[a]]
    s_ref = np.linalg.solve(E, t[0].astype(np.float64))
    for key, v in s.items():
        err = np.linalg.norm(v - s_ref) / np.linalg.norm(s_ref)
        assert err < 1e-4, f"{key}: rel. error vs dense solve {err:.1e}"
    np.testing.assert_allclose(s["triangular", False], s["triangular", True], rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("strength_rows", [0, 4])
def test_global_blocked_matches_loop(model, strength_rows):
    """The blocked factorization from global memory (k too large for a k x k tile, forced here
    on a small k) gives the L, L⁻¹ and E⁻¹ of the per-column loop, refactored and reused."""
    engine = make_engine(model, 10, LinearSolverConfig(deflation="joint_control",
                                                       deflation_strength_rows=strength_rows))
    rollout(model, engine, 10)
    df = engine.deflation
    if df.factor_mode == "loop":
        pytest.skip("no tile factorization on this device (CPU, no libmathdx, or too little shared memory)")
    _force_factor_mode(df, "global_blocked")
    assert df.k // df._block >= 2, "the test needs more than one block"
    results = {}
    for mode, refactor in (("loop", True), ("global_blocked", True), ("global_blocked", False)):
        df.factor_mode = mode
        df.update(refactor=refactor)
        assert int(df.factor_failure.numpy().max()) == 0
        results[mode, refactor] = {n: np.tril(getattr(df, n).numpy()) for n in ("L", "Linv")}
        results[mode, refactor]["Einv"] = df.Einv.numpy().copy()
    loop = results.pop(("loop", True))
    for key, r in results.items():
        for n in ("L", "Linv", "Einv"):
            np.testing.assert_allclose(r[n], loop[n], rtol=1e-4, atol=1e-5, err_msg=f"{key} {n}")

    # the blocked triangular solve with that L, against a float64 solve with the same L
    df._tile_solve, df.einv_mode = None, "triangular"
    t = np.random.default_rng(0).normal(size=(1, df.k)).astype(np.float32)
    s = df._solve_rows(wp.array(t, dtype=wp.float32, device=engine.device)).numpy()[0]
    L = np.tril(df.L.numpy()[0]).astype(np.float64)
    np.testing.assert_allclose(L @ (L.T @ s), t[0], atol=1e-4 * np.abs(t).max())


def test_padded_size(monkeypatch):
    """k -> multiple of 8, except where only the padding would not fit into shared memory."""
    monkeypatch.setattr(deflation_module, "_mathdx_enabled", lambda: True)
    rtx3090 = SimpleNamespace(is_cuda=True, max_shared_memory_per_block=101376)
    sizes = {24: 24, 51: 56, 78: 80, 105: 112, 132: 136, 152: 152, 153: 153, 157: 157, 158: 160, 186: 192}
    assert {k: RowDeflation.padded_size(k, rtx3090) for k in sizes} == sizes
    assert RowDeflation.padded_size(105, SimpleNamespace(is_cuda=False)) == 105


@pytest.mark.parametrize("linear", [dict(deflation="joint_control"), RHO_PIVOTED,
                                    dict(deflation="joint_control", deflation_strength_rows=4),
                                    dict(deflation="joint_control", deflation_strength_rows=4,
                                         deflation_row_score="rho"),
                                    pytest.param(KAPORIN, marks=needs_cuda)])
def test_padding_slots_have_no_effect(model, monkeypatch, linear):
    """With 5 extra slots forced on any device the slots stay unused and the solves exact."""
    monkeypatch.setattr(RowDeflation, "padded_size", classmethod(lambda cls, k, device: k + 5))
    engine = make_engine(model, 10, LinearSolverConfig(**linear, **TIGHT))
    df = engine.deflation
    assert df.k == df.num_fixed_rows + df.strength_rows + df.max_pivots + 5
    rec = SolveRecorder(engine)
    rollout(model, engine, 10)
    assert np.all(df.rows.numpy()[:, -5:] == -1)
    assert max(e for e, _ in rec.records) < 1e-3
    assert int(df.factor_failure.numpy().max()) == 0


def test_k105_matches_dense_solve(model):
    """k = 105 (4 Jackals) is padded to 112, the largest size whose two k x k tiles fit into
    the RTX 3090's shared memory."""
    nf = make_engine(model, 2, LinearSolverConfig(deflation="joint_control")).dims.offset_n
    engine = make_engine(model, 3, LinearSolverConfig(deflation="rho_pivoted", deflation_max_pivots=105 - nf,
                                                      deflation_rho_tau=10.0, **TIGHT))
    assert engine.deflation.k == RowDeflation.padded_size(105, engine.device)
    rec = SolveRecorder(engine)
    rollout(model, engine, 3)
    assert max(e for e, _ in rec.records) < 1e-3
    assert int(engine.deflation.factor_failure.numpy().max()) == 0


def test_einv_mode_from_config(model):
    """linear.deflation_einv selects RowDeflation.einv_mode; "auto" keeps the device default."""
    auto = make_engine(model, 2, LinearSolverConfig(deflation="joint_control")).deflation.einv_mode
    assert auto in ("explicit", "triangular")
    for mode in ("explicit", "triangular"):
        linear = LinearSolverConfig(deflation="joint_control", deflation_einv=mode)
        if mode == "triangular" and auto == "explicit":
            with pytest.raises(ValueError):
                make_engine(model, 2, linear)
        else:
            assert make_engine(model, 2, linear).deflation.einv_mode == mode
    with pytest.raises(ValueError):
        LinearSolverConfig(deflation="joint_control", deflation_einv="inverse")


@pytest.mark.skipif(not wp.get_device("cuda:0").is_cuda if wp.get_cuda_device_count() else True,
                    reason="needs a CUDA device")
@pytest.mark.parametrize("linear", [dict(deflation="joint_control", deflation_strength_rows=4), RHO_PIVOTED,
                                    KAPORIN])
def test_step_under_graph_capture(model, linear):
    engine = make_engine(model, 2, LinearSolverConfig(**linear))
    state_in, state_out = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
    control = model.control()
    contacts = model.collide(state_in)
    engine.step(state_in, state_out, control, contacts, DT)       # compile kernels before capture
    with wp.ScopedCapture() as capture:
        engine.step(state_in, state_out, control, contacts, DT)
    wp.capture_launch(capture.graph)
    assert np.all(np.isfinite(state_out.body_qd.numpy()))


def _backward(engine, buffer, steps, vel_seed):
    buffer.zero_grad()
    wp.copy(buffer.body_vel.grad[steps], wp.array(vel_seed, dtype=wp.spatial_vector, device=engine.device))
    for i in range(steps - 1, -1, -1):
        buffer.load_step(i, engine.data, engine.ostrich_contacts)
        engine.data.zero_gradients()
        engine.step_backward()
        buffer.save_gradients(i, engine.data)
        buffer.save_pose_gradients(i, engine.data)
    return buffer.joint_target_vel.grad.numpy()[:steps].reshape(steps, -1).astype(np.float64)


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("linear", [dict(deflation="joint_control"), RHO_PIVOTED,
                                    pytest.param(KAPORIN, marks=needs_cuda)])
def test_adjoint_matches_dense_adjoint(model, reuse, linear):
    """The DPCR adjoint gradient equals the gradient with dense adjoint solves; reusing the
    forward factor stays close (it is one Newton update stale)."""
    steps = 8
    engine = make_engine(model, steps, LinearSolverConfig(**linear, **TIGHT),
                         AdjointConfig(reuse_deflation_factor=reuse))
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
