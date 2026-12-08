"""FusedPCRSolver solves A x = b like PCRSolver (A = J M⁻¹ Jᵀ + C + reg I,
Jacobi preconditioner), checked against a dense NumPy solve."""
import numpy as np
import pytest
import warp as wp

from ostrich.optim import PCRSolver
from ostrich.optim import SystemLinearData
from ostrich.optim import SystemOperator
from ostrich.optim.pcr_fused import FusedPCRSolver
from ostrich.optim.preconditioner import compute_inv_diag_kernel

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="pcr_fused is CUDA only")

REG = 1e-6


class _Jacobi:
    def __init__(self, d, dev):
        self._P_inv_diag = wp.zeros((d.N_w, d.N_c), dtype=wp.float32, device=dev)
        wp.launch(compute_inv_diag_kernel, dim=(d.N_w, d.N_c),
                  inputs=[d.body_inv_mass, d.world_inv_inertia, d.J_values, d.C_values,
                          d.constraint_body_idx, d.constraint_active_mask, REG],
                  outputs=[self._P_inv_diag], device=dev)

    def matvec(self, x, y, z, alpha, beta):
        from ostrich.optim.preconditioner import apply_preconditioner_kernel
        wp.launch(apply_preconditioner_kernel, dim=x.shape,
                  inputs=[self._P_inv_diag, self._mask, x, y, alpha, beta], outputs=[z], device=x.device)


def _system(seed, N_w=3, N_c=300, N_b=12):
    rng = np.random.default_rng(seed)
    J = rng.normal(size=(N_w, N_c, 2, 6)).astype(np.float32)
    idx = rng.integers(-1, N_b, size=(N_w, N_c, 2)).astype(np.int32)
    idx[..., 0] = np.maximum(idx[..., 0], 0)  # every row touches a body
    mask = (rng.random((N_w, N_c)) > 0.1).astype(np.float32)
    C = rng.uniform(0.3, 1.0, size=(N_w, N_c)).astype(np.float32)
    m_inv = rng.uniform(0.1, 2.0, size=(N_w, N_b)).astype(np.float32)
    I_inv = np.zeros((N_w, N_b, 3, 3), dtype=np.float32)
    I_inv[...] = np.eye(3) * rng.uniform(0.5, 3.0, size=(N_w, N_b, 1, 1))
    b = (rng.normal(size=(N_w, N_c)) * mask).astype(np.float32)  # engine rhs is 0 on inactive rows
    return J, idx, mask, C, m_inv, I_inv, b


def _dense(J, idx, mask, C, m_inv, I_inv, w, N_b):
    N_c = J.shape[1]
    Jd = np.zeros((N_c, 6 * N_b))
    for i in range(N_c):
        if mask[w, i] == 0:
            continue
        for s in range(2):
            k = idx[w, i, s]
            if k >= 0:
                Jd[i, 6 * k:6 * k + 6] += J[w, i, s]
    Minv = np.zeros((6 * N_b, 6 * N_b))
    for k in range(N_b):
        Minv[6 * k:6 * k + 3, 6 * k:6 * k + 3] = m_inv[w, k] * np.eye(3)  # linear part first
        Minv[6 * k + 3:6 * k + 6, 6 * k + 3:6 * k + 6] = I_inv[w, k]
    A = Jd @ Minv @ Jd.T + np.diag((C[w] + REG) * (mask[w] > 0))
    act = mask[w] > 0
    return A, act


@pytest.mark.parametrize("inactive_rhs", [False, True])
def test_fused_matches_pcr_and_dense(inactive_rhs):
    """inactive_rhs: b != 0 on inactive rows. Neither solver can reduce those
    rows' residual (it stays b), so both run all iterations; compare x and
    the final |r|² with PCRSolver only."""
    N_w, N_c, N_b = 3, 300, 12
    J, idx, mask, C, m_inv, I_inv, b = _system(0, N_w, N_c, N_b)
    if inactive_rhs:
        b = b + (mask == 0) * np.float32(0.5)
    dev = wp.get_device("cuda:0")
    d = SystemLinearData(
        N_w=N_w, N_c=N_c, N_b=N_b,
        J_values=wp.array(J, dtype=wp.spatial_vector, device=dev),
        constraint_body_idx=wp.array(idx, dtype=wp.int32, device=dev),
        constraint_active_mask=wp.array(mask, dtype=wp.float32, device=dev),
        C_values=wp.array(C, dtype=wp.float32, device=dev),
        body_inv_mass=wp.array(m_inv, dtype=wp.float32, device=dev),
        world_inv_inertia=wp.array(I_inv, dtype=wp.mat33, device=dev),
    )
    A = SystemOperator(d, device=dev, regularization=REG)
    P = _Jacobi(d, dev)
    P._mask = d.constraint_active_mask
    b_w = wp.array(b, dtype=wp.float32, device=dev)
    iters = 200

    x_ref = wp.zeros((N_w, N_c), dtype=wp.float32, device=dev)
    pcr = PCRSolver(iters, N_w, N_c, dev)
    pcr.solve(A, b_w, x_ref, P, iters, tol=1e-6, atol=1e-7)
    fused = FusedPCRSolver(iters, N_w, N_c, N_b, dev)
    x_f = wp.zeros((N_w, N_c), dtype=wp.float32, device=dev)
    fused.solve(A, b_w, x_f, P, iters, tol=1e-6, atol=1e-7, log=True)

    xr, xf = x_ref.numpy(), x_f.numpy()
    np.testing.assert_allclose(xf, xr, rtol=0, atol=1e-4 * np.abs(xr).max())
    if inactive_rhs:
        np.testing.assert_allclose(fused.r_sq.numpy(), pcr.r_sq.numpy(), rtol=1e-4)
        assert int(fused.iter_count.numpy()[0]) == iters
        return
    for w in range(N_w):
        Ad, act = _dense(J, idx, mask, C, m_inv, I_inv, w, N_b)
        x_true = np.linalg.solve(Ad[np.ix_(act, act)], b[w, act])
        scale = np.abs(x_true).max()
        assert np.abs(xf[w, act] - x_true).max() < 1e-3 * scale
        assert np.abs(xr[w, act] - x_true).max() < 1e-3 * scale
    n = int(fused.iter_count.numpy()[0])
    assert 0 < n < iters
    hist = fused.history_r_sq.numpy()[: n + 1]
    assert hist[-1].max() < 1e-4 * hist[0].max()  # residual actually fell
