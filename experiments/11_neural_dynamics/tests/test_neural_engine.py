"""NeuralSolver, driven through Newton state/control arrays, reproduces the evaluation rollout.

    PYTHONPATH=src python -m pytest -q experiments/11_neural_dynamics/tests/test_neural_engine.py
"""
import dataclasses
import pathlib
import sys

import numpy as np
import pytest
import torch
import warp as wp

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
CKPT = HERE / "models" / "budget_K4_B4000000_s0.pt"


@pytest.mark.skipif(not CKPT.exists(), reason="trained checkpoint not present")
def test_solver_matches_evaluation_rollout():
    wp.set_device("cpu")
    import generate as G
    import robot
    from eval_models import rollout
    from neural_engine import NeuralSolver
    import representation as R

    W, T = 8, 60
    model = robot.build_model(W)
    rb = G.Robot(model, "cpu")
    cfg = dataclasses.replace(G.GenConfig(), batch_worlds=W)
    gen = torch.Generator().manual_seed(3)
    bq, bqd = G.sample_initial(cfg, rb, W, gen, "cpu")
    s0 = R.generalized_state(bq, bqd, rb.axis)
    bq, bqd = R.bodies_from_generalized(s0, rb.offsets, rb.axis, rb.com)      # joint-consistent start
    controls = (2 * torch.rand(T, W, 3, generator=gen, dtype=torch.float64) - 1) * 8.0
    gains = torch.exp(torch.empty(W, 1, dtype=torch.float64).uniform_(np.log(100), np.log(1000), generator=gen)).expand(W, 3)

    solver = NeuralSolver(model, str(CKPT))
    ke = model.joint_target_ke.numpy().reshape(W, -1)
    ke[:, robot.WHEEL_DOFS] = gains.numpy()
    model.joint_target_ke.assign(ke.reshape(-1))
    a, b, control = model.state(), model.state(), model.control()
    a.body_q.assign(bq.reshape(-1, 7).float().numpy())
    a.body_qd.assign(bqd.reshape(-1, 6).float().numpy())
    out = [s0]
    for t in range(T):
        tv = np.zeros((W, model.joint_dof_count // W), np.float32)
        tv[:, robot.WHEEL_DOFS] = controls[t].numpy()
        control.joint_target_vel.assign(tv.reshape(-1))
        solver.step(a, b, control, None, 0.02)
        a, b = b, a
        out.append(R.generalized_state(torch.tensor(a.body_q.numpy(), dtype=torch.float64).view(W, 4, 7),
                                       torch.tensor(a.body_qd.numpy(), dtype=torch.float64).view(W, 4, 6), rb.axis))
    ours = torch.stack(out)
    ref = rollout(solver.net, s0, controls, gains.unsqueeze(0).expand(T, W, 3),
                  {"offsets": rb.offsets, "axis": rb.axis, "com": rb.com, "slots": rb.slots, "terrain": None})
    # the solver round-trips through float32 body arrays each step; the reference stays float64
    assert (ours[:, :, :3] - ref[:, :, :3]).norm(dim=-1).max() < 5e-3
    assert (ours[:, :, 10:16] - ref[:, :, 10:16]).abs().max() < 5e-2
    with pytest.raises(ValueError):
        solver.step(a, b, control, None, 0.03)
