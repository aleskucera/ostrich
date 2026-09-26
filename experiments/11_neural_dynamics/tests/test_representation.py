"""Checks of the NeRD representation for the Helhest Junior (CPU, deterministic).

    PYTHONPATH=src python -m pytest -q experiments/11_neural_dynamics/tests
"""
import math
import pathlib
import sys

import numpy as np
import pytest
import torch
import warp as wp

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
wp.set_device("cpu")
import representation as R  # noqa: E402
import robot  # noqa: E402

DT = 0.02
torch.set_default_dtype(torch.float64)


def random_state(n, gen):
    s = torch.randn(n, R.STATE_DIM, generator=gen)
    s[:, 3:7] = R.normalize(s[:, 3:7])
    s[:, 7:10] = R.wrap_pi(s[:, 7:10] * 3)
    return s


def test_prediction_round_trip():
    gen = torch.Generator().manual_seed(0)
    s0, s1 = random_state(256, gen), random_state(256, gen)
    back = R.prediction_to_state(s0, R.state_to_prediction(s0, s1))
    q_err = torch.minimum((back[:, 3:7] - s1[:, 3:7]).abs().amax(-1), (back[:, 3:7] + s1[:, 3:7]).abs().amax(-1))
    assert torch.allclose(back[:, :3], s1[:, :3], atol=1e-9)
    assert q_err.max() < 1e-9
    assert torch.allclose(R.wrap_pi(back[:, 7:10] - s1[:, 7:10]), torch.zeros(256, 3), atol=1e-9)
    assert torch.allclose(back[:, 10:], s1[:, 10:], atol=1e-9)


@pytest.fixture(scope="module")
def sim_states():
    """Settle the robot, then drive with different wheel targets: real Ostrich states."""
    import newton
    model = robot.build_model(1)
    engine = robot.create_engine(model, 1)
    s, o = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s)
    control = model.control()
    out = []
    for i in range(60):
        tv = np.zeros(model.joint_dof_count, np.float32)
        if i >= 25:
            tv[robot.WHEEL_DOFS] = [4.0, -2.0, 1.0]
        control.joint_target_vel.assign(tv)
        engine.step(s, o, control, model.collide(s), DT)
        s, o = o, s
        jq, jqd = wp.zeros_like(model.joint_q), wp.zeros_like(model.joint_qd)
        newton.eval_ik(model, s, jq, jqd)
        out.append(tuple(a.numpy().astype(np.float64) for a in (s.body_q, s.body_qd, jq, jqd)))
    return model, out


def test_wheel_angles_and_rates_match_newton_ik(sim_states):
    model, out = sim_states
    axis = torch.tensor(robot.WHEEL_AXIS)
    for bq, bqd, jq, jqd in out[25:]:
        st = R.generalized_state(torch.tensor(bq)[None], torch.tensor(bqd)[None], axis)[0]
        assert torch.allclose(R.wrap_pi(st[7:10] - R.wrap_pi(torch.tensor(jq[7:10]))), torch.zeros(3), atol=1e-4)
        assert torch.allclose(st[16:19], torch.tensor(jqd[6:9]), atol=1e-3)
        assert torch.allclose(st[:3], torch.tensor(bq[0, :3]), atol=1e-6)


def test_contact_slots_on_settled_robot(sim_states):
    model, out = sim_states
    cs = robot.contact_slots(model)
    assert len(cs.body) == 22 and cs.kind.count("wheel") == 6 and cs.kind.count("box") == 16
    wheel_pts = cs.point0[np.array(cs.kind) == "wheel"]
    assert np.allclose(np.abs(wheel_pts[:, 1]), 0.05, atol=1e-6)        # axle endpoints at +-half width
    bq = torch.tensor(out[20][0])[None]                                   # settled, not yet driving
    p1, n, d, m = R.contact_features(bq, torch.tensor(cs.body), torch.tensor(cs.point0), torch.tensor(cs.thickness))
    wheel = torch.tensor(np.array(cs.kind) == "wheel")
    assert m[0, wheel].all() and not m[0, ~wheel].any()
    assert torch.allclose(d[0, wheel], torch.full((6,), 0.35, dtype=d.dtype), atol=0.02)   # hub height ~ radius


def test_inputs_and_targets_invariant_to_horizontal_motion(sim_states):
    """Translating the whole scene in x, y and turning it about z changes nothing the network sees."""
    model, out = sim_states
    cs = robot.contact_slots(model)
    slot = (torch.tensor(cs.body), torch.tensor(cs.point0), torch.tensor(cs.thickness))
    axis = torch.tensor(robot.WHEEL_AXIS)
    (bq0, bqd0, _, _), (bq1, bqd1, _, _) = out[40], out[41]
    yaw, shift = 0.9, torch.tensor([3.0, -2.0, 0.0])
    qz = torch.tensor([0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)])

    def move(bq, bqd):
        bq, bqd = torch.tensor(bq).clone(), torch.tensor(bqd).clone()
        bq[:, :3] = R.quat_rotate(qz, bq[:, :3]) + shift
        bq[:, 3:] = R.quat_mul(qz.expand(4, 4), bq[:, 3:])
        bqd[:, :3], bqd[:, 3:] = R.quat_rotate(qz, bqd[:, :3]), R.quat_rotate(qz, bqd[:, 3:])
        return bq, bqd

    def view(bq, bqd, bq1, bqd1):
        s0 = R.generalized_state(bq[None], bqd[None], axis)
        s1 = R.generalized_state(bq1[None], bqd1[None], axis)
        inp = R.model_inputs(s0, *R.contact_features(bq[None], *slot), torch.zeros(1, 3), torch.zeros(1, 3))
        return inp, R.state_to_prediction(s0, s1)

    a_in, a_t = view(torch.tensor(bq0), torch.tensor(bqd0), torch.tensor(bq1), torch.tensor(bqd1))
    b_in, b_t = view(*move(bq0, bqd0), *move(bq1, bqd1))
    for k in a_in:
        assert torch.allclose(a_in[k], b_in[k], atol=1e-5), k
    assert torch.allclose(a_t, b_t, atol=1e-5)
