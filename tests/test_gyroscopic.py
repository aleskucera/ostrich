"""Regression test for the sign of the gyroscopic term.

Euler's equation in the world frame is I dw/dt = tau - w x (I w). The dynamics
residual used to add +w x (I w) instead, which acts like a spurious torque of
2 w x (I w) on any body whose angular velocity is off its principal axes.

Scene: one free body with inertia diag(0.1, 0.2, 0.3), no gravity, no contacts,
spun about its intermediate (y) axis with a small perturbation. That spin is
unstable, so the body must tumble, while its world-frame angular momentum
L = R I R^T w stays constant because no torque acts. With the wrong sign L
swings through almost 180 degrees; with the gyroscopic term switched off the
body does not tumble at all.
"""

import newton
import numpy as np
import warp as wp
from ostrich.core.engine import OstrichEngine
from ostrich.core.engine_config import NewtonRaphsonConfig
from ostrich.core.engine_config import OstrichEngineConfig
from ostrich.core.logging_config import LoggingConfig
from ostrich.core.model_builder import OstrichModelBuilder

wp.init()

I_BODY = np.diag([0.1, 0.2, 0.3])


def _rotation(q):
    x, y, z, w = q  # warp quaternion order (x, y, z, w)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _spin_intermediate_axis(dt=0.005, duration=2.0):
    """Return the angular momentum and angular velocity history of the spinning body."""
    builder = OstrichModelBuilder()
    builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
        mass=1.0,
        inertia=wp.mat33(*I_BODY.flatten()),
        lock_inertia=True,
    )
    model = builder.finalize_replicated(num_worlds=1, gravity=0.0)
    engine = OstrichEngine(
        model=model,
        sim_steps=1,
        config=OstrichEngineConfig(nr=NewtonRaphsonConfig(max_iters=30, atol=1e-8)),
        logging_config=LoggingConfig(),
    )
    state, next_state = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    state.body_qd.assign(np.array([[0.0, 0.0, 0.0, 0.05, 4.0, 0.05]], dtype=np.float32))
    control = model.control()

    momenta, omegas = [], []
    for _ in range(int(round(duration / dt))):
        contacts = model.collide(state)
        engine.step(state, next_state, control, contacts, dt)
        wp.copy(state.body_q, next_state.body_q)
        wp.copy(state.body_qd, next_state.body_qd)
        R = _rotation(state.body_q.numpy()[0][3:].astype(np.float64))
        w = state.body_qd.numpy()[0][3:].astype(np.float64)
        momenta.append(R @ I_BODY @ R.T @ w)
        omegas.append(w)
    return np.array(momenta), np.array(omegas)


def test_torque_free_tumble_conserves_angular_momentum():
    momenta, omegas = _spin_intermediate_axis()
    L0 = I_BODY @ np.array([0.05, 4.0, 0.05])  # body starts unrotated
    drift = np.max(np.linalg.norm(momenta - L0, axis=1)) / np.linalg.norm(L0)
    tumble = np.max(np.linalg.norm(omegas[:, [0, 2]], axis=1))

    # The spin must become unstable: the off-axis rate grows from 0.07 rad/s.
    assert tumble > 0.5, f"body did not tumble (max off-axis rate {tumble:.3f} rad/s)"
    # With the correct sign the drift is first-order time-step error, about 2%
    # at dt = 5 ms over 2 s; with the wrong sign it is close to 100%.
    assert drift < 0.05, f"angular momentum drifted by {100 * drift:.1f}%"
