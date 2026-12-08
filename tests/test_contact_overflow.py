"""Contacts beyond contacts.max_per_world are dropped, counted and capped.

batch_contact_data_kernel copies Newton's contacts into per-world slots and keeps counting past
the capacity. Before the count was capped, the per-pair reduction (fps, top_k, cluster) looped up
to that count and read past the end of the per-world arrays.
"""

import newton
import numpy as np
import warp as wp
from ostrich.core.engine import OstrichEngine
from ostrich.core.engine_config import ContactsConfig
from ostrich.core.engine_config import OstrichEngineConfig
from ostrich.core.logging_config import LoggingConfig
from ostrich.core.model_builder import OstrichModelBuilder

wp.init()

DT = 0.01


def _three_boxes_on_ground():
    b = OstrichModelBuilder()
    b.add_ground_plane()
    for x in (-0.5, 0.0, 0.5):
        body = b.add_body(xform=wp.transform(wp.vec3(x, 0.0, 0.1), wp.quat_identity()))
        b.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    return b.finalize_replicated(num_worlds=1, gravity=-9.81)


def _step(config):
    model = _three_boxes_on_ground()
    engine = OstrichEngine(model=model, sim_steps=1, config=config, logging_config=LoggingConfig())
    state_in, state_out = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
    contacts = model.collide(state_in)
    engine.step(state_in, state_out, model.control(), contacts, DT)
    wp.synchronize()
    return engine.ostrich_contacts, int(contacts.rigid_contact_count.numpy()[0]), state_out


def test_overflow_is_capped_and_counted():
    cap = 4
    oc, newton_count, state = _step(OstrichEngineConfig(contacts=ContactsConfig(max_per_world=cap)))
    assert newton_count > cap  # four corners per box
    assert int(oc.contact_count.numpy()[0]) == cap
    assert int(oc.dropped.numpy()[0]) == newton_count - cap
    assert np.all(np.isfinite(state.body_q.numpy()))


def test_default_capacity_keeps_every_contact():
    oc, newton_count, _ = _step(OstrichEngineConfig())
    assert int(oc.dropped.numpy()[0]) == 0
    assert int(oc.contact_count.numpy()[0]) <= newton_count
