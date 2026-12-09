"""The Newton residual ||F|| as the solver itself would see it at the current
iterate, for experiments that report how far each step converged."""
import dataclasses

import numpy as np
import warp as wp
from ostrich.core.residual import compute_residual


def residual_vector(engine):
    """F with the friction weights w at the current iterate (not lagged one
    iteration, not under-relaxed) and, under nr.friction_model="fbsoc", with the
    fbsoc rows. Leaves the engine state unchanged."""
    data = engine.data
    cfg = dataclasses.replace(engine._nr_config, nr=dataclasses.replace(engine._nr_config.nr, w_relaxation=1.0))
    saved_prev = wp.clone(data._constr_force_prev_iter)
    saved_w = wp.clone(data.friction_w)
    wp.copy(dest=data._constr_force_prev_iter, src=data._constr_force)
    compute_residual(engine.ostrich_model, engine.ostrich_contacts, data, cfg, engine.dims)
    if engine.fbsoc is not None:
        engine.fbsoc.apply(linear=False)
    F = data._res.numpy()[0].copy()
    wp.copy(dest=data._constr_force_prev_iter, src=saved_prev)
    wp.copy(dest=data.friction_w, src=saved_w)
    return F


def true_residual(engine):
    """‖F‖ of residual_vector."""
    return float(np.linalg.norm(residual_vector(engine)))
