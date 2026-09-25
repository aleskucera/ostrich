"""Monte Carlo estimators of the bundled gradient grad F_sigma(theta),
F_sigma(theta) = E_w[L(theta + w)], w ~ N(0, sigma^2 I).

first_order  mean of exact gradients, E[grad L(theta + w)]. Equals grad F only
             when L is continuous; misses the contribution of jumps.
zeroth_order Gaussian-smoothing (score-function) estimator,
             grad F = E[L(theta + w) w] / sigma^2, antithetic form
             E[(L(theta + w) - L(theta - w)) w] / (2 sigma^2). Unbiased for any
             integrable L, jumps included; needs only loss values.
"""
import numpy as np


def draws(rng, n, dim, sigma):
    return rng.standard_normal((n, dim)) * sigma


def first_order(grad_fn, theta, w):
    """grad_fn(theta) -> gradient. w: (n, dim) noise draws."""
    return np.mean([grad_fn(theta + wi) for wi in w], axis=0)


def zeroth_order(loss_fn, theta, w, sigma):
    """Antithetic zeroth-order estimator. 2n loss evaluations."""
    g = np.zeros_like(theta, dtype=np.float64)
    for wi in w:
        g += (loss_fn(theta + wi) - loss_fn(theta - wi)) * wi
    return g / (2.0 * len(w) * sigma**2)


def zeroth_order_samples(loss_fn, theta, w, sigma):
    """Per-draw antithetic terms (n, dim), for standard errors."""
    return np.array([(loss_fn(theta + wi) - loss_fn(theta - wi)) * wi / (2.0 * sigma**2) for wi in w])
