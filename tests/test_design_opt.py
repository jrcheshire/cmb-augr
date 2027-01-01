"""Tests for augr.design_opt on a quadratic stand-in for the map-based objective.

``loss(params, ctx) = ||params - ctx||^2``, where ``ctx`` stands for a Monte
Carlo ensemble: a noisy target for training, the exact target for validation.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax

from augr.design_opt import (
    build_design_objectives,
    held_out_gain,
    stochastic_design_descent,
)


def _quadratic_loss(params, ctx):
    return jnp.sum((params - ctx) ** 2)


def test_descent_recovers_target_and_selects_best_on_val():
    target = jnp.array([1.0, -2.0, 0.5])
    value_fn, vg_fn = build_design_objectives(_quadratic_loss)

    def make_train_ctx(i):
        return target + 0.1 * jax.random.normal(jax.random.PRNGKey(i), target.shape)

    result = stochastic_design_descent(
        value_fn,
        vg_fn,
        jnp.zeros(3),
        make_train_ctx=make_train_ctx,
        val_ctx=target,
        optimizer=optax.adam(0.2),
        steps=200,
        resample_every=1,
    )

    assert result.val_curve[-1] < 0.5 * result.val_curve[0]
    assert float(jnp.linalg.norm(result.params_best - target)) < 0.1
    assert result.train_curve.shape == (200,)
    assert result.val_curve.shape == (200,)
    assert 0 <= result.n_to_best < 200
    assert result.per_eval_s >= 0.0


def test_best_on_val_tracks_validation_minimum():
    """params_best is the step of lowest validation loss.

    The descent starts at the validation optimum and training pulls it away, so
    the final step is worse than an earlier one.
    """
    val_target = jnp.zeros(2)
    train_target = jnp.array([5.0, 5.0])
    value_fn, vg_fn = build_design_objectives(_quadratic_loss)

    result = stochastic_design_descent(
        value_fn,
        vg_fn,
        jnp.zeros(2),
        make_train_ctx=lambda i: train_target,
        val_ctx=val_target,
        optimizer=optax.sgd(0.1),
        steps=80,
        resample_every=1,
    )

    assert result.n_to_best == int(np.argmin(result.val_curve))
    assert result.val_curve[-1] >= result.val_curve[result.n_to_best]
    assert float(jnp.linalg.norm(result.params_best - val_target)) <= float(
        jnp.linalg.norm(result.params_final - val_target)
    )


def test_held_out_gain_sign():
    """Positive for a design with lower loss than the baseline, negative for higher."""
    value_fn, _ = build_design_objectives(_quadratic_loss)
    target = jnp.zeros(3)
    test_ctxs = [target, target + 0.01]
    baseline = jnp.array([1.0, 1.0, 1.0])
    better = jnp.array([0.1, 0.1, 0.1])
    worse = jnp.array([2.0, 2.0, 2.0])

    assert np.all(held_out_gain(value_fn, test_ctxs, baseline, better) > 0)
    assert np.all(held_out_gain(value_fn, test_ctxs, baseline, worse) < 0)
