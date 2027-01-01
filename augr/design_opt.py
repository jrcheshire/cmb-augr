"""Stochastic design optimization with held-out validation.

For objectives that depend on a Monte-Carlo sample covariance
(:func:`augr.spectrum_stages.mc_cutsky_cov_traced`). Descent on one fixed simulation
ensemble overfits it: the design exploits that sample's noise. Here the training ensemble
is redrawn every ``resample_every`` steps, and the returned design is the best one on a
separate fixed validation ensemble.

The objective is ``loss_fn(params, ctx) -> scalar``, differentiable in ``params``;
``ctx`` is the ensemble (a :class:`~augr.spectrum_stages.CutskyMCContext`). Ensembles of
the same shape reuse one compiled executable.

Usage:
    value_fn, vg_fn = build_design_objectives(loss_fn)
    result = stochastic_design_descent(
        value_fn, vg_fn, init_params,
        make_train_ctx=lambda i: build_ensemble(train_base_seed(i)),  # disjoint seeds
        val_ctx=build_ensemble(val_base_seed),
        optimizer=optax.adam(5e-2), steps=60, resample_every=1)
    gains = held_out_gain(value_fn, test_ctxs, baseline_params, result.params_best)
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import equinox as eqx
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:  # annotations only
    import optax


@dataclass(frozen=True)
class DesignDescentResult:
    """Outcome of :func:`stochastic_design_descent`.

    Attributes:
        params_final:  Design after the last optimizer step.
        params_best:   Design with the lowest validation loss; the one to report.
        n_to_best:     Step index at which ``val_curve`` is minimal.
        steps:         ``arange(n_steps)``.
        train_curve:   Objective on the training ensemble per step.
        val_curve:     Objective on the validation ensemble per step, at the same
                       ``params`` as ``train_curve``.
        per_eval_s:    Median value-and-gradient wall time [s], excluding the first
                       evaluation (which compiles).
    """

    params_final: Any
    params_best: Any
    n_to_best: int
    steps: np.ndarray
    train_curve: np.ndarray
    val_curve: np.ndarray
    per_eval_s: float


def build_design_objectives(
    loss_fn: Callable[[Any, Any], jnp.ndarray],
) -> tuple[
    Callable[[Any, Any], jnp.ndarray], Callable[[Any, Any], tuple[jnp.ndarray, Any]]
]:
    """Jit ``loss_fn(params, ctx)`` into ``(value_fn, value_and_grad_fn)``.

    The gradient is with respect to ``params`` only. Build once and reuse both functions,
    including in :func:`held_out_gain`, so that every evaluation shares the compiled code.
    """
    value_fn = eqx.filter_jit(loss_fn)
    vg_fn = eqx.filter_jit(eqx.filter_value_and_grad(loss_fn))
    return value_fn, vg_fn


def stochastic_design_descent(
    value_fn: Callable[[Any, Any], jnp.ndarray],
    vg_fn: Callable[[Any, Any], tuple[jnp.ndarray, Any]],
    init_params: Any,
    *,
    make_train_ctx: Callable[[int], Any],
    val_ctx: Any,
    optimizer: optax.GradientTransformation,
    steps: int,
    resample_every: int = 1,
    on_step: Callable[[int, Any, float, float], None] | None = None,
) -> DesignDescentResult:
    """Descent with redrawn training ensembles and best-on-validation selection.

    Args:
        value_fn, vg_fn:  From :func:`build_design_objectives`.
        init_params:      Initial design pytree (every leaf a floating-point array).
        make_train_ctx:   ``resample_index -> ctx``, called every ``resample_every`` steps
            with ``step // resample_every``. Each index must give an ensemble with its own
            seeds, disjoint from ``val_ctx`` and any test ensembles.
        val_ctx:          Fixed validation ensemble.
        optimizer:        An ``optax`` transformation, e.g. ``optax.adam(lr)``.
        steps:            Number of optimizer steps (at least 1).
        resample_every:   Steps between redraws of the training ensemble.
        on_step:          Optional ``callback(step, params, train_loss, val_loss)``.

    Returns:
        A :class:`DesignDescentResult`.
    """
    # Imported here so that the rest of the module works without optax installed.
    import optax

    params = init_params
    state = optimizer.init(params)
    train_curve: list[float] = []
    val_curve: list[float] = []
    eval_times: list[float] = []
    best_val, best_params = np.inf, params
    train_ctx = None

    for step in range(steps):
        if step % resample_every == 0:
            train_ctx = make_train_ctx(step // resample_every)
        t0 = time.time()
        s_tr, grad = vg_fn(params, train_ctx)
        eval_times.append(time.time() - t0)
        s_tr = float(s_tr)
        s_va = float(value_fn(params, val_ctx))
        train_curve.append(s_tr)
        val_curve.append(s_va)
        if s_va < best_val:
            best_val, best_params = s_va, params
        if on_step is not None:
            on_step(step, params, s_tr, s_va)
        updates, state = optimizer.update(grad, state, params)
        params = optax.apply_updates(params, updates)

    per_eval_s = (
        float(np.median(eval_times[1:]))
        if len(eval_times) > 1
        else float(eval_times[0])
    )
    return DesignDescentResult(
        params_final=params,
        params_best=best_params,
        n_to_best=int(np.argmin(np.asarray(val_curve))),
        steps=np.arange(steps),
        train_curve=np.asarray(train_curve),
        val_curve=np.asarray(val_curve),
        per_eval_s=per_eval_s,
    )


def held_out_gain(
    value_fn: Callable[[Any, Any], jnp.ndarray],
    test_ctxs: list[Any],
    baseline_params: Any,
    params: Any,
) -> np.ndarray:
    """Percent improvement of ``params`` over ``baseline_params`` on each test ensemble.

    ``100 * (loss(baseline) - loss(params)) / loss(baseline)`` for each ensemble in
    ``test_ctxs``, which must be disjoint from the training and validation ensembles.
    Meaningful for a positive loss such as sigma(r).
    """
    gains = []
    for ctx in test_ctxs:
        s_base = float(value_fn(baseline_params, ctx))
        s_opt = float(value_fn(params, ctx))
        gains.append(100.0 * (s_base - s_opt) / s_base)
    return np.asarray(gains)
