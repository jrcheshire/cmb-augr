"""L-BFGS maximum-a-posteriori estimate, with a dithered multistart.

Works on any scalar ``log_prob(u)`` of the unconstrained free-parameter vector, such as
:attr:`augr.likelihood.posterior.Posterior.log_prob`, and maximizes it. The result is a robust
centre for NUTS starts and for :func:`augr.likelihood.profile.compute_profile_sigma`.

Asimov data put the mode at the fiducial, where the multi-field Hamimeche-Lewis gradient is NaN
(see :mod:`augr.likelihood.hl`). Such a fit stops on the loss-change criterion and can report a
NaN ``grad_norm``; that is expected.

Requires ``optax`` (the ``[sampling]`` extra), imported inside :func:`run_mle`.
"""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp


class MLEResult(eqx.Module):
    """Result of one L-BFGS run.

    Attributes
    ----------
    x : ``(n_free,)``
        Mode in unconstrained space, ordered as ``Posterior.free_names`` (map back with
        :func:`augr.likelihood.nuts.constrain`).
    log_prob : scalar
        Log-posterior at ``x``.
    grad_norm : scalar
        Infinity norm of the gradient at ``x``; per unit of ``scale`` if that was passed.
    n_iter : scalar int
        Number of L-BFGS updates.
    converged : scalar bool
        True if the gradient or loss-change tolerance was met, False if ``max_iter`` was reached.
    """

    x: jax.Array
    log_prob: jax.Array
    grad_norm: jax.Array
    n_iter: jax.Array
    converged: jax.Array


def run_mle(
    log_prob: Callable[[jax.Array], jax.Array],
    init_position: jax.Array,
    *,
    scale: jax.Array | None = None,
    max_iter: int = 200,
    g_tol: float = 1e-6,
    f_tol: float = 1e-12,
    memory_size: int = 10,
) -> MLEResult:
    """Maximize a scalar JAX-traceable ``log_prob`` with :func:`optax.lbfgs`.

    With ``loss = -log_prob``, stops when the gradient infinity norm is at most ``g_tol``, when the
    loss changes by at most ``f_tol * (1 + |loss|)``, or after ``max_iter`` updates.

    Parameters
    ----------
    log_prob
        Scalar log-posterior of a flat unconstrained vector, e.g. ``Posterior.log_prob``.
    init_position
        Starting point ``(n_free,)``, unconstrained.
    scale
        Typical width of each parameter ``(n_free,)``, e.g. ``sqrt(diag(fisher_cov))``. The search
        then runs in ``(x - init_position) / scale``. Pass it for any foreground posterior: the
        widths span three decades, and the unscaled search reaches ``max_iter`` short of the mode.
    max_iter
        Maximum number of L-BFGS updates.
    g_tol
        Tolerance on the gradient infinity norm, per unit of ``scale`` if given.
    f_tol
        Tolerance on the loss change, relative to ``1 + |loss|``.
    memory_size
        L-BFGS history length.

    Returns
    -------
    :class:`MLEResult`, a pytree that can be returned from ``jax.jit`` and ``jax.vmap``.
    """
    import optax

    if scale is not None:
        scale = jnp.asarray(scale)
        res = run_mle(
            lambda z: log_prob(init_position + scale * z), jnp.zeros_like(init_position),
            max_iter=max_iter, g_tol=g_tol, f_tol=f_tol, memory_size=memory_size,
        )
        return eqx.tree_at(lambda r: r.x, res, init_position + scale * res.x)

    def loss_fn(u: jax.Array) -> jax.Array:
        return -log_prob(u)

    opt = optax.lbfgs(memory_size=memory_size)
    val_grad = optax.value_and_grad_from_state(loss_fn)

    init_state = opt.init(init_position)
    init_loss, init_grad = val_grad(init_position, state=init_state)
    init_gnorm = jnp.linalg.norm(init_grad, ord=jnp.inf)
    init_converged = init_gnorm <= g_tol

    # Carry: (x, opt_state, loss, grad_norm, prev_loss_for_ftol, n_iter, converged).
    init_carry = (
        init_position,
        init_state,
        init_loss,
        init_gnorm,
        jnp.asarray(jnp.inf, dtype=init_loss.dtype),
        jnp.asarray(0, dtype=jnp.int32),
        init_converged,
    )

    def cond(carry):
        _x, _state, _loss, _gnorm, _prev_loss, n_iter, converged = carry
        return jnp.logical_and(n_iter < max_iter, jnp.logical_not(converged))

    def body(carry):
        x, state, loss, _gnorm, _prev_loss, n_iter, _converged = carry
        _val, grad = val_grad(x, state=state)
        update, new_state = opt.update(
            grad,
            state,
            x,
            value=loss,
            grad=grad,
            value_fn=loss_fn,
        )
        x_new = optax.apply_updates(x, update)
        new_loss, new_grad = val_grad(x_new, state=new_state)
        new_gnorm = jnp.linalg.norm(new_grad, ord=jnp.inf)
        df = jnp.abs(new_loss - loss)
        rel_floor = 1.0 + jnp.abs(new_loss)
        converged_g = new_gnorm <= g_tol
        converged_f = df <= f_tol * rel_floor
        converged = jnp.logical_or(converged_g, converged_f)
        return (x_new, new_state, new_loss, new_gnorm, loss, n_iter + 1, converged)

    final = jax.lax.while_loop(cond, body, init_carry)
    x_f, _state_f, loss_f, gnorm_f, _prev_f, n_iter_f, converged_f = final
    return MLEResult(
        x=x_f,
        log_prob=-loss_f,
        grad_norm=gnorm_f,
        n_iter=n_iter_f,
        converged=converged_f,
    )


_MAX_START_DRAWS = 100


def make_dithered_starts(
    center: jax.Array,
    dither: jax.Array,
    n_starts: int,
    key: jax.Array,
    *,
    log_prob: Callable[[jax.Array], jax.Array] | None = None,
) -> jax.Array:
    """Draw starting points ``center + N(0, dither^2)``; returns ``(n_starts, n_free)``.

    ``center`` and ``dither`` are ``(n_free,)`` in unconstrained space, e.g. ``mle.best.x`` and
    ``sqrt(diag(fisher_cov))``.

    With ``log_prob``, a start where it is not finite is redrawn and the others keep their draw.
    Pass it when starting a sampler: a chain cannot leave a point of zero probability, and the
    Hamimeche-Lewis posterior has such a region ~1 sigma below its mode in ``r``. Raises
    ``ValueError`` if 100 draws of one start all fail.
    """
    if center.shape != dither.shape:
        raise ValueError(f"center.shape {center.shape} != dither.shape {dither.shape}")
    if center.ndim != 1:
        raise ValueError(f"center must be 1-D, got shape {center.shape}")
    n_free = center.shape[0]
    eps = jax.random.normal(key, shape=(n_starts, n_free), dtype=center.dtype)
    starts = center[None, :] + eps * dither[None, :]
    if log_prob is None:
        return starts
    out = []
    for j, x in enumerate(starts):
        for attempt in range(_MAX_START_DRAWS):
            if bool(jnp.isfinite(log_prob(x))):
                break
            k = jax.random.fold_in(jax.random.fold_in(key, j), attempt)
            x = center + dither * jax.random.normal(k, (n_free,), dtype=center.dtype)
        else:
            raise ValueError(
                f"no start with a finite log_prob in {_MAX_START_DRAWS} draws around the "
                "center; is the center itself valid, and the dither not too wide?"
            )
        out.append(x)
    return jnp.stack(out)


class MLESearchResult(eqx.Module):
    """Result of a multistart search.

    Attributes
    ----------
    best : :class:`MLEResult`
        The run with the highest finite ``log_prob``.
    all_x : ``(n_starts, n_free)``
        End point of each run.
    all_log_prob, all_grad_norm, all_n_iter, all_converged : ``(n_starts,)``
        The :class:`MLEResult` fields of each run.
    init_positions : ``(n_starts, n_free)``
        The starting points.
    """

    best: MLEResult
    all_x: jax.Array
    all_log_prob: jax.Array
    all_grad_norm: jax.Array
    all_n_iter: jax.Array
    all_converged: jax.Array
    init_positions: jax.Array


def run_mle_search(
    log_prob: Callable[[jax.Array], jax.Array],
    init_positions: jax.Array,
    *,
    scale: jax.Array | None = None,
    max_iter: int = 200,
    g_tol: float = 1e-6,
    f_tol: float = 1e-12,
    memory_size: int = 10,
) -> MLESearchResult:
    """Run :func:`run_mle` from each row of ``init_positions`` and keep the best.

    ``init_positions`` is ``(n_starts, n_free)``, from :func:`make_dithered_starts` or
    :func:`augr.likelihood.nuts.draw_fisher_inits`. ``scale`` and the tolerances go to
    :func:`run_mle`. Returns a :class:`MLESearchResult`.

    The best run is the highest ``log_prob`` ignoring NaN, whether or not it converged, so check
    ``best.converged``. NaN arises when a start or line search makes an unbounded foreground
    amplitude negative, because the dust-synchrotron cross-spectrum takes its square root. Use
    modest dither, or bound the amplitudes with :class:`~augr.likelihood.prior.PositivityTransform`.

    The starts run in a Python loop: under ``jax.vmap`` every ``while_loop`` would run as long as
    the slowest start.
    """
    if init_positions.ndim != 2:
        raise ValueError(
            f"init_positions must be 2-D (n_starts, n_free); got shape {init_positions.shape}"
        )

    @jax.jit  # one compilation for all starts
    def fit(x0: jax.Array) -> MLEResult:
        return run_mle(
            log_prob, x0, scale=scale, max_iter=max_iter, g_tol=g_tol, f_tol=f_tol,
            memory_size=memory_size,
        )

    results = [fit(x0) for x0 in init_positions]

    all_x = jnp.stack([r.x for r in results], axis=0)
    all_log_prob = jnp.stack([r.log_prob for r in results], axis=0)
    all_grad_norm = jnp.stack([r.grad_norm for r in results], axis=0)
    all_n_iter = jnp.stack([r.n_iter for r in results], axis=0)
    all_converged = jnp.stack([r.converged for r in results], axis=0)

    best_idx = jnp.nanargmax(all_log_prob)
    best = MLEResult(
        x=all_x[best_idx],
        log_prob=all_log_prob[best_idx],
        grad_norm=all_grad_norm[best_idx],
        n_iter=all_n_iter[best_idx],
        converged=all_converged[best_idx],
    )

    return MLESearchResult(
        best=best,
        all_x=all_x,
        all_log_prob=all_log_prob,
        all_grad_norm=all_grad_norm,
        all_n_iter=all_n_iter,
        all_converged=all_converged,
        init_positions=init_positions,
    )
