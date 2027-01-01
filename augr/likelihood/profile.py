"""Parameter widths at a located mode: curvature and profile likelihood.

* :func:`compute_fisher_at_mle`: width from the Hessian of ``-log_prob``, the Gaussian (Laplace)
  approximation. For the Gaussian likelihood at the fiducial it equals
  :class:`~augr.fisher.FisherForecast`. Do not use it for the Hamimeche-Lewis likelihood at the
  Asimov fiducial, where autodiff derivatives are unreliable (see :mod:`augr.likelihood.hl`); use
  ``FisherForecast`` for the curvature there.
* :func:`compute_profile_sigma`: width from a scan of one parameter with the others re-optimized.
  It includes the non-Gaussian shape of the likelihood and works for Hamimeche-Lewis.

Both take a scalar ``log_prob(u)`` of the unconstrained free vector. Hessian widths are in
unconstrained units, which are physical only for parameters the transform leaves unchanged (``r``
by default).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from augr.likelihood.mle import MLEResult, make_dithered_starts, run_mle


class FisherAtMLE(eqx.Module):
    """Hessian of ``-log_prob`` at the mode, in unconstrained space.

    ``hessian`` and its inverse ``cov`` are ``(n_free, n_free)``; ``sigmas`` is ``sqrt(diag(cov))``.
    ``gradient`` is the gradient of ``-log_prob`` at ``x`` and should be close to 0. ``eigvals`` are
    the ascending eigenvalues of ``hessian``, and ``condition_number`` is
    ``max(eigvals) / max(min(eigvals), 1e-30)``. Arrays are ordered as ``free_names`` (static).
    """

    hessian: jax.Array
    cov: jax.Array
    sigmas: jax.Array
    gradient: jax.Array
    eigvals: jax.Array
    condition_number: jax.Array
    x: jax.Array
    free_names: tuple[str, ...] = eqx.field(static=True)


def compute_fisher_at_mle(
    log_prob: Callable[[jax.Array], jax.Array],
    x_mle: jax.Array,
    free_names: Sequence[str],
) -> FisherAtMLE:
    """Hessian of ``-log_prob`` at ``x_mle``, returned as a :class:`FisherAtMLE`.

    ``log_prob`` is any twice-differentiable scalar function of the unconstrained free vector, e.g.
    ``Posterior.log_prob``. See the module docstring for the Hamimeche-Lewis limitation.
    """
    n_free = int(x_mle.shape[0])
    if len(free_names) != n_free:
        raise ValueError(f"len(free_names) ({len(free_names)}) != x_mle.shape[0] ({n_free})")

    def neg(u: jax.Array) -> jax.Array:
        return -log_prob(u)

    gradient = jax.grad(neg)(x_mle)
    hessian = jax.hessian(neg)(x_mle)
    cov = jnp.linalg.inv(hessian)
    sigmas = jnp.sqrt(jnp.diag(cov))
    eigvals = jnp.linalg.eigvalsh(hessian)
    condition_number = jnp.max(eigvals) / jnp.maximum(
        jnp.min(eigvals), jnp.asarray(1e-30, dtype=eigvals.dtype)
    )
    return FisherAtMLE(
        hessian=hessian,
        cov=cov,
        sigmas=sigmas,
        gradient=gradient,
        eigvals=eigvals,
        condition_number=condition_number,
        x=x_mle,
        free_names=tuple(free_names),
    )


def compute_profile_sigma(
    log_prob: Callable[[jax.Array], jax.Array],
    free_names: Sequence[str],
    target: str,
    x_mle: jax.Array,
    fisher_sigma: jax.Array,
    transform,
    *,
    n_grid: int = 15,
    n_search: int = 3,
    n_sigma: float = 3.0,
    inner_scale: float = 0.3,
    key: jax.Array | None = None,
    max_iter: int = 200,
    g_tol: float = 1e-6,
    return_curve: bool = False,
) -> float | tuple[float, dict[str, np.ndarray | float]]:
    """Profile-likelihood width of one free parameter.

    Scans ``target`` over ``n_sigma * fisher_sigma[target]`` on each side of the mode, re-optimizes
    the other parameters at each grid point with :func:`augr.likelihood.mle.run_mle` (best finite
    value of ``n_search`` starts), and fits ``Delta(-ln P) = (x - x_mle)^2 / (2 sigma^2)`` to the
    points with ``Delta < 2``. Uses only values of ``log_prob`` in the fit. Warns if a grid point in
    the fit did not converge. Needs at least two free parameters.

    Parameters
    ----------
    log_prob
        Scalar log-posterior of the unconstrained free vector (``Posterior.log_prob``).
    free_names
        Parameter names in free-vector order.
    target
        Parameter to profile.
    x_mle
        ``(n_free,)`` unconstrained mode, e.g. ``mle.best.x``: grid centre and start of the refits.
    fisher_sigma
        ``(n_free,)`` marginal widths, e.g. ``sqrt(diag(fisher_cov))``. Sets the grid range, and the
        dither and scale of the refits.
    transform
        Elementwise bijector from unconstrained to physical parameters.
    n_grid, n_search, n_sigma, inner_scale
        Number of grid points, starts per grid point, grid half-width in sigma, and dither of the
        refit starts as a fraction of ``fisher_sigma``.
    key
        PRNG key for the dithers (default ``PRNGKey(0)``).
    max_iter, g_tol
        Passed to :func:`run_mle`.
    return_curve
        Also return a dict with ``grid``, ``logp_profile``, ``fit_window_mask``, ``x0`` and
        ``half_width``.

    Returns
    -------
    sigma : float
        Width in the physical units of ``target``.
    curve : dict
        Only if ``return_curve``.
    """
    if key is None:
        key = jax.random.PRNGKey(0)
    names = list(free_names)
    n_free = int(x_mle.shape[0])
    if len(names) != n_free:
        raise ValueError(f"len(free_names) ({len(names)}) != x_mle.shape[0] ({n_free})")
    if target not in names:
        raise ValueError(f"target {target!r} not in free_names {names}")
    t = names.index(target)
    other_idx = [i for i in range(n_free) if i != t]
    other_idx_arr = jnp.asarray(other_idx, dtype=int)

    x_mle_phys = transform.forward(x_mle)
    v0 = float(x_mle_phys[t])
    half_width = float(n_sigma * float(fisher_sigma[t]))
    grid = np.linspace(v0 - half_width, v0 + half_width, n_grid)

    u_red0 = x_mle[other_idx_arr]
    sigma_red = fisher_sigma[other_idx_arr]
    dither_red = inner_scale * sigma_red

    # The grid value and the start are arguments, so one compiled fit serves them all.
    @jax.jit
    def fit(u_t: jax.Array, init: jax.Array) -> MLEResult:
        def reduced(u_red: jax.Array) -> jax.Array:
            u_full = (
                jnp.zeros(n_free, dtype=x_mle.dtype).at[t].set(u_t).at[other_idx_arr].set(u_red)
            )
            return log_prob(u_full)

        return run_mle(reduced, init, scale=sigma_red, max_iter=max_iter, g_tol=g_tol)

    logp_profile = np.empty(n_grid, dtype=np.float64)
    converged = np.zeros(n_grid, dtype=bool)
    for i, v in enumerate(grid):
        u_t = transform.inverse(x_mle_phys.at[t].set(v))[t]
        if n_free == 1:  # nothing to profile out
            logp_profile[i] = float(log_prob(x_mle.at[t].set(u_t)))
            converged[i] = True
            continue

        inits = make_dithered_starts(u_red0, dither_red, n_search, jax.random.fold_in(key, i))
        fits = [fit(u_t, x0) for x0 in inits]
        logps = np.asarray([float(f.log_prob) for f in fits])
        j = int(np.argmax(np.where(np.isfinite(logps), logps, -np.inf)))
        logp_profile[i] = logps[j]
        converged[i] = bool(fits[j].converged)

    peak = float(np.nanmax(logp_profile))
    delta = peak - logp_profile  # Delta(-ln P) >= 0
    dx = grid - v0

    window = np.isfinite(delta) & (delta < 2.0)
    if int(window.sum()) < 3:
        window = np.isfinite(delta)
    n_bad = int(np.sum(window & ~converged))
    if n_bad:
        warnings.warn(
            f"profile of {target!r}: the inner fit did not converge at {n_bad} of the "
            f"{int(window.sum())} grid points used; sigma may be inaccurate (raise max_iter "
            "or n_search).",
            stacklevel=2,
        )

    dxw = dx[window]
    d = delta[window]
    a_num = float(np.sum(d * dxw**2))
    a_den = float(np.sum(dxw**4))
    if a_den < 1e-30 or a_num < 1e-30:
        # Degenerate parabola: use the half-width at Delta = 0.5, averaged over both sides.
        right = np.where((grid > v0) & (delta > 0.5))[0]
        left = np.where((grid < v0) & (delta > 0.5))[0]
        hw_r = (grid[right[0]] - v0) if len(right) else half_width
        hw_l = (v0 - grid[left[-1]]) if len(left) else half_width
        sigma = float(0.5 * (hw_r + hw_l))
    else:
        a = a_num / a_den  # Delta = a dx^2, a = 1 / (2 sigma^2)
        sigma = float(1.0 / np.sqrt(2.0 * a))

    if return_curve:
        curve: dict[str, np.ndarray | float] = {
            "grid": grid,
            "logp_profile": logp_profile,
            "fit_window_mask": window,
            "x0": v0,
            "half_width": half_width,
        }
        return sigma, curve
    return sigma
