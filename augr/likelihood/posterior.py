"""Assemble a model, likelihood, prior and transform into a log-posterior.

For an unconstrained free vector ``u`` with ``x = transform.forward(u)``, the log-posterior is

    ln L(model.predict(full)) + ln pi(x) + ln|dx/du|,

where ``full`` is the fiducial vector with the free entries replaced by ``x``.

The likelihoods use Asimov data, so ``log_prob`` without the Jacobian term peaks at the fiducial.
The multi-field Hamimeche-Lewis gradient is NaN exactly there (see :mod:`augr.likelihood.hl`), so
start samplers away from it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class Posterior:
    """Log-posterior over the unconstrained free-parameter vector.

    Attributes
    ----------
    log_prob
        Callable ``u (n_free,) -> scalar``, including the log-Jacobian of the transform.
    free_names
        Free-parameter names, in ``model.parameter_names`` order.
    free_idx
        Positions of the free parameters in the full vector.
    fiducial_full
        Full fiducial parameter vector ``(n_all,)``, constrained.
    """

    log_prob: Callable[[jax.Array], jax.Array]
    free_names: tuple[str, ...]
    free_idx: jax.Array
    fiducial_full: jax.Array

    def fiducial_unconstrained(self, transform) -> jax.Array:
        """The fiducial free parameters in unconstrained space."""
        return transform.inverse(self.fiducial_full[self.free_idx])


def make_log_posterior(
    model,
    likelihood,
    prior,
    transform,
    *,
    fiducial: dict[str, float],
    fixed: tuple[str, ...] | list[str] = (),
) -> Posterior:
    """Build a :class:`Posterior` over the free parameters.

    Parameters
    ----------
    model
        A :class:`~augr.likelihood.protocols.SpectrumModel`.
    likelihood
        A :class:`~augr.likelihood.protocols.Likelihood`, built at the fiducial.
    prior
        A :class:`~augr.likelihood.protocols.Prior` over the constrained free vector.
    transform
        Bijector from unconstrained to constrained free parameters, e.g.
        :class:`~augr.likelihood.prior.PositivityTransform`. Prior and transform must use the free
        parameters in ``model.parameter_names`` order.
    fiducial
        Fiducial value of every model parameter; supplies the values of the fixed ones.
    fixed
        Names of parameters held fixed.
    """
    names = list(model.parameter_names)
    fixed_set = set(fixed)
    free_names = tuple(n for n in names if n not in fixed_set)
    free_idx = jnp.array([names.index(n) for n in free_names])
    fid_full = jnp.array([float(fiducial[n]) for n in names])

    def log_prob(u: jax.Array) -> jax.Array:
        x = transform.forward(u)
        full = fid_full.at[free_idx].set(x)
        prediction = model.predict(full)
        return (
            likelihood.log_prob(prediction)
            + prior.log_prob(x)
            + transform.forward_log_det_jacobian(u)
        )

    return Posterior(
        log_prob=log_prob,
        free_names=free_names,
        free_idx=free_idx,
        fiducial_full=fid_full,
    )
