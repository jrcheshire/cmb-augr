"""Independent Gaussian priors and a positivity bijector.

Samplers and optimizers work in an unconstrained space. :class:`PositivityTransform` maps the
non-negative amplitudes to ``(0, inf)`` with a softplus and leaves the others unchanged.
:class:`GaussianPrior` applies the ``FisherForecast`` prior convention, a 1-sigma Gaussian centred
on the fiducial; parameters without an entry are flat (improper).
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

# Parameters bounded by default. r is left out so that the sampled sigma(r) is comparable with the
# symmetric Fisher sigma(r).
DEFAULT_POSITIVE_PARAMS: frozenset[str] = frozenset({"A_lens", "A_dust", "A_sync", "A_res"})


def _inv_softplus(x: jax.Array) -> jax.Array:
    """``ln(expm1(x))``, the inverse of :func:`jax.nn.softplus`, stable for ``x > 0``."""
    return x + jnp.log(-jnp.expm1(-x))


class PositivityTransform(eqx.Module):
    """Elementwise softplus (where ``positive``) or identity bijector."""

    positive: jax.Array  # (n_free,) bool

    def forward(self, u: jax.Array) -> jax.Array:
        """Unconstrained ``u`` to constrained parameters, ``(n_free,)``."""
        return jnp.where(self.positive, jax.nn.softplus(u), u)

    def inverse(self, x: jax.Array) -> jax.Array:
        """Constrained parameters to ``u``; non-positive values in bounded slots are floored."""
        x_safe = jnp.where(self.positive, jnp.maximum(x, jnp.finfo(x.dtype).tiny), 1.0)
        return jnp.where(self.positive, _inv_softplus(x_safe), x)

    def forward_log_det_jacobian(self, u: jax.Array) -> jax.Array:
        """Summed ``ln|dx/du|``; identity slots give 0."""
        return jnp.sum(jnp.where(self.positive, -jax.nn.softplus(-u), 0.0))

    @classmethod
    def from_names(
        cls, free_names: list[str], positive_params: frozenset[str] = DEFAULT_POSITIVE_PARAMS
    ) -> PositivityTransform:
        """Bound the ``free_names`` that are in ``positive_params``."""
        return cls(positive=jnp.array([n in positive_params for n in free_names]))


class GaussianPrior(eqx.Module):
    """Independent Gaussian priors on the constrained free vector; precision 0 means flat."""

    means: jax.Array  # (n_free,) prior means (fiducial values)
    precisions: jax.Array  # (n_free,) 1/σ²; 0 = flat

    def log_prob(self, free_params: jax.Array) -> jax.Array:
        """``-1/2 sum_i (x_i - mean_i)^2 / sigma_i^2``, unnormalized."""
        return -0.5 * jnp.sum(self.precisions * (free_params - self.means) ** 2)

    @classmethod
    def from_priors(
        cls, free_names: list[str], fiducial: dict[str, float], priors: dict[str, float]
    ) -> GaussianPrior:
        """Build from fiducial values (means) and a ``{name: sigma}`` dict."""
        means = jnp.array([float(fiducial[n]) for n in free_names])
        precisions = jnp.array(
            [1.0 / float(priors[n]) ** 2 if n in priors else 0.0 for n in free_names]
        )
        return cls(means=means, precisions=precisions)
