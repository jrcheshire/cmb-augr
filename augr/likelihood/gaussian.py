"""Gaussian (Knox) bandpower log-likelihood.

``-1/2 (d - mu(theta))^T C^-1 (d - mu(theta))`` with ``C`` fixed at the fiducial. Its curvature is
the Fisher matrix, so sampling it reproduces the Fisher sigma(r). The data are the fiducial model
(Asimov), so ``log_prob`` peaks at 0 at the fiducial parameters.
"""

from __future__ import annotations

import equinox as eqx
import jax

from augr.likelihood.hl import _dense_cov_inv
from augr.likelihood.protocols import BinnedSpectra


class GaussianLikelihood(eqx.Module):
    """Knox/Gaussian :class:`~augr.likelihood.protocols.Likelihood` over augr bandpowers."""

    cov_inv: jax.Array  # (n_data, n_data) inverse of the fiducial covariance
    data: jax.Array  # (n_data,) Asimov data vector (fiducial model)

    def residual_vector(self, prediction: BinnedSpectra) -> jax.Array:
        """``mu(theta) - d``, ``(n_data,)``."""
        return prediction.as_vector() - self.data

    def log_prob(self, prediction: BinnedSpectra) -> jax.Array:
        """Scalar log-likelihood, up to a constant."""
        r = self.residual_vector(prediction)
        return -0.5 * r @ self.cov_inv @ r

    @classmethod
    def from_forecast(
        cls,
        signal_model,
        instrument,
        fiducial_params: jax.Array,
    ) -> GaussianLikelihood:
        """Build from the analytic Knox covariance at ``fiducial_params``.

        ``fiducial_params`` is the flat vector in ``signal_model.parameter_names`` order.
        """
        import jax.numpy as jnp

        from augr.covariance import bandpower_covariance_full

        fid = jnp.asarray(fiducial_params)
        cov_inv = _dense_cov_inv(bandpower_covariance_full(signal_model, instrument, fid))
        data = signal_model.data_vector(fid)
        return cls(cov_inv=cov_inv, data=data)

    @classmethod
    def from_external(
        cls,
        signal_model,
        fiducial_params: jax.Array,
        covariance: jax.Array,
    ) -> GaussianLikelihood:
        """Build from a precomputed ``(n_data, n_data)`` bandpower covariance.

        For example ``augr.spectrum_stages.CutskyMC.covariance``. The mean is the signal
        ``signal_model.data_vector(fid)``; noise enters only through the covariance, as in
        ``FisherForecast(external_covariance=...)``, whose Fisher matrix this reproduces.
        """
        import jax.numpy as jnp

        fid = jnp.asarray(fiducial_params)
        cov_inv = _dense_cov_inv(jnp.asarray(covariance))
        data = signal_model.data_vector(fid)
        return cls(cov_inv=cov_inv, data=data)
