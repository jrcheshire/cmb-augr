"""Hamimeche-Lewis bandpower log-likelihood.

Hamimeche & Lewis 2008 (arXiv:0801.0554). At low mode count a bandpower estimate follows a skewed
chi^2 distribution. The transform ``g(x) = sign(x - 1) sqrt(2 (x - ln x - 1))``, applied to the
eigenvalues of the per-bin matrices, gives a residual ``X_g`` whose Gaussian quadratic form
captures that skew. The covariance inverse ``M_f^-1`` is the full ``(n_data, n_data)`` matrix,
because bins couple when bandpower windows overlap.

**Gradient at the fiducial.** The data are the fiducial model, so there ``R C_hat R = I`` in every
bin. With two or more fields the eigenvalues are degenerate and ``jax.grad`` of ``log_prob`` is
NaN exactly at the fiducial, although the value (0) is correct. Start samplers and optimizers
about 1 sigma away, for example with :func:`augr.likelihood.nuts.draw_fisher_inits`.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from augr.likelihood.ordering import SpectrumLayout, matrices_to_spectra, spectra_to_matrices
from augr.likelihood.protocols import BinnedSpectra

# Eigenvalue floor, multiplied by max(largest eigenvalue, 1).
_EIG_FLOOR_REL = 1e-12


def _eigh_sqrtm(m: jax.Array) -> jax.Array:
    """``sqrtm(M)`` for symmetric PSD ``M``; batched, eigenvalues floored."""
    d, u = jnp.linalg.eigh(m)
    d_max = jnp.max(d, axis=-1, keepdims=True)
    floor = _EIG_FLOOR_REL * jnp.maximum(d_max, 1.0)
    d_clipped = jnp.maximum(d, floor)
    return (u * jnp.sqrt(d_clipped)[..., None, :]) @ jnp.swapaxes(u, -1, -2)


def _eigh_inv_sqrtm(m: jax.Array) -> jax.Array:
    """``inv(sqrtm(M))`` for symmetric PSD ``M``; batched, eigenvalues floored."""
    d, u = jnp.linalg.eigh(m)
    d_max = jnp.max(d, axis=-1, keepdims=True)
    floor = _EIG_FLOOR_REL * jnp.maximum(d_max, 1.0)
    d_clipped = jnp.maximum(d, floor)
    inv_sqrt_d = 1.0 / jnp.sqrt(d_clipped)
    return (u * inv_sqrt_d[..., None, :]) @ jnp.swapaxes(u, -1, -2)


def _safe_g(d: jax.Array) -> jax.Array:
    """``g(d) = sign(d - 1) sqrt(2 (d - ln d - 1))`` with finite gradients.

    ``d`` is floored before the log. The square-root argument is replaced by 1 where it is 0, so
    that the cotangent at ``d = 1`` is finite; autodiff gives 0 there, the analytic ``g'(1)`` is 1.
    """
    d_pos = jnp.maximum(d, _EIG_FLOOR_REL)
    arg = 2.0 * (d_pos - jnp.log(d_pos) - 1.0)
    is_zero = arg <= 0
    arg_safe = jnp.where(is_zero, 1.0, arg)
    sqrt_term = jnp.where(is_zero, 0.0, jnp.sqrt(arg_safe))
    return jnp.sign(d_pos - 1.0) * sqrt_term


def _per_bin_xg(c_l_b: jax.Array, c_l_hat_b: jax.Array, c_fl_12_b: jax.Array) -> jax.Array:
    """``X_b`` for one ``(M, M)`` bin.

    ``R = C_l^(-1/2)``, ``R C_hat R = U diag(lambda) U^T``,
    ``X = C_f^(1/2) U diag(g(lambda)) U^T C_f^(1/2)``.
    """
    r = _eigh_inv_sqrtm(c_l_b)
    m = r @ c_l_hat_b @ r
    m_sym = 0.5 * (m + jnp.swapaxes(m, -1, -2))
    d, u = jnp.linalg.eigh(m_sym)
    g_d = _safe_g(d)
    udu = (u * g_d[..., None, :]) @ jnp.swapaxes(u, -1, -2)
    return c_fl_12_b @ udu @ c_fl_12_b


def _hl_xg_vector(
    c_fl_12: jax.Array,
    layout: SpectrumLayout,
    c_l_hat: jax.Array,
    c_l: jax.Array,
) -> jax.Array:
    """Flat residual ``X_g`` ``(n_data,)``, spectrum slowest and bin fastest.

    ``c_l_hat``, ``c_l`` and ``c_fl_12`` are ``(n_field, n_field, n_bins)``.
    """
    c_l_t = jnp.moveaxis(c_l, 2, 0)
    c_l_hat_t = jnp.moveaxis(c_l_hat, 2, 0)
    c_fl_12_t = jnp.moveaxis(c_fl_12, 2, 0)
    x_per_bin = jax.vmap(_per_bin_xg)(c_l_t, c_l_hat_t, c_fl_12_t)  # (n_bins, M, M)
    x_mats = jnp.moveaxis(x_per_bin, 0, -1)  # (M, M, n_bins)
    return matrices_to_spectra(x_mats, layout)


def hamimeche_lewis_likelihood(
    m_f_inv: jax.Array,
    c_fl_12: jax.Array,
    layout: SpectrumLayout,
    c_l_hat: jax.Array,
    c_l: jax.Array,
) -> jax.Array:
    """Scalar log-likelihood ``-1/2 X_g^T M_f^-1 X_g``.

    ``m_f_inv`` is the dense ``(n_data, n_data)`` inverse of the fiducial bandpower covariance,
    ordered as ``SignalModel.data_vector``. ``c_fl_12`` is the per-bin matrix square root of the
    fiducial signal + noise; ``c_l_hat`` and ``c_l`` are the data and model signal + noise matrices.
    All three are ``(n_field, n_field, n_bins)``. Does not check that ``c_l`` is positive definite;
    :meth:`HLLikelihood.log_prob` does.
    """
    x_g = _hl_xg_vector(c_fl_12, layout, c_l_hat, c_l)
    return -0.5 * x_g @ m_f_inv @ x_g


def _dense_cov_inv(cov: jax.Array) -> jax.Array:
    """Dense inverse computed on the host and symmetrized.

    BLAS ``inv`` leaves an asymmetry of order 1e-7 that differs between platforms.
    """
    inv_np = np.linalg.inv(np.asarray(cov))
    return jnp.asarray(0.5 * (inv_np + inv_np.T))


class HLLikelihood(eqx.Module):
    """Hamimeche-Lewis :class:`~augr.likelihood.protocols.Likelihood` over augr bandpowers.

    Build it with :meth:`from_forecast` or :meth:`from_external`. The noise stays at its fiducial
    value and is added to the model signal on each call. The data are the fiducial signal + noise
    (Asimov), so ``log_prob`` peaks at 0 at the fiducial parameters.
    """

    m_f_inv: jax.Array  # (n_data, n_data)
    c_fl_12: jax.Array  # (n_field, n_field, n_bins)
    data_matrices: jax.Array  # (n_field, n_field, n_bins) fiducial S + N
    noise_matrices: jax.Array  # (n_field, n_field, n_bins) fiducial N (added to model)
    layout: SpectrumLayout = eqx.field(static=True)

    def _model_matrices(self, prediction: BinnedSpectra) -> jax.Array:
        return prediction.as_bin_matrices() + self.noise_matrices

    def residual_vector(self, prediction: BinnedSpectra) -> jax.Array:
        """Flat residual ``X_g`` ``(n_data,)``; 0 at the fiducial."""
        return _hl_xg_vector(
            self.c_fl_12, self.layout, self.data_matrices, self._model_matrices(prediction)
        )

    def log_prob(self, prediction: BinnedSpectra) -> jax.Array:
        """``-1/2 X_g^T M_f^-1 X_g``, or ``-inf`` if any model matrix is not positive definite.

        :func:`_safe_g` stays finite there, which would leave a plateau that traps a sampler.
        """
        x_g = self.residual_vector(prediction)
        c_l = jnp.moveaxis(self._model_matrices(prediction), 2, 0)
        defined = jnp.all(jnp.linalg.eigvalsh(jax.lax.stop_gradient(c_l)) > 0.0)
        return jnp.where(defined, -0.5 * x_g @ self.m_f_inv @ x_g, -jnp.inf)

    @classmethod
    def from_forecast(
        cls,
        signal_model,
        instrument,
        fiducial_params: jax.Array,
    ) -> HLLikelihood:
        """Build from the analytic Knox covariance at ``fiducial_params``.

        ``fiducial_params`` is the flat vector in ``signal_model.parameter_names`` order.
        """
        from augr.covariance import (
            _build_M,
            _build_M_signal,
            bandpower_covariance_full,
        )

        fid = jnp.asarray(fiducial_params)
        m_signal = _build_M_signal(signal_model, fid)  # (M, M, n_bins) S
        m_full = _build_M(signal_model, instrument, fid)  # (M, M, n_bins) S + N
        noise = m_full - m_signal
        c_fl_12 = jnp.moveaxis(_eigh_sqrtm(jnp.moveaxis(m_full, 2, 0)), 0, 2)
        m_f_inv = _dense_cov_inv(bandpower_covariance_full(signal_model, instrument, fid))
        layout = SpectrumLayout.from_freq_pairs(signal_model.freq_pairs, signal_model.n_bins)
        return cls(
            m_f_inv=m_f_inv,
            c_fl_12=c_fl_12,
            data_matrices=m_full,
            noise_matrices=noise,
            layout=layout,
        )

    @classmethod
    def from_external(
        cls,
        signal_model,
        fiducial_params: jax.Array,
        total_bandpower: jax.Array,
        covariance: jax.Array,
    ) -> HLLikelihood:
        """Build from Monte-Carlo bandpowers and their covariance.

        ``total_bandpower`` is the flat ``(n_data,)`` fiducial bandpower in
        ``signal_model.freq_pairs`` order and must be the total, signal + noise + residual, with no
        noise bias subtracted (as in ``augr.spectrum_stages.CutskyMC.mean_bandpower``). The noise
        floor is ``N_b = total_bandpower - data_vector(fid)``, so the likelihood peaks at the
        fiducial. ``covariance`` is the matching ``(n_data, n_data)`` bandpower covariance.
        """
        fid = jnp.asarray(fiducial_params)
        total = jnp.asarray(total_bandpower)
        layout = SpectrumLayout.from_freq_pairs(signal_model.freq_pairs, signal_model.n_bins)
        noise_vec = total - signal_model.data_vector(fid)
        data_matrices = spectra_to_matrices(total, layout)
        noise_matrices = spectra_to_matrices(noise_vec, layout)
        c_fl_12 = jnp.moveaxis(_eigh_sqrtm(jnp.moveaxis(data_matrices, 2, 0)), 0, 2)
        m_f_inv = _dense_cov_inv(jnp.asarray(covariance))
        return cls(
            m_f_inv=m_f_inv,
            c_fl_12=c_fl_12,
            data_matrices=data_matrices,
            noise_matrices=noise_matrices,
            layout=layout,
        )
