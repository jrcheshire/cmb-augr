"""Test of the bandpower distribution, and a likelihood calibrated to the ensemble.

The Hamimeche-Lewis likelihood assumes each bandpower is a scaled chi^2. Mask coupling and E->B
leakage after component separation can break that. :func:`bandpower_ks` tests a Monte-Carlo
ensemble against the Gaussian and scaled-chi^2 forms and recommends a likelihood.
:class:`MCCalibratedLikelihood` is an offset-lognormal (Bond, Jaffe & Knox 2000) matched to the
ensemble mean and covariance, for use when both forms are rejected.

Both take total debiased bandpowers, signal + noise + residual, with no noise bias subtracted
(see :func:`augr.masking.debias_bandpower`).
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from augr.likelihood.hl import _dense_cov_inv
from augr.likelihood.ordering import SpectrumLayout
from augr.likelihood.protocols import BinnedSpectra

# Keeps log_prob and its gradient finite where the model total is not positive.
_LOG_FLOOR = 1e-30

# chi^2 counts as clearly better when its summed KS statistic is below this fraction of the
# Gaussian's. At high mode count the two forms coincide and the ratio scatters about 1 (measured
# 0.89-1.26 on Gaussian ensembles, 0.48 on a chi^2 ensemble).
_HL_BETTER_MARGIN = 0.7


def bandpower_ks(ensemble, mean, cov, *, alpha: float = 0.05, n_bump_bins: int = 3) -> dict:
    """Kolmogorov-Smirnov test of each bandpower against a Gaussian and a scaled chi^2.

    The references are ``N(mean_b, var_b)`` and ``(mean_b / nu_b) chi^2_{nu_b}`` with
    ``nu_b = 2 mean_b^2 / var_b``. Both use the ensemble's own moments, so p-values are approximate.

    Parameters
    ----------
    ensemble
        ``(n_sims, n_bins)`` debiased bandpowers (``CutskyMC.debiased_bandpowers``).
    mean
        ``(n_bins,)`` ensemble-mean total bandpower (``CutskyMC.mean_bandpower``).
    cov
        ``(n_bins, n_bins)`` bandpower covariance; only the diagonal is used.
    alpha
        Rejection level for the low-ell verdict, Bonferroni-corrected to ``alpha / n_bump_bins``.
    n_bump_bins
        Number of lowest-ell bins (the reionization bump) that decide the verdict.

    Returns
    -------
    dict with per-bin arrays ``ks_gauss``, ``p_gauss``, ``ks_chi2``, ``p_chi2``, ``nu_eff`` and
    ``hl_preferred`` (chi^2 KS below Gaussian KS), summaries over the low-ell bins, and
    ``recommend``:

    * ``"gaussian"``: the Gaussian is not rejected, or chi^2 is not clearly better.
    * ``"hl"``: the Gaussian is rejected, and chi^2 is clearly better and not rejected.
    * ``"mc_calibrated"``: chi^2 is clearly better, but both are rejected.
    """
    from scipy import stats

    ens = np.asarray(ensemble)
    m = np.asarray(mean, dtype=float)
    var = np.diag(np.asarray(cov, dtype=float))
    n_bins = ens.shape[1]
    if m.shape[0] != n_bins or var.shape[0] != n_bins:
        raise ValueError(
            f"shape mismatch: ensemble has {n_bins} bins, mean has {m.shape[0]}, "
            f"cov diag has {var.shape[0]}."
        )

    ks_gauss = np.full(n_bins, np.nan)
    p_gauss = np.full(n_bins, np.nan)
    ks_chi2 = np.full(n_bins, np.nan)
    p_chi2 = np.full(n_bins, np.nan)
    nu_eff = np.full(n_bins, np.nan)

    for b in range(n_bins):
        sd = np.sqrt(var[b]) if var[b] > 0 else np.nan
        if np.isfinite(sd) and sd > 0:
            ks_gauss[b], p_gauss[b] = stats.kstest(ens[:, b], "norm", args=(m[b], sd))
        # No loc offset: the bandpowers are totals, noise included.
        if var[b] > 0 and m[b] > 0:
            nu_b = 2.0 * m[b] ** 2 / var[b]
            nu_eff[b] = nu_b
            ks_chi2[b], p_chi2[b] = stats.kstest(ens[:, b], "chi2", args=(nu_b, 0.0, m[b] / nu_b))

    hl_preferred = ks_chi2 < ks_gauss
    n_bump = min(n_bump_bins, n_bins)
    bump = slice(0, n_bump)
    alpha_bump = alpha / max(n_bump, 1)
    gauss_rejected_bump = bool(np.nanmin(p_gauss[bump]) < alpha_bump)
    chi2_rejected_bump = bool(np.nanmin(p_chi2[bump]) < alpha_bump)
    sum_ks_gauss = float(np.nansum(ks_gauss[bump]))
    sum_ks_chi2 = float(np.nansum(ks_chi2[bump]))
    hl_better_bump = sum_ks_chi2 < _HL_BETTER_MARGIN * sum_ks_gauss

    if not (gauss_rejected_bump and hl_better_bump):
        recommend = "gaussian"
    elif chi2_rejected_bump:
        recommend = "mc_calibrated"
    else:
        recommend = "hl"

    return {
        "ks_gauss": ks_gauss,
        "p_gauss": p_gauss,
        "ks_chi2": ks_chi2,
        "p_chi2": p_chi2,
        "nu_eff": nu_eff,
        "hl_preferred": hl_preferred,
        "hl_preferred_fraction": float(np.mean(hl_preferred)),
        "gauss_rejected_bump": gauss_rejected_bump,
        "chi2_rejected_bump": chi2_rejected_bump,
        "hl_better_bump": hl_better_bump,
        "sum_ks_gauss_bump": sum_ks_gauss,
        "sum_ks_chi2_bump": sum_ks_chi2,
        "n_bump_bins": int(n_bump),
        "alpha": float(alpha),
        "recommend": recommend,
    }


class MCCalibratedLikelihood(eqx.Module):
    """Offset-lognormal likelihood matched to the ensemble, for a single cleaned field.

    Gaussian in ``z_b = ln(mean_b) - ln(data_vector(theta)_b + N_b)`` with the log-space covariance
    ``Sigma_z = diag(1/mean) Sigma diag(1/mean)``. The noise floor ``N_b`` is held fixed, so the
    likelihood peaks at the fiducial. Requires ``n_field == 1``: the log of a cross-spectrum is
    undefined where it is negative.
    """

    mean: jax.Array  # (n_bins,) total fiducial bandpower
    noise: jax.Array  # (n_bins,) fiducial noise floor N_b, added to the model
    cov_z_inv: jax.Array  # (n_bins, n_bins) inverse log-space covariance
    log_mean: jax.Array  # (n_bins,) ln(mean)
    layout: SpectrumLayout = eqx.field(static=True)

    def residual_vector(self, prediction: BinnedSpectra) -> jax.Array:
        """``z_b``, shape ``(n_bins,)``; 0 at the fiducial."""
        model_total = prediction.as_vector() + self.noise
        model_total = jnp.maximum(model_total, _LOG_FLOOR)
        return self.log_mean - jnp.log(model_total)

    def log_prob(self, prediction: BinnedSpectra) -> jax.Array:
        """Scalar log-likelihood, up to a constant."""
        z = self.residual_vector(prediction)
        return -0.5 * z @ self.cov_z_inv @ z

    @classmethod
    def from_external(
        cls,
        signal_model,
        fiducial_params: jax.Array,
        total_bandpower: jax.Array,
        covariance: jax.Array,
    ) -> MCCalibratedLikelihood:
        """Build from ``CutskyMC.mean_bandpower`` and ``CutskyMC.covariance``.

        ``total_bandpower`` is the total (signal + noise + residual) fiducial bandpower
        ``(n_bins,)``, and ``N_b = total_bandpower - data_vector(fid)``. Raises ``ValueError``
        unless ``n_field == 1``.
        """
        fid = jnp.asarray(fiducial_params)
        total = jnp.asarray(total_bandpower)
        layout = SpectrumLayout.from_freq_pairs(signal_model.freq_pairs, signal_model.n_bins)
        if layout.n_field != 1:
            raise ValueError(
                "MCCalibratedLikelihood supports single-field (n_field=1) cleaned maps "
                f"only; got n_field={layout.n_field}."
            )
        noise = total - signal_model.data_vector(fid)
        cov = jnp.asarray(covariance)
        inv_mean = 1.0 / total
        cov_z = cov * inv_mean[:, None] * inv_mean[None, :]
        cov_z_inv = _dense_cov_inv(cov_z)
        return cls(
            mean=total,
            noise=noise,
            cov_z_inv=cov_z_inv,
            log_mean=jnp.log(total),
            layout=layout,
        )
