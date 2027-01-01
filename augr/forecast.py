"""forecast.py — σ(r) and foreground bias Δr from the spectra of one cleaned map.

Takes the beam-free post-separation noise ``N_ℓ^{BB}`` and residual-foreground
template of a cleaned map, as plain arrays from any component-separation
pipeline, and runs three Fisher forecasts (residual not modeled; template
amplitude ``A_res`` free; ``A_res`` with a Gaussian prior) plus the bias on r
from the unmodeled residual. Needs no ``[compsep]`` dependencies.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import jax.numpy as jnp
import numpy as np

from .config import DEFAULT_PRIORS_POST_COMPSEP, cleaned_map_instrument
from .fisher import FisherForecast
from .foregrounds import NullForegroundModel, ResidualTemplateForegroundModel
from .signal import SignalModel
from .spectra import CMBSpectra


@dataclass(frozen=True)
class ForecastResult:
    """σ(r) variants and the foreground-residual bias Δr for one cleaned map.

    ``sigma_r_baseline`` does not model the residual; ``sigma_r_flat`` and
    ``sigma_r_gauss`` marginalize over its template amplitude ``A_res`` with a
    flat or Gaussian prior (width ``a_res_prior``). ``delta_r`` is the linear
    bias on the baseline fit from the unmodeled residual. ``cond_r_Ares`` is the
    condition number of the marginalized (r, A_res) covariance, flat prior
    (``inf`` if F is singular, e.g. for a zero template). ``transfer_mean`` is
    the band-averaged signal-loss transfer (1 if none was given).
    """

    sigma_r_baseline: float
    sigma_r_flat: float
    sigma_r_gauss: float
    sigma_A_res_flat: float
    sigma_A_res_gauss: float
    delta_r: float
    transfer_mean: float
    cond_r_Ares: float
    a_res_prior: float
    r_fid: float

    def as_dict(self) -> dict:
        """The result as a plain dict."""
        return asdict(self)


def forecast_from_spectra(
    *,
    nl_ells=None,
    nl_post=None,
    template_ells,
    template_cl,
    f_sky: float,
    transfer=None,
    r_fid: float = 0.0,
    ell_min: int = 2,
    ell_max: int = 180,
    delta_ell: int = 5,
    ell_per_bin_below: int = 30,
    a_res_prior: float | None = None,
    apply_transfer: bool = False,
    delensed_bb=None,
    delensed_bb_ells=None,
    external_covariance=None,
    bandpower_window=None,
    bandpower_window_ells=None,
) -> ForecastResult:
    """σ(r) variants and Δr from cleaned-map noise and residual-template spectra.

    All spectra are C_ℓ^{BB} in μK², beam-deconvolved. Free parameters are r,
    ``A_lens`` (unless ``delensed_bb`` is given; no prior) and, in the template
    variants, ``A_res``. Spectra given on a coarse ℓ grid are interpolated
    linearly; un-bin bandpowers first with
    :func:`augr.bandpower_windows.unbin_bandpower_template`.

    Parameters
    ----------
    nl_ells, nl_post
        Multipoles and post-separation noise. Required unless
        ``external_covariance`` is given, in which case they are ignored.
    template_ells, template_cl
        Multipoles and residual-foreground spectrum (``A_res = 1``). May use a
        different grid from the noise.
    f_sky
        Observed sky fraction (Knox mode count).
    transfer
        Optional signal-loss transfer on the ``nl_ells`` grid. Its mean over
        ``[ell_min, ell_max]`` is reported and, with ``apply_transfer``, divided
        out of ``nl_post`` and ``template_cl``.
    a_res_prior
        1σ Gaussian prior on ``A_res``; default
        ``DEFAULT_PRIORS_POST_COMPSEP["A_res"]``.
    delensed_bb, delensed_bb_ells
        Optional residual lensing ``C_ℓ^{BB}`` replacing the ``A_lens`` term;
        must span ``[ell_min, ell_max]``.
    external_covariance
        Optional ``(n_bins, n_bins)`` bandpower covariance, e.g. Monte Carlo
        from :func:`augr.spectrum_stages.mc_cutsky_bandpowers`. Replaces the
        Knox covariance in all variants. It must describe debiased bandpowers,
        which already include the transfer, so ``transfer`` and
        ``apply_transfer`` are ignored.
    bandpower_window, bandpower_window_ells
        Optional ``(n_bins, n_ells)`` window and its multipoles, spanning
        ``[ell_min, ell_max]``, e.g. :attr:`augr.pseudo_cl.MasterBB.window` or
        one from :func:`augr.bandpower_windows.load_bandpower_window`.
        Replaces ``delta_ell`` and ``ell_per_bin_below``.
    """
    if a_res_prior is None:
        a_res_prior = DEFAULT_PRIORS_POST_COMPSEP["A_res"]
    if (delensed_bb is None) != (delensed_bb_ells is None):
        raise ValueError("delensed_bb and delensed_bb_ells must be supplied together.")
    if (bandpower_window is None) != (bandpower_window_ells is None):
        raise ValueError(
            "bandpower_window and bandpower_window_ells must be supplied together."
        )
    use_external_cov = external_covariance is not None
    if not use_external_cov and nl_post is None:
        raise ValueError(
            "forecast_from_spectra needs nl_post (the post-separation noise spectrum) "
            "for the analytic-Knox path, or an external_covariance for the cut-sky "
            "Monte-Carlo path."
        )

    tcl = np.asarray(template_cl)
    if use_external_cov:
        # The MC covariance already includes the transfer.
        transfer_mean = 1.0
    else:
        nl_ells_arr = np.asarray(nl_ells)
        nl = np.asarray(nl_post)
        if transfer is None:
            transfer_mean = 1.0
        else:
            band = (nl_ells_arr >= ell_min) & (nl_ells_arr <= ell_max)
            transfer_mean = float(np.mean(np.asarray(transfer)[band]))
        if apply_transfer and transfer_mean > 0:
            nl = nl / transfer_mean
            tcl = tcl / transfer_mean

    inst = cleaned_map_instrument(f_sky=f_sky)
    cmb = CMBSpectra()

    def _signal(with_template):
        # Without the template, the residual shows up as the bias Δr.
        if with_template:
            fg_model = ResidualTemplateForegroundModel(
                jnp.asarray(tcl), jnp.asarray(template_ells, dtype=float))
        else:
            fg_model = NullForegroundModel()
        kw = dict(
            instrument=inst,
            foreground_model=fg_model,
            cmb_spectra=cmb,
            ell_min=ell_min,
            ell_max=ell_max,
            delta_ell=delta_ell,
            ell_per_bin_below=ell_per_bin_below,
        )
        if delensed_bb is not None:
            kw["delensed_bb"] = jnp.asarray(delensed_bb)
            kw["delensed_bb_ells"] = jnp.asarray(delensed_bb_ells, dtype=float)
        if bandpower_window is not None:
            kw["bandpower_window"] = jnp.asarray(bandpower_window)
            kw["bandpower_window_ells"] = jnp.asarray(bandpower_window_ells, dtype=float)
        return SignalModel(**kw)

    baseline = _signal(with_template=False)
    if use_external_cov:
        cov_kw = {"external_covariance": jnp.asarray(external_covariance)}
    else:
        nl_interp = jnp.interp(
            baseline.ells, jnp.asarray(nl_ells_arr, dtype=float), jnp.asarray(nl)
        )
        cov_kw = {"external_noise_bb": nl_interp[None, :]}

    fid_base = {"r": r_fid, "A_lens": 1.0}
    fisher_baseline = FisherForecast(
        baseline, inst, fid_base, priors={}, fixed_params=[], **cov_kw
    )
    fisher_baseline.compute()

    signal = _signal(with_template=True)
    fid = {**fid_base, "A_res": 1.0}
    fisher_flat = FisherForecast(signal, inst, fid, priors={}, fixed_params=[], **cov_kw)
    fisher_flat.compute()
    fisher_gauss = FisherForecast(
        signal,
        inst,
        fid,
        priors={"A_res": a_res_prior},
        fixed_params=[],
        **cov_kw,
    )
    fisher_gauss.compute()

    # Bias on the baseline fit when the truth contains the residual at A_res = 1.
    delta = fisher_baseline.bias_from_truth_model(signal, fid)

    # A zero template leaves A_res unconstrained and F singular.
    F = np.asarray(fisher_flat.fisher_matrix)
    names = fisher_flat.free_parameter_names
    ix = np.array([names.index("r"), names.index("A_res")])
    try:
        cond = float(np.linalg.cond(np.linalg.inv(F)[np.ix_(ix, ix)]))
    except np.linalg.LinAlgError:
        cond = float("inf")

    return ForecastResult(
        sigma_r_baseline=fisher_baseline.sigma("r"),
        sigma_r_flat=fisher_flat.sigma("r"),
        sigma_r_gauss=fisher_gauss.sigma("r"),
        sigma_A_res_flat=fisher_flat.sigma("A_res"),
        sigma_A_res_gauss=fisher_gauss.sigma("A_res"),
        delta_r=delta["r"],
        transfer_mean=transfer_mean,
        cond_r_Ares=cond,
        a_res_prior=a_res_prior,
        r_fid=r_fid,
    )
