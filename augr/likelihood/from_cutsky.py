"""sigma(r) from the cut-sky Monte-Carlo bandpowers with a non-Gaussian likelihood.

Connects the output of :func:`augr.spectrum_stages.mc_cutsky_bandpowers` to
:mod:`augr.likelihood`. :func:`posterior_from_cutsky_mc` builds the log-posterior for one design;
:func:`hl_forecast_from_cutsky_mc` runs the full forecast (Fisher, NUTS and profile widths).

``CutskyMC.mean_bandpower`` is the total debiased bandpower, signal + noise + residual, because
:func:`augr.masking.debias_bandpower` subtracts no noise bias. The noise floor is therefore
``N_b = mean_bandpower - data_vector(fid)``, and every likelihood peaks at the fiducial.

The covariance depends on the design but not on the cosmological parameters, so one map-based
forward per design is enough; ``data_vector(theta)`` carries the parameter dependence.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from augr.config import cleaned_map_instrument
from augr.fisher import FisherForecast
from augr.foregrounds import ResidualTemplateForegroundModel
from augr.likelihood.gaussian import GaussianLikelihood
from augr.likelihood.hl import HLLikelihood
from augr.likelihood.mc_calibrated import MCCalibratedLikelihood, bandpower_ks
from augr.likelihood.nuts import (
    constrain,
    converged,
    diagnostics_summary,
    marginal_sigma,
    run_nuts_chains,
)
from augr.likelihood.posterior import Posterior, make_log_posterior
from augr.likelihood.prior import (
    DEFAULT_POSITIVE_PARAMS,
    GaussianPrior,
    PositivityTransform,
)
from augr.likelihood.protocols import SignalSpectrumModel
from augr.signal import SignalModel, flatten_params
from augr.spectra import CMBSpectra

# The HL log-prob is -inf where the model matrix is not positive definite. Bounding the
# amplitudes keeps that boundary out of the sampled region. r stays unbounded, because a bound
# would change its width and break the comparison with the symmetric Fisher sigma(r). The boundary
# can then lie ~1 sigma below the mode in r, so chain starts are redrawn until log_prob is finite.
_DEFAULT_POSITIVE: frozenset[str] = DEFAULT_POSITIVE_PARAMS


def build_cutsky_signal_model(
    template_ells,
    template_cl,
    f_sky: float,
    *,
    ell_min: int = 2,
    ell_max: int = 180,
    delta_ell: int = 5,
    ell_per_bin_below: int = 30,
    delensed_bb=None,
    delensed_bb_ells=None,
):
    """Build ``(signal_model, instrument)`` for one cleaned map with a residual template.

    Uses the same template, binning and Jacobian as the ``A_res`` variant of
    :func:`augr.forecast.forecast_from_spectra`, so the widths are directly comparable.

    ``template_cl`` is the residual ``C_ell^BB`` [uK^2] on ``template_ells``. ``delensed_bb`` [uK^2]
    on ``delensed_bb_ells`` replaces the lensing B spectrum (and drops ``A_lens``); ``None`` keeps
    the full lensing B with ``A_lens = 1``. If the simulations are delensed (``delens=`` in
    :func:`augr.eig.design_objective`), pass the matching
    :attr:`augr.optimize.DelensCoupling.cl_bb_res0` and its ``ls``, or the fit is biased against its
    own data.
    """
    inst = cleaned_map_instrument(f_sky=f_sky)
    kw = dict(
        instrument=inst,
        foreground_model=ResidualTemplateForegroundModel(
            jnp.asarray(template_cl),
            jnp.asarray(template_ells, dtype=float),
        ),
        cmb_spectra=CMBSpectra(),
        ell_min=ell_min,
        ell_max=ell_max,
        delta_ell=delta_ell,
        ell_per_bin_below=ell_per_bin_below,
    )
    if delensed_bb is not None:
        kw["delensed_bb"] = jnp.asarray(delensed_bb)
        kw["delensed_bb_ells"] = jnp.asarray(delensed_bb_ells, dtype=float)
    return SignalModel(**kw), inst


def build_likelihood(kind: str, signal_model, fiducial_vec, mc):
    """Build the ``kind`` likelihood, one of ``"gaussian"``, ``"hl"``, ``"mc_calibrated"``.

    ``mc`` is a :class:`augr.spectrum_stages.CutskyMC` or any object with ``covariance``
    ``(n_data, n_data)`` and ``mean_bandpower`` ``(n_data,)``. All three peak at the fiducial.
    """
    if kind == "gaussian":
        return GaussianLikelihood.from_external(signal_model, fiducial_vec, mc.covariance)
    if kind == "hl":
        return HLLikelihood.from_external(
            signal_model, fiducial_vec, mc.mean_bandpower, mc.covariance
        )
    if kind == "mc_calibrated":
        return MCCalibratedLikelihood.from_external(
            signal_model, fiducial_vec, mc.mean_bandpower, mc.covariance
        )
    raise ValueError(f"unknown likelihood kind {kind!r}; expected gaussian / hl / mc_calibrated.")


def posterior_from_cutsky_mc(
    mc,
    signal_model,
    fiducial: dict[str, float],
    *,
    likelihood_kind: str = "hl",
    priors: dict[str, float] | None = None,
    fixed: tuple[str, ...] | list[str] = (),
    positive_params: frozenset[str] = _DEFAULT_POSITIVE,
) -> tuple[Posterior, PositivityTransform, list[str], object]:
    """Assemble the log-posterior over the free parameters for one cut-sky MC ensemble.

    ``priors`` maps parameter names to 1-sigma Gaussian widths (flat where absent), ``fixed`` lists
    the parameters held at ``fiducial``, and ``positive_params`` are sampled through a softplus.
    Returns ``(posterior, transform, free_names, likelihood)``.
    """
    fid_vec = flatten_params(fiducial, signal_model.parameter_names)
    likelihood = build_likelihood(likelihood_kind, signal_model, fid_vec, mc)
    model = SignalSpectrumModel(signal_model)
    free_names = [n for n in signal_model.parameter_names if n not in set(fixed)]
    prior = GaussianPrior.from_priors(free_names, fiducial, priors or {})
    transform = PositivityTransform.from_names(free_names, positive_params=positive_params)
    post = make_log_posterior(
        model, likelihood, prior, transform, fiducial=fiducial, fixed=tuple(fixed)
    )
    return post, transform, free_names, likelihood


def _fisher_cov(signal_model, instrument, fiducial, mc, priors, fixed):
    """``(covariance, FisherForecast)`` of the free parameters on the MC bandpower covariance.

    Eigenvalues are floored at 1e-12 of the largest, so an unconstrained direction (``A_res`` with a
    zero template) gets a wide, finite variance. The result only seeds the sampler starts and sets
    the profile grid width.
    """
    ff = FisherForecast(
        signal_model,
        instrument,
        fiducial,
        priors=priors or {},
        fixed_params=list(fixed),
        external_covariance=jnp.asarray(mc.covariance),
    )
    fisher = np.asarray(ff.compute())
    w, vecs = np.linalg.eigh(0.5 * (fisher + fisher.T))
    w_floored = np.maximum(w, 1e-12 * np.max(w))
    cov = (vecs / w_floored) @ vecs.T
    return jnp.asarray(0.5 * (cov + cov.T)), ff


@dataclass(frozen=True)
class _Sampled:
    sigma_r: float
    diagnostics: dict
    converged: bool
    mle_x: jax.Array


def _sample_posterior(
    post,
    transform,
    fisher_cov,
    *,
    key,
    n_chains: int,
    num_warmup: int,
    num_samples: int,
    target_acceptance_rate: float,
    n_starts_mle: int,
    mle_scale: float,
) -> _Sampled:
    """Multistart MLE, then NUTS chains dithered around the mode, then sigma(r)."""
    from augr.likelihood.mle import make_dithered_starts, run_mle_search
    from augr.likelihood.nuts import draw_fisher_inits

    x_fid = post.fiducial_full[post.free_idx]
    k_mle, k_init, k_run = jax.random.split(key, 3)

    # Start off the fiducial, where the multi-field HL gradient is NaN.
    inits_mle = draw_fisher_inits(
        x_fid, fisher_cov, transform, k_mle, n_starts_mle, scale=mle_scale
    )
    dither = jnp.sqrt(jnp.diag(fisher_cov))
    mle = run_mle_search(post.log_prob, inits_mle, scale=dither)

    inits = make_dithered_starts(mle.best.x, dither, n_chains, k_init, log_prob=post.log_prob)
    positions, info = run_nuts_chains(
        post.log_prob,
        inits,
        k_run,
        num_warmup=num_warmup,
        num_samples=num_samples,
        target_acceptance_rate=target_acceptance_rate,
    )
    constrained = constrain(positions, transform)
    diag = diagnostics_summary(positions, info, post.free_names)
    return _Sampled(
        sigma_r=marginal_sigma(constrained, post.free_names, "r"),
        diagnostics=diag,
        converged=converged(diag),
        mle_x=mle.best.x,
    )


@dataclass(frozen=True)
class CutskyHLForecast:
    """sigma(r) estimates from one cut-sky MC ensemble.

    ``sigma_r_gauss_fisher`` is the Gaussian Fisher width on the MC covariance, and
    ``sigma_r_gauss_nuts``, from sampling the same likelihood, should reproduce it.
    ``sigma_r_hl_nuts`` and ``sigma_r_hl_profile`` (NaN if not run) are the Hamimeche-Lewis widths
    from sampling and from the profile likelihood; ``hl_widening`` is ``sigma_r_hl_nuts /
    sigma_r_gauss_fisher``. ``sigma_r_mc_calibrated_nuts`` is the offset-lognormal width, if it was
    run. Do not quote a sampled width whose ``converged_*`` flag is False. ``diagnostics_*`` come
    from :func:`augr.likelihood.nuts.diagnostics_summary` and ``ks`` from
    :func:`augr.likelihood.mc_calibrated.bandpower_ks`.
    """

    sigma_r_gauss_fisher: float
    sigma_r_gauss_nuts: float
    sigma_r_hl_nuts: float
    sigma_r_hl_profile: float
    hl_widening: float
    converged_gauss: bool
    converged_hl: bool
    diagnostics_gauss: dict
    diagnostics_hl: dict
    ks: dict
    r_fid: float
    free_names: tuple[str, ...]
    sigma_r_mc_calibrated_nuts: float | None = None


def hl_forecast_from_cutsky_mc(
    mc,
    *,
    template_ells,
    template_cl,
    f_sky: float,
    r_fid: float = 0.0,
    ell_min: int = 2,
    ell_max: int = 180,
    delta_ell: int = 5,
    ell_per_bin_below: int = 30,
    priors: dict[str, float] | None = None,
    fixed: tuple[str, ...] | list[str] = (),
    positive_params: frozenset[str] = _DEFAULT_POSITIVE,
    delensed_bb=None,
    delensed_bb_ells=None,
    n_chains: int = 4,
    num_warmup: int = 800,
    num_samples: int = 1500,
    target_acceptance_rate: float = 0.99,
    n_starts_mle: int = 8,
    mle_scale: float = 0.5,
    profile: bool = True,
    profile_n_grid: int = 15,
    run_mc_calibrated: bool = False,
    seed: int = 0,
) -> CutskyHLForecast:
    """Forecast sigma(r) from a cut-sky MC ensemble with the Hamimeche-Lewis likelihood.

    Returns a :class:`CutskyHLForecast` with the Gaussian Fisher width, the widths from sampling the
    Gaussian and Hamimeche-Lewis likelihoods, and the Hamimeche-Lewis profile width
    (``profile=True``). ``run_mc_calibrated=True`` also samples the offset-lognormal likelihood.

    ``template_ells``, ``template_cl``, ``delensed_bb`` and the binning arguments go to
    :func:`build_cutsky_signal_model`, and must match the binning of ``mc``. ``priors`` and
    ``fixed`` follow :class:`augr.fisher.FisherForecast`. The fiducial has ``r = r_fid`` and
    ``A_lens = A_res = 1``. Requires the ``[sampling]`` extra.
    """
    signal_model, instrument = build_cutsky_signal_model(
        template_ells,
        template_cl,
        f_sky,
        ell_min=ell_min,
        ell_max=ell_max,
        delta_ell=delta_ell,
        ell_per_bin_below=ell_per_bin_below,
        delensed_bb=delensed_bb,
        delensed_bb_ells=delensed_bb_ells,
    )
    fiducial = {"r": r_fid, "A_lens": 1.0, "A_res": 1.0}

    fisher_cov, ff_gauss = _fisher_cov(signal_model, instrument, fiducial, mc, priors, fixed)
    sigma_r_gauss_fisher = float(ff_gauss.sigma("r"))

    key = jax.random.PRNGKey(seed)
    k_gauss, k_hl, k_mcc = jax.random.split(key, 3)

    def _run(kind, k):
        post, transform, free_names, _lik = posterior_from_cutsky_mc(
            mc,
            signal_model,
            fiducial,
            likelihood_kind=kind,
            priors=priors,
            fixed=fixed,
            positive_params=positive_params,
        )
        sampled = _sample_posterior(
            post,
            transform,
            fisher_cov,
            key=k,
            n_chains=n_chains,
            num_warmup=num_warmup,
            num_samples=num_samples,
            target_acceptance_rate=target_acceptance_rate,
            n_starts_mle=n_starts_mle,
            mle_scale=mle_scale,
        )
        return post, transform, free_names, sampled

    _post_g, _t_g, free_names, sampled_g = _run("gaussian", k_gauss)
    post_h, transform_h, _free_h, sampled_h = _run("hl", k_hl)

    sigma_r_hl_profile = float("nan")
    if profile:
        from augr.likelihood.profile import compute_profile_sigma

        fisher_sigma = jnp.sqrt(jnp.diag(fisher_cov))
        sigma_r_hl_profile = float(
            compute_profile_sigma(
                post_h.log_prob,
                free_names,
                "r",
                sampled_h.mle_x,
                fisher_sigma,
                transform_h,
                n_grid=profile_n_grid,
                key=jax.random.PRNGKey(seed + 1),
            )
        )

    sigma_r_mcc = None
    if run_mc_calibrated:
        _post_m, _t_m, _f_m, sampled_m = _run("mc_calibrated", k_mcc)
        sigma_r_mcc = float(sampled_m.sigma_r)

    ks = bandpower_ks(mc.debiased_bandpowers, mc.mean_bandpower, mc.covariance)

    return CutskyHLForecast(
        sigma_r_gauss_fisher=sigma_r_gauss_fisher,
        sigma_r_gauss_nuts=float(sampled_g.sigma_r),
        sigma_r_hl_nuts=float(sampled_h.sigma_r),
        sigma_r_hl_profile=sigma_r_hl_profile,
        hl_widening=float(sampled_h.sigma_r) / sigma_r_gauss_fisher,
        converged_gauss=bool(sampled_g.converged),
        converged_hl=bool(sampled_h.converged),
        diagnostics_gauss=sampled_g.diagnostics,
        diagnostics_hl=sampled_h.diagnostics,
        ks=ks,
        r_fid=r_fid,
        free_names=tuple(free_names),
        sigma_r_mc_calibrated_nuts=sigma_r_mcc,
    )
