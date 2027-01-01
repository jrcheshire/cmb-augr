"""Differentiable sigma(r) through map-based component separation on a cut sky.

sigma(r) from the Monte-Carlo covariance of cleaned, masked maps
(:func:`augr.spectrum_stages.mc_cutsky_cov_traced`), as a function of

- the noise design (:func:`sigma_r_from_noise_design`): per-band detector count, NET and
  efficiency, and mission duration, through the white-noise power ``w_inv``;
- the beam design (:func:`sigma_r_from_beam_design`): per-band FWHM and shape exponent.

Chain: noise design -> ``w_inv`` -> ``mc_cutsky_cov_traced(...).covariance`` ->
:func:`augr.optimize.sigma_r_from_external_cov`.

The gradient passes through a sample covariance and carries Monte-Carlo noise: measure
its scatter against ``n_sims`` before taking a descent step. ``f_sky`` is static: the
mask in ``mc_ctx`` fixes the mode count, so its gradient would see only the deeper noise
and always favor ``f_sky -> 0``. To run on a GPU, select the jht transforms
(``with augr.sht.sht_backend("jht"): ...``). See ``docs/optimization.md``.

Usage:
    mc_ctx = make_cutsky_mc_context(...)
    opt_ctx = make_optimization_context(
        cleaned_map_instrument(f_sky), NullForegroundModel(), cmb, fiducial, ...)
    grad_fn = jax.grad(sigma_r_from_noise_design, argnums=(0, 1, 2, 3))
    g = grad_fn(n_det, net, eta_total, mission_years,
                mc_ctx=mc_ctx, opt_ctx=opt_ctx, cleaner=cleaner)
"""

from __future__ import annotations

import jax.numpy as jnp

from augr.cleaning import Cleaner
from augr.instrument import white_noise_power_continuous
from augr.optimize import OptimizationContext, sigma_r_from_external_cov
from augr.spectrum_stages import CutskyMCContext, mc_cutsky_cov_traced


def w_inv_from_noise_design(
    n_det: jnp.ndarray,
    net: jnp.ndarray,
    eta_total: jnp.ndarray,
    mission_years: jnp.ndarray | float,
    f_sky: jnp.ndarray | float,
) -> jnp.ndarray:
    """Per-band white-noise power ``w_inv`` [μK²·sr] from the noise design vector.

    Vectorized :func:`augr.instrument.white_noise_power_continuous`; differentiable in
    every argument.

    Args:
        n_det:         Detector counts per band (continuous).
        net:           NET per detector [μK√s] per band.
        eta_total:     Total efficiency per band.
        mission_years: Mission duration [years].
        f_sky:         Sky fraction over which the integration time is spread.

    Returns:
        ``w_inv``, broadcast to the common shape of the per-band inputs.
    """
    n_det, net, eta_total = jnp.broadcast_arrays(
        jnp.asarray(n_det), jnp.asarray(net), jnp.asarray(eta_total)
    )
    return white_noise_power_continuous(net, n_det, eta_total, mission_years, f_sky)


def sigma_r_from_noise_design(
    n_det: jnp.ndarray,
    net: jnp.ndarray,
    eta_total: jnp.ndarray,
    mission_years: jnp.ndarray | float,
    *,
    mc_ctx: CutskyMCContext,
    opt_ctx: OptimizationContext,
    cleaner: Cleaner,
    f_sky: float | None = None,
    remat: bool = True,
    sim_batch: int = 1,
) -> jnp.ndarray:
    """Differentiable map-based sigma(r) from the noise design vector.

    The four positional arguments are differentiable; the rest are static. The common
    random numbers are fixed by ``mc_ctx``.

    Args:
        n_det:         Detector counts per band, shape ``(n_bands,)`` (or scalar).
        net:           NET per detector [μK√s] per band, shape ``(n_bands,)``.
        eta_total:     Total efficiency per band, shape ``(n_bands,)``.
        mission_years: Mission duration [years] (scalar).
        mc_ctx:        Cut-sky MC context from
                       :func:`augr.spectrum_stages.make_cutsky_mc_context`.
        opt_ctx:       OptimizationContext on the cleaned-map SignalModel; supplies the
                       Jacobian, priors and ``r_idx``.
        cleaner:       Differentiable Cleaner (NILC / cMILC).
        f_sky:         Sky fraction the integration time covers in ``w_inv`` (default
                       ``mc_ctx.f_sky``). A full-sky survey analysed on a mask takes 1.0.
        remat, sim_batch: Passed to :func:`augr.spectrum_stages.mc_cutsky_cov_traced`.

    Returns:
        Scalar sigma(r).
    """
    n_bands = len(mc_ctx.beam_fwhm_arcmin)
    shape = (n_bands,)
    try:
        n_det_b = jnp.broadcast_to(jnp.asarray(n_det), shape)
        net_b = jnp.broadcast_to(jnp.asarray(net), shape)
        eta_b = jnp.broadcast_to(jnp.asarray(eta_total), shape)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"noise design vector must broadcast to {n_bands} bands "
            f"(mc_ctx has {n_bands} beams); got shapes "
            f"n_det={jnp.shape(n_det)}, net={jnp.shape(net)}, "
            f"eta_total={jnp.shape(eta_total)}."
        ) from exc

    fsky_noise = mc_ctx.f_sky if f_sky is None else f_sky
    w_inv = w_inv_from_noise_design(n_det_b, net_b, eta_b, mission_years, fsky_noise)
    cov = mc_cutsky_cov_traced(
        w_inv, mc_ctx, cleaner, remat=remat, sim_batch=sim_batch
    ).covariance
    return sigma_r_from_external_cov(cov, opt_ctx)


def sigma_r_from_beam_design(
    beam_fwhm: jnp.ndarray,
    beam_p: jnp.ndarray,
    *,
    w_inv: jnp.ndarray,
    mc_ctx: CutskyMCContext,
    opt_ctx: OptimizationContext,
    cleaner: Cleaner,
    remat: bool = True,
    sim_batch: int = 1,
) -> jnp.ndarray:
    """Differentiable map-based sigma(r) from the per-band beams, at fixed noise.

    The beam is the generalized Gaussian ``b_ℓ = exp(-(ℓ(ℓ+1)σ²/2)^p)``; ``p = 1`` is a
    Gaussian. ``beam_fwhm`` and ``beam_p`` are differentiable. The cleaner's choice of
    channels per needlet band depends on the beams and is held under ``stop_gradient``, so
    the gradient is exact between its jumps. The FWHM carries no cost here, so an
    unconstrained descent shrinks it without limit; use this as a sensitivity.

    Args:
        beam_fwhm:  Per-band beam FWHM [arcmin], shape ``(n_bands,)`` (or scalar).
        beam_p:     Per-band beam shape exponent, shape ``(n_bands,)`` (or scalar).
        w_inv:      Per-band white-noise power [μK²·sr], shape ``(n_bands,)``.
        mc_ctx:     Cut-sky MC context from
                    :func:`augr.spectrum_stages.make_cutsky_mc_context`.
        opt_ctx:    OptimizationContext on the cleaned-map SignalModel. It does not depend
                    on the beams: the bandpowers are transfer-debiased.
        cleaner:    Differentiable Cleaner (NILC).
        remat, sim_batch: Passed to :func:`augr.spectrum_stages.mc_cutsky_cov_traced`.

    Returns:
        Scalar sigma(r).
    """
    n_bands = len(mc_ctx.beam_fwhm_arcmin)
    shape = (n_bands,)
    try:
        beam_fwhm_b = jnp.broadcast_to(jnp.asarray(beam_fwhm), shape)
        beam_p_b = jnp.broadcast_to(jnp.asarray(beam_p), shape)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"beam design vectors must broadcast to {n_bands} bands; got shapes "
            f"beam_fwhm={jnp.shape(beam_fwhm)}, beam_p={jnp.shape(beam_p)}."
        ) from exc

    cov = mc_cutsky_cov_traced(
        jnp.asarray(w_inv), mc_ctx, cleaner, beam_fwhm=beam_fwhm_b, beam_p=beam_p_b,
        remat=remat, sim_batch=sim_batch,
    ).covariance
    return sigma_r_from_external_cov(cov, opt_ctx)
