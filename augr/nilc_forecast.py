"""nilc_forecast.py — from cleaned maps to σ(r) and the foreground bias Δr.

:func:`nilc_spectra` projects the noise-only, foreground-only and CMB-only map
sets through the weights of a completed cleaning and forms beam-free B-mode
spectra. :func:`nilc_forecast` passes them to
:func:`augr.forecast.forecast_from_spectra`. Works for any
:class:`augr.cleaning.CleanerResult`.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from .cleaning import CleanerResult
from .forecast import forecast_from_spectra
from .instrument import beam_bl
from .nilc import common_resolution_b_alm


def cl_bb(b_alm, lmax: int, b_alm2=None, f_sky: float = 1.0) -> np.ndarray:
    """B-mode auto (or cross) ``C_ℓ / f_sky``, ``ℓ = 0..lmax``, from healpy-ordered B alm."""
    import healpy as hp

    a1 = np.asarray(b_alm)
    a2 = None if b_alm2 is None else np.asarray(b_alm2)
    return np.asarray(hp.alm2cl(a1, a2, lmax=int(lmax))) / f_sky


@dataclass(frozen=True)
class NILCSpectra:
    """B-mode spectra of a cleaned map, deconvolved by the common beam.

    Attributes
    ----------
    ells
        Integer multipoles ``0..lmax``.
    cl_cleaned
        Cleaned total BB (diagnostic).
    nl_post
        Post-separation noise ``N_ℓ^{BB}``.
    cl_residual_fg
        Residual foreground ``C_ℓ^{BB}``, the ``A_res`` template and Δr source.
    transfer
        Cleaned-CMB / input-CMB transfer (≈ 1 if no signal loss).
    common_fwhm_arcmin
        Common resolution the maps were brought to (the deconvolved beam).
    f_sky
        Sky fraction used in the 1/f_sky correction.
    """

    ells: np.ndarray
    cl_cleaned: np.ndarray
    nl_post: np.ndarray
    cl_residual_fg: np.ndarray
    transfer: np.ndarray
    common_fwhm_arcmin: float
    f_sky: float


def nilc_spectra(
    result: CleanerResult,
    *,
    total_qu,
    noise_qu,
    fg_qu,
    cmb_qu,
    f_sky: float = 1.0,
    deconvolve_common_beam: bool = True,
) -> NILCSpectra:
    """Project noise/FG/CMB-only maps through the cleaning weights → beam-free BB spectra.

    Parameters
    ----------
    result
        A completed cleaning (weights derived from the total maps).
    total_qu
        Full-data maps. Unused: ``cl_cleaned`` comes from
        ``result.cleaned_b_alm``.
    noise_qu, fg_qu, cmb_qu
        Matching noise-only, FG-only and CMB-only maps, ``(n_band, 2, npix)``.
    f_sky
        Observed sky fraction (1/f_sky correction on every spectrum).
    deconvolve_common_beam
        Divide the spectra by the common beam squared, as ``FisherForecast``
        requires. ``B_ℓ²`` is floored at 1e-8, so the spectra are too low at ℓ
        where the beam is smaller than that.
    """
    lmax = result.lmax
    ells = np.arange(lmax + 1)

    cleaned_total = result.cleaned_b_alm
    cleaned_noise = result.project(noise_qu)
    cleaned_fg = result.project(fg_qu)
    cleaned_cmb = result.project(cmb_qu)

    # Reference: the CMB at common resolution, not ILC-combined.
    cmb_common, _ = common_resolution_b_alm(
        cmb_qu,
        result.beam_fwhm_arcmin,
        lmax=lmax,
        nside=result.nside,
        n_iter=result.n_iter,
    )
    cmb_ref = cmb_common[0]  # all bands identical at common resolution

    cl_total = cl_bb(cleaned_total, lmax, f_sky=f_sky)
    nl_post = cl_bb(cleaned_noise, lmax, f_sky=f_sky)
    cl_fg = cl_bb(cleaned_fg, lmax, f_sky=f_sky)

    cross = cl_bb(cleaned_cmb, lmax, b_alm2=cmb_ref, f_sky=f_sky)
    cl_ref = cl_bb(cmb_ref, lmax, f_sky=f_sky)
    transfer = np.divide(cross, cl_ref, out=np.ones_like(cross), where=cl_ref > 0)

    if deconvolve_common_beam:
        bl = np.asarray(beam_bl(jnp.asarray(ells, dtype=float), result.common_fwhm_arcmin))
        bl2 = np.maximum(bl**2, 1e-8)  # floor guards the un-used high-ℓ tail
        nl_post = nl_post / bl2
        cl_fg = cl_fg / bl2
        cl_total = cl_total / bl2

    return NILCSpectra(
        ells=ells,
        cl_cleaned=cl_total,
        nl_post=nl_post,
        cl_residual_fg=cl_fg,
        transfer=transfer,
        common_fwhm_arcmin=result.common_fwhm_arcmin,
        f_sky=f_sky,
    )


def nilc_leakage_correlation(result: CleanerResult, fg_qu, *, f_sky: float = 1.0):
    """Correlation ρ_ℓ between the cleaned FG residual and the input FG.

    The reference is the first band (``fg_qu[0]``, the lowest frequency by
    convention) at the common resolution. ρ near 1 means the residual is a
    rescaled copy of that band; ρ near 0 is typical with many bands, where the
    residual comes from spatial variation of the SEDs. Returns ``(ells, rho)``
    with ``ells = 0..lmax``.
    """
    lmax = result.lmax
    cleaned_fg = result.project(fg_qu)
    fg_common, _ = common_resolution_b_alm(
        fg_qu, result.beam_fwhm_arcmin, lmax=lmax, nside=result.nside, n_iter=result.n_iter
    )
    fg_ref = fg_common[0]  # lowest-frequency band: most foreground

    cross = cl_bb(cleaned_fg, lmax, b_alm2=fg_ref, f_sky=f_sky)
    auto_res = cl_bb(cleaned_fg, lmax, f_sky=f_sky)
    auto_ref = cl_bb(fg_ref, lmax, f_sky=f_sky)
    denom = np.sqrt(auto_res * auto_ref)
    rho = np.divide(cross, denom, out=np.zeros_like(cross), where=denom > 0)
    return np.arange(lmax + 1), rho


def analytic_mv_noise_floor(w_inv, beam_fwhm_arcmin, lmax: int) -> np.ndarray:
    """Beam-deconvolved inverse-variance noise floor ``1/Σ_b B_b²/w_inv_b``, ``ℓ = 0..lmax``.

    The lowest noise a unit-response ILC can reach for independent per-band white
    noise power ``w_inv_b`` [μK²] and Gaussian beams of FWHM ``beam_fwhm_arcmin``.
    """
    ells = jnp.arange(lmax + 1, dtype=float)
    inv = jnp.zeros_like(ells)
    for w, fwhm in zip(w_inv, beam_fwhm_arcmin, strict=True):
        inv = inv + beam_bl(ells, fwhm) ** 2 / w
    return np.asarray(1.0 / inv)


def nilc_forecast(
    spectra: NILCSpectra,
    *,
    f_sky: float,
    r_fid: float = 0.0,
    ell_min: int = 2,
    ell_max: int = 180,
    delta_ell: int = 5,
    ell_per_bin_below: int = 30,
    a_res_prior: float | None = None,
    apply_transfer: bool = False,
    delensed_bb=None,
    delensed_bb_ells=None,
) -> dict:
    """σ(r) variants and the foreground bias Δr from a :class:`NILCSpectra`.

    Passes the spectra to :func:`augr.forecast.forecast_from_spectra`, which
    documents the options, and returns its
    :class:`~augr.forecast.ForecastResult` as a dict.

    Without ``delensed_bb`` / ``delensed_bb_ells`` (e.g. ``cl_bb_res`` and ``ls``
    from ``iterate_delensing``) the forecast includes the full lensing B-mode
    variance, which inflates σ(r).
    """
    return forecast_from_spectra(
        nl_ells=spectra.ells,
        nl_post=spectra.nl_post,
        template_ells=spectra.ells,
        template_cl=spectra.cl_residual_fg,
        f_sky=f_sky,
        transfer=spectra.transfer,
        r_fid=r_fid,
        ell_min=ell_min,
        ell_max=ell_max,
        delta_ell=delta_ell,
        ell_per_bin_below=ell_per_bin_below,
        a_res_prior=a_res_prior,
        apply_transfer=apply_transfer,
        delensed_bb=delensed_bb,
        delensed_bb_ells=delensed_bb_ells,
    ).as_dict()
