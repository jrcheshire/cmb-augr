"""pipeline.py — config-driven driver: simulated sky → cleaner → spectra → σ(r) and Δr.

:func:`run_forecast` runs one :class:`ForecastConfig`. The cleaner is any
:class:`augr.cleaning.Cleaner` (``nilc_cleaner`` / ``cmilc_cleaner``),
:class:`ResidualTemplateSource` selects the residual-foreground template, and
:class:`SpectrumSource` selects how the bandpower covariance is formed.

Needs the ``[compsep]`` extra (ducc0, plus pysm3 when ``fg_model`` is not ``None``). To
forecast from existing spectra without it, call :func:`augr.forecast.forecast_from_spectra`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from .cleaning import Cleaner, CleanerResult
from .compsep_sims import assemble_band_maps, generate_band_sky
from .forecast import ForecastResult, forecast_from_spectra
from .gnilc import gnilc_residual_template
from .instrument import Instrument, bandpasses_from_instrument, white_noise_power
from .nilc_forecast import NILCSpectra, nilc_spectra
from .spectra import CMBSpectra

if TYPE_CHECKING:
    from .bandpass import Bandpass


class SpectrumSource(Enum):
    """How the bandpower covariance of the cleaned map is formed.

    ``FULLSKY_SCALAR`` (default): full-sky spectra and an analytic Knox covariance with a scalar
    ``1/f_sky`` (:func:`augr.nilc_forecast.nilc_spectra`). ``CUTSKY_MC``: the sample covariance
    of masked-Wiener bandpowers over simulations, including the E→B leakage variance of the mask
    (:func:`augr.spectrum_stages.mc_cutsky_bandpowers`).
    """

    FULLSKY_SCALAR = "fullsky_scalar"
    CUTSKY_MC = "cutsky_mc"


class ResidualTemplateSource(Enum):
    """Source of the residual-foreground template ``ΔC_ℓ`` that ``A_res`` multiplies.

    ``ORACLE`` projects the true foreground maps through the cleaner weights; a real analysis
    cannot do this. ``GNILC`` estimates the template from the total maps and the CMB + noise
    nuisance maps (:func:`augr.gnilc.gnilc_residual_template`). The noise spectrum comes from
    the configured cleaner in both cases.
    """

    ORACLE = "oracle"
    GNILC = "gnilc"


@dataclass(frozen=True)
class ForecastConfig:
    """Inputs of one :func:`run_forecast` run.

    ``w_inv`` is the per-band polarization white-noise power [μK²·sr]; ``hit_map`` is relative
    exposure ``(npix,)``, ``None`` → uniform. ``ell_min`` through ``delensed_bb_ells`` are passed
    to :func:`augr.forecast.forecast_from_spectra`. ``CUTSKY_MC`` ignores
    ``apply_transfer``, and its covariance keeps full lensing even when ``delensed_bb`` is set.

    ``CUTSKY_MC`` needs ``mask`` and a spin-2 cleaner (``clean_e=True``), and replaces
    ``f_sky`` by the mean of the mask. ``FULLSKY_SCALAR`` ignores ``mask``.
    """

    # sky / instrument
    freqs_ghz: tuple[float, ...]
    beam_fwhm_arcmin: tuple[float, ...]
    w_inv: tuple[float, ...]
    cleaner: Cleaner
    nside: int
    lmax: int
    # sky realization
    fg_model: str | None = "d1s1"
    r_in: float = 0.0
    seed: int = 0
    hit_map: jax.Array | None = None
    # per-band bandpasses for the simulated foregrounds; None → band centres. A cMILC cleaner
    # must be built with the same bandpasses.
    bandpasses: tuple[Bandpass | None, ...] | None = None
    # residual-template source
    residual_source: ResidualTemplateSource = ResidualTemplateSource.ORACLE
    gnilc_m_bias: int = 1
    # ridge on the GNILC template's channel covariances, as a fraction of each channel's own
    # variance; independent of the cleaner's ridge
    gnilc_ridge: float = 1e-10
    # forecast
    f_sky: float = 1.0
    r_fid: float = 0.0
    ell_min: int = 2
    ell_max: int = 180
    delta_ell: int = 5
    ell_per_bin_below: int = 30
    a_res_prior: float | None = None
    apply_transfer: bool = False
    delensed_bb: jax.Array | None = None
    delensed_bb_ells: jax.Array | None = None
    # spectrum stage; the fields from mask to mc_workers are read by CUTSKY_MC only
    spectrum_source: SpectrumSource = SpectrumSource.FULLSKY_SCALAR
    mask: jax.Array | None = None
    n_sims_mc: int = 50
    base_seed_mc: int = 0
    var_pix_ref: float | None = None
    cl_ee_prior: jax.Array | None = None
    cl_bb_prior: jax.Array | None = None
    mc_workers: int = 1
    # Allow f_sky < 1 on FULLSKY_SCALAR with no mask and no hit_map. The weights and the
    # residual are then computed over the whole sky, Galactic plane included, and the spectra are
    # still divided by f_sky, which overestimates the foreground residual. Refused unless set.
    allow_scalar_fsky_without_mask: bool = False

    def __post_init__(self) -> None:
        if (
            self.spectrum_source is SpectrumSource.FULLSKY_SCALAR
            and self.mask is None
            and self.hit_map is None
            and float(self.f_sky) != 1.0
            and not self.allow_scalar_fsky_without_mask
        ):
            raise ValueError(
                f"ForecastConfig: f_sky={self.f_sky} on the FULLSKY_SCALAR path with no "
                "mask and no hit_map (cmb-augr #51). The cleaner and the residual would "
                "run over the full sky, Galactic plane included, and the spectra would then "
                "be divided by f_sky as if a mask had removed modes, which overstates the "
                "foreground residual several times. Either pass mask= (with "
                "spectrum_source=SpectrumSource.CUTSKY_MC) for a real sky cut, set "
                "f_sky=1.0 for a full-sky forecast, or set "
                "allow_scalar_fsky_without_mask=True to opt in to the approximation."
            )

    @classmethod
    def from_instrument(
        cls,
        instrument: Instrument,
        cleaner: Cleaner,
        *,
        nside: int,
        lmax: int,
        f_sky: float | None = None,
        w_inv: tuple[float, ...] | None = None,
        **kwargs,
    ) -> ForecastConfig:
        """Build a config from an :class:`augr.instrument.Instrument`.

        Derives the frequencies, beams, bandpasses and ``w_inv`` (``white_noise_power``) from the
        channels. ``f_sky`` defaults to ``instrument.f_sky`` and sets both the depth in ``w_inv``
        and the spectrum stage's ``1/f_sky``. On ``FULLSKY_SCALAR`` a preset with ``f_sky < 1`` is
        refused: pass ``f_sky=1.0``, use ``CUTSKY_MC`` with a ``mask``, or set
        ``allow_scalar_fsky_without_mask=True``. Other fields go through ``kwargs``.

        Build a cMILC cleaner with the matching bandpasses::

            bps = bandpasses_from_instrument(inst)
            freqs = tuple(c.nu_ghz for c in inst.channels)
            cfg = ForecastConfig.from_instrument(
                inst, cmilc_cleaner(freqs, bandpasses=bps), nside=nside, lmax=lmax)
        """
        chans = instrument.channels
        fsky = float(instrument.f_sky) if f_sky is None else float(f_sky)
        freqs = tuple(float(c.nu_ghz) for c in chans)
        beams = tuple(float(c.beam_fwhm_arcmin) for c in chans)
        bps = bandpasses_from_instrument(instrument)
        if w_inv is None:
            w_inv = tuple(
                float(white_noise_power(c, instrument.mission_duration_years, fsky)) for c in chans
            )
        else:
            w_inv = tuple(float(x) for x in w_inv)
        return cls(
            freqs_ghz=freqs,
            beam_fwhm_arcmin=beams,
            w_inv=w_inv,
            cleaner=cleaner,
            nside=nside,
            lmax=lmax,
            f_sky=fsky,
            bandpasses=bps,
            **kwargs,
        )


@dataclass(frozen=True)
class CleanedSky:
    """One simulated and cleaned sky: cleaner result, spectra, and the component maps.

    The maps are per-band Q/U ``(n_band, 2, npix)`` [μK], with
    ``total_qu = cmb_qu + fg_qu + noise_qu``.
    """

    cleaner_result: CleanerResult
    spectra: NILCSpectra
    total_qu: jax.Array
    noise_qu: jax.Array
    fg_qu: jax.Array
    cmb_qu: jax.Array


def clean_sky(config: ForecastConfig) -> CleanedSky:
    """Simulate the sky of ``config``, clean it, and form the post-separation spectra.

    ``config.seed`` sets both the CMB and the noise realization.
    """
    sky = generate_band_sky(
        config.freqs_ghz,
        config.beam_fwhm_arcmin,
        spectra=CMBSpectra(),
        r_in=config.r_in,
        nside=config.nside,
        lmax=config.lmax,
        fg_model=config.fg_model,
        cmb_seed=config.seed,
        bandpasses=config.bandpasses,
    )
    hit_map = jnp.ones(sky.npix) if config.hit_map is None else config.hit_map
    total = assemble_band_maps(
        sky,
        jnp.asarray(config.w_inv),
        hit_map,
        noise_key=jax.random.PRNGKey(config.seed),
    )
    noise = total - sky.cmb_qu - sky.fg_qu

    result = config.cleaner(total, config.beam_fwhm_arcmin, lmax=config.lmax, nside=config.nside)
    spectra = nilc_spectra(
        result,
        total_qu=total,
        noise_qu=noise,
        fg_qu=sky.fg_qu,
        cmb_qu=sky.cmb_qu,
        f_sky=config.f_sky,
    )
    return CleanedSky(
        cleaner_result=result,
        spectra=spectra,
        total_qu=total,
        noise_qu=noise,
        fg_qu=sky.fg_qu,
        cmb_qu=sky.cmb_qu,
    )


def _residual_template(cleaned: CleanedSky, config: ForecastConfig):
    """Residual-foreground template ``(ells, ΔC_ℓ)`` per ``config.residual_source``."""
    spectra = cleaned.spectra
    cl_residual_fg = spectra.cl_residual_fg
    if config.residual_source is ResidualTemplateSource.GNILC:
        _ells, cl_residual_fg = gnilc_residual_template(
            cleaned.total_qu,
            cleaned.cmb_qu,
            cleaned.noise_qu,
            config.beam_fwhm_arcmin,
            lmax=config.lmax,
            nside=config.nside,
            m_bias=config.gnilc_m_bias,
            ridge=config.gnilc_ridge,
            f_sky=config.f_sky,
        )
    return spectra.ells, cl_residual_fg


def forecast_cleaned(cleaned: CleanedSky, config: ForecastConfig) -> ForecastResult:
    """``FULLSKY_SCALAR`` forecast from a :func:`clean_sky` result.

    The covariance is the analytic Knox formula with ``config.f_sky``.
    """
    spectra = cleaned.spectra
    template_ells, cl_residual_fg = _residual_template(cleaned, config)
    return forecast_from_spectra(
        nl_ells=spectra.ells,
        nl_post=spectra.nl_post,
        template_ells=template_ells,
        template_cl=cl_residual_fg,
        f_sky=config.f_sky,
        transfer=spectra.transfer,
        r_fid=config.r_fid,
        ell_min=config.ell_min,
        ell_max=config.ell_max,
        delta_ell=config.delta_ell,
        ell_per_bin_below=config.ell_per_bin_below,
        a_res_prior=config.a_res_prior,
        apply_transfer=config.apply_transfer,
        delensed_bb=config.delensed_bb,
        delensed_bb_ells=config.delensed_bb_ells,
    )


def cutsky_mc_bandpowers(cleaned: CleanedSky, config: ForecastConfig):
    """Run the masked-Wiener MC ensemble of ``config``: ``(mc, template_ells, template_cl)``.

    ``mc`` is a :class:`augr.spectrum_stages.CutskyMC` in the forecast's Fisher bins; the
    template comes from ``cleaned``. The Wiener priors default to lensed EE and lensing BB.
    Input to :func:`forecast_cleaned_cutsky_mc` and
    :func:`augr.likelihood.hl_forecast_from_cutsky_mc`. Raises if ``config.mask`` is ``None``.
    """
    from . import masking as mk
    from .config import cleaned_map_instrument
    from .delensing import load_lensing_spectra
    from .foregrounds import NullForegroundModel
    from .signal import SignalModel
    from .spectrum_stages import mc_cutsky_bandpowers

    if config.mask is None:
        raise ValueError("spectrum_source=CUTSKY_MC requires config.mask.")

    template_ells, cl_residual_fg = _residual_template(cleaned, config)

    # Same ell knobs as forecast_from_spectra, so the MC bins are the Fisher bins.
    inst = cleaned_map_instrument(f_sky=config.f_sky)
    sm = SignalModel(
        instrument=inst,
        foreground_model=NullForegroundModel(),
        cmb_spectra=CMBSpectra(),
        ell_min=config.ell_min,
        ell_max=config.ell_max,
        delta_ell=config.delta_ell,
        ell_per_bin_below=config.ell_per_bin_below,
    )
    bin_matrix = sm.bin_matrix
    if config.n_sims_mc <= sm.n_bins + 2:
        raise ValueError(
            f"n_sims_mc={config.n_sims_mc} is too few for a covariance of {sm.n_bins} bins; "
            f"use at least {sm.n_bins + 3}, or fewer bins (delta_ell, ell_per_bin_below)."
        )

    ls = load_lensing_spectra()
    cl_ee = (
        config.cl_ee_prior
        if config.cl_ee_prior is not None
        else jnp.clip(ls.cl_ee_len[: config.lmax + 1], 0.0, None)
    )
    cl_bb = (
        config.cl_bb_prior
        if config.cl_bb_prior is not None
        else jnp.clip(ls.cl_bb_len[: config.lmax + 1], 0.0, None)
    )
    ells = jnp.arange(config.lmax + 1, dtype=float)
    true_bb = mk.bin_spectrum(
        jnp.clip(CMBSpectra().cl_bb(ells, config.r_in), 0.0, None), bin_matrix, config.ell_min
    )

    mc = mc_cutsky_bandpowers(
        cleaner=config.cleaner,
        freqs_ghz=config.freqs_ghz,
        beam_fwhm_arcmin=config.beam_fwhm_arcmin,
        w_inv=config.w_inv,
        nside=config.nside,
        lmax=config.lmax,
        mask=config.mask,
        cl_ee=cl_ee,
        cl_bb_prior_unbeamed=cl_bb,
        bin_matrix=bin_matrix,
        ell_min=config.ell_min,
        true_bb_binned=true_bb,
        n_sims=config.n_sims_mc,
        base_seed=config.base_seed_mc,
        fg_model=config.fg_model,
        r_in=config.r_in,
        hit_map=config.hit_map,
        var_pix_ref=config.var_pix_ref,
        workers=config.mc_workers,
        bandpasses=config.bandpasses,
    )
    return mc, template_ells, cl_residual_fg


def forecast_cleaned_cutsky_mc(cleaned: CleanedSky, config: ForecastConfig) -> ForecastResult:
    """``CUTSKY_MC`` forecast, with the residual template taken from ``cleaned``.

    ``config.f_sky`` must already be the mean of the mask, as :func:`run_forecast` sets it. The
    r-Jacobian uses the top-hat bins, which ignores the multipole coupling of the sharp-mask
    filter and can underestimate σ(r); :func:`augr.masking.debiased_window` gives the exact window.
    """
    mc, template_ells, cl_residual_fg = cutsky_mc_bandpowers(cleaned, config)
    return forecast_from_spectra(
        template_ells=template_ells,
        template_cl=cl_residual_fg,
        f_sky=config.f_sky,
        external_covariance=mc.covariance,
        r_fid=config.r_fid,
        ell_min=config.ell_min,
        ell_max=config.ell_max,
        delta_ell=config.delta_ell,
        ell_per_bin_below=config.ell_per_bin_below,
        a_res_prior=config.a_res_prior,
        delensed_bb=config.delensed_bb,
        delensed_bb_ells=config.delensed_bb_ells,
    )


def run_forecast(config: ForecastConfig) -> ForecastResult:
    """Run ``config`` from sky simulation to forecast and return the σ(r) variants and Δr.

    ``CUTSKY_MC`` sets ``config.f_sky`` to the mean of the mask, takes the residual template from
    one clean at ``config.seed``, and the covariance from ``config.n_sims_mc`` simulations.
    """
    if config.spectrum_source is SpectrumSource.CUTSKY_MC:
        from . import masking as mk

        if config.mask is None:
            raise ValueError("spectrum_source=CUTSKY_MC requires config.mask.")
        config = replace(config, f_sky=mk.f_sky_of(config.mask))
        return forecast_cleaned_cutsky_mc(clean_sky(config), config)
    return forecast_cleaned(clean_sky(config), config)
