"""Tests of augr.pipeline: ``ForecastConfig`` validation and ``run_forecast``, which must
reproduce the sky → cleaner → forecast chain called by hand. The module needs ducc0; only
the slow foreground test needs PySM.
"""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("ducc0")

from augr.cleaning import cmilc_cleaner, nilc_cleaner
from augr.cmilc import CMILC06_MOMENTS
from augr.compsep_sims import assemble_band_maps, generate_band_sky
from augr.forecast import ForecastResult
from augr.instrument import Channel, Instrument, white_noise_power
from augr.nilc import nilc_clean
from augr.nilc_forecast import nilc_forecast, nilc_spectra
from augr.pipeline import ForecastConfig, ResidualTemplateSource, SpectrumSource, run_forecast
from augr.spectra import CMBSpectra

NSIDE, LMAX = 32, 48
FREQS = (30.0, 90.0, 150.0)
BEAMS = (40.0, 20.0, 10.0)
PEAKS = [8, 24, LMAX]
W_INV = (5e-4, 5e-4, 5e-4)

FC_KW = dict(f_sky=1.0, r_fid=0.01, ell_min=2, ell_max=40, delta_ell=5, ell_per_bin_below=20)


def _nilc_config(**over) -> ForecastConfig:
    base = dict(
        freqs_ghz=FREQS,
        beam_fwhm_arcmin=BEAMS,
        w_inv=W_INV,
        cleaner=nilc_cleaner(needlet_peaks=PEAKS),
        nside=NSIDE,
        lmax=LMAX,
        fg_model=None,
        r_in=0.01,
        seed=0,
        **FC_KW,
    )
    base.update(over)
    return ForecastConfig(**base)


def _mono_instrument(f_sky: float = 1.0, *, fractional_bandwidth: float = 0.0) -> Instrument:
    chans = tuple(
        Channel(
            nu_ghz=f,
            n_detectors=100,
            net_per_detector=300.0,
            beam_fwhm_arcmin=b,
            fractional_bandwidth=fractional_bandwidth,
        )
        for f, b in zip(FREQS, BEAMS, strict=True)
    )
    return Instrument(channels=chans, mission_duration_years=3.0, f_sky=f_sky)


def test_from_instrument_populates_fields() -> None:
    inst = _mono_instrument(f_sky=0.6)
    cfg = ForecastConfig.from_instrument(
        inst,
        nilc_cleaner(needlet_peaks=PEAKS),
        nside=NSIDE,
        lmax=LMAX,
        allow_scalar_fsky_without_mask=True,
    )
    assert cfg.freqs_ghz == FREQS
    assert cfg.beam_fwhm_arcmin == BEAMS
    assert cfg.f_sky == 0.6
    assert cfg.bandpasses is None  # monochromatic instrument
    expected_w = tuple(float(white_noise_power(c, 3.0, 0.6)) for c in inst.channels)
    np.testing.assert_allclose(cfg.w_inv, expected_w, rtol=1e-12)


def test_scalar_fsky_without_mask_is_refused() -> None:
    """FULLSKY_SCALAR with f_sky != 1 and no mask or hit_map raises, because the spectra
    would include the Galactic plane; f_sky=1, a mask (CUTSKY_MC), a hit_map, or the
    opt-in all pass. ``from_instrument`` can reach it through the instrument's f_sky."""
    inst = _mono_instrument(f_sky=0.6)
    cl = nilc_cleaner(needlet_peaks=PEAKS)
    with pytest.raises(ValueError, match="no mask and no hit_map"):
        ForecastConfig.from_instrument(inst, cl, nside=NSIDE, lmax=LMAX)
    with pytest.raises(ValueError, match="no mask and no hit_map"):
        _nilc_config(f_sky=0.6)
    # the four consistent configurations
    assert ForecastConfig.from_instrument(inst, cl, nside=NSIDE, lmax=LMAX, f_sky=1.0).f_sky == 1.0
    npix = 12 * NSIDE**2
    assert _nilc_config(f_sky=0.6, hit_map=jnp.ones(npix)).f_sky == 0.6
    assert (
        _nilc_config(
            f_sky=0.6, mask=jnp.ones(npix), spectrum_source=SpectrumSource.CUTSKY_MC
        ).f_sky
        == 0.6
    )
    assert _nilc_config(f_sky=0.6, allow_scalar_fsky_without_mask=True).f_sky == 0.6


def test_from_instrument_finite_bandwidth_builds_bandpasses() -> None:
    inst = _mono_instrument(f_sky=1.0, fractional_bandwidth=0.25)
    cfg = ForecastConfig.from_instrument(
        inst, nilc_cleaner(needlet_peaks=PEAKS), nside=NSIDE, lmax=LMAX
    )
    assert cfg.bandpasses is not None
    assert len(cfg.bandpasses) == len(FREQS)
    assert all(bp is not None and not bp.is_monochromatic for bp in cfg.bandpasses)


def test_from_instrument_monochromatic_byte_identical_to_loose() -> None:
    """``from_instrument`` on a monochromatic instrument gives the same σ(r), bitwise, as a
    config built from the equivalent tuples."""
    inst = _mono_instrument(f_sky=1.0)
    w_inv_derived = tuple(
        float(white_noise_power(c, inst.mission_duration_years, 1.0)) for c in inst.channels
    )
    cfg_inst = ForecastConfig.from_instrument(
        inst,
        nilc_cleaner(needlet_peaks=PEAKS),
        nside=NSIDE,
        lmax=LMAX,
        fg_model=None,
        r_in=0.01,
        seed=0,
        **FC_KW,
    )
    cfg_loose = _nilc_config(w_inv=w_inv_derived)
    assert cfg_inst.bandpasses is None
    out_inst = run_forecast(cfg_inst)
    out_loose = run_forecast(cfg_loose)
    assert out_inst.sigma_r_baseline == out_loose.sigma_r_baseline


def test_run_forecast_returns_forecast_result() -> None:
    out = run_forecast(_nilc_config())
    assert isinstance(out, ForecastResult)
    assert np.isfinite(out.sigma_r_baseline) and out.sigma_r_baseline > 0
    assert abs(out.delta_r) < 1e-12  # no foreground -> no leakage bias


def test_run_forecast_matches_manual_nilc_spine() -> None:
    """run_forecast equals generate_band_sky → nilc_clean → nilc_forecast to 1e-9."""
    cfg = _nilc_config()
    sky = generate_band_sky(
        FREQS,
        BEAMS,
        spectra=CMBSpectra(),
        r_in=cfg.r_in,
        nside=NSIDE,
        lmax=LMAX,
        fg_model=None,
        cmb_seed=cfg.seed,
    )
    total = assemble_band_maps(
        sky, jnp.asarray(W_INV), jnp.ones(sky.npix), noise_key=jax.random.PRNGKey(cfg.seed)
    )
    noise = total - sky.cmb_qu - sky.fg_qu
    res = nilc_clean(total, BEAMS, lmax=LMAX, nside=NSIDE, needlet_peaks=PEAKS)
    spec = nilc_spectra(
        res, total_qu=total, noise_qu=noise, fg_qu=sky.fg_qu, cmb_qu=sky.cmb_qu, f_sky=1.0
    )
    manual = nilc_forecast(spec, **FC_KW)

    out = run_forecast(cfg).as_dict()
    assert set(out) == set(manual)
    for k in manual:
        np.testing.assert_allclose(out[k], manual[k], rtol=1e-9, atol=1e-12)


def test_run_forecast_cmilc_cleaner_runs() -> None:
    cfg = _nilc_config(cleaner=cmilc_cleaner(FREQS, moments=CMILC06_MOMENTS, needlet_peaks=PEAKS))
    out = run_forecast(cfg)
    assert np.isfinite(out.sigma_r_baseline) and out.sigma_r_baseline > 0


@pytest.mark.slow
def test_run_forecast_cutsky_mc_runs() -> None:
    """The CUTSKY_MC source (spin-2 cleaner → masked-Wiener MC covariance → Fisher) gives a
    finite σ(r). test_spectrum_stages tests the MC itself."""
    pytest.importorskip("jht")
    from augr import masking as mk

    nside, lmax = 32, 48
    mask = mk.galactic_mask(nside, 0.6)
    cfg = _nilc_config(
        cleaner=nilc_cleaner(needlet_peaks=PEAKS, clean_e=True),
        nside=nside,
        lmax=lmax,
        ell_max=40,
        delta_ell=20,
        ell_per_bin_below=2,  # few bins → satisfies the Hartlap floor at modest n_sims
        spectrum_source=SpectrumSource.CUTSKY_MC,
        mask=mask,
        n_sims_mc=12,
        base_seed_mc=0,
    )
    out = run_forecast(cfg)
    assert np.isfinite(out.sigma_r_baseline) and out.sigma_r_baseline > 0


def test_gnilc_ridge_reaches_the_template_call() -> None:
    """``ForecastConfig.gnilc_ridge`` is forwarded to ``gnilc_residual_template``.

    A dropped value would fall back silently to the library default, so the call is
    recorded and its ``ridge`` checked directly.
    """
    import augr.pipeline as pipeline_mod

    seen = {}

    def _recorder(*args, **kwargs):
        seen.update(kwargs)
        return (np.arange(4.0), np.zeros(4))

    cfg = _nilc_config(
        residual_source=ResidualTemplateSource.GNILC, gnilc_ridge=1.234e-18
    )
    cleaned = SimpleNamespace(
        spectra=SimpleNamespace(cl_residual_fg=np.zeros(4), ells=np.arange(4.0)),
        total_qu=None,
        cmb_qu=None,
        noise_qu=None,
    )

    orig = pipeline_mod.gnilc_residual_template
    pipeline_mod.gnilc_residual_template = _recorder
    try:
        pipeline_mod._residual_template(cleaned, cfg)
    finally:
        pipeline_mod.gnilc_residual_template = orig

    assert seen["ridge"] == 1.234e-18, seen


@pytest.mark.slow
def test_run_forecast_gnilc_source_with_foreground() -> None:
    pytest.importorskip("pysm3")
    cfg = _nilc_config(
        fg_model="d1s1",
        r_in=0.0,
        w_inv=(1e-4, 1e-4, 1e-4),
        r_fid=0.0,
        residual_source=ResidualTemplateSource.GNILC,
    )
    out = run_forecast(cfg)
    assert np.isfinite(out.sigma_r_baseline) and out.sigma_r_baseline > 0
    assert np.isfinite(out.delta_r)


def test_cutsky_mc_refuses_too_few_sims_before_running_them() -> None:
    """The simulated covariance needs more than n_bins + 2 sims; fewer raise before any run."""
    from augr.masking import galactic_mask

    cfg = _nilc_config(
        cleaner=nilc_cleaner(clean_e=True), spectrum_source=SpectrumSource.CUTSKY_MC,
        mask=galactic_mask(NSIDE, 0.6), n_sims_mc=5,
    )
    with pytest.raises(ValueError, match="n_sims_mc=5 is too few"):
        run_forecast(cfg)
