"""Tests of augr.compsep_sims: noise and CMB calibration of the band maps, gradients,
foreground seeding and components, and the lensing/tensor split.

Tests that evaluate PySM maps are ``slow``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("ducc0")

import healpy as hp

from augr.bandpass import Bandpass
from augr.compsep_sims import (
    BandSky,
    assemble_band_maps,
    beam_harmonic_sky,
    cmb_b_alm,
    cmb_b_alm_split,
    cmb_band_qu,
    cmb_e_alm,
    fg_model_is_static,
    generate_band_sky,
    harmonic_sky,
    pysm_fg_iqu,
    static_fg_eb_alm,
)
from augr.instrument import beam_bl
from augr.spectra import CMBSpectra

NSIDE = 64
LMAX = 128
NPIX = 12 * NSIDE * NSIDE


def _bb(qu: np.ndarray, lmax: int) -> np.ndarray:
    """anafast BB of a Q/U map (I set to zero), full-sky."""
    iqu = np.zeros((3, qu.shape[-1]))
    iqu[1:] = qu
    cls = hp.anafast(iqu, lmax=lmax, pol=True)
    return cls[2]  # [TT, EE, BB, TE, EB, TB]


def _zero_sky(freqs, beams) -> BandSky:
    n = len(freqs)
    z = jnp.zeros((n, 2, NPIX))
    return BandSky(
        freqs_ghz=tuple(freqs),
        beam_fwhm_arcmin=tuple(beams),
        nside=NSIDE,
        lmax=LMAX,
        r_in=0.0,
        cmb_qu=z,
        fg_qu=z,
    )


# --- noise level matches the polarization white-noise spec -----------------


def test_noise_only_bb_matches_w_inv() -> None:
    """Q/U white noise at power w_inv gives a flat N_ℓ^{BB} ≈ w_inv."""
    w_inv = jnp.array([1.0e-4, 4.0e-4])
    sky = _zero_sky([30.0, 100.0], [30.0, 18.0])
    hit = jnp.ones(NPIX)
    maps = np.asarray(assemble_band_maps(sky, w_inv, hit, noise_key=jax.random.PRNGKey(0)))
    ells = np.arange(LMAX + 1)
    band = (ells >= 10) & (ells <= 120)
    for i, wv in enumerate([1.0e-4, 4.0e-4]):
        bb = _bb(maps[i], LMAX)
        np.testing.assert_allclose(np.mean(bb[band]), wv, rtol=0.05)


# --- CMB amplitude + beam ---------------------------------------------------


def test_cmb_band_bb_matches_theory() -> None:
    """Beam-deconvolved CMB-only BB matches C_ℓ^{BB}(r) within cosmic variance."""
    spectra = CMBSpectra()
    fwhm = 30.0
    r_in = 0.05
    sky = generate_band_sky(
        (100.0,),
        (fwhm,),
        spectra=spectra,
        r_in=r_in,
        nside=NSIDE,
        lmax=LMAX,
        fg_model=None,
        cmb_seed=0,
    )
    bb_meas = _bb(np.asarray(sky.cmb_qu[0]), LMAX)
    ells = np.arange(LMAX + 1)
    bl2 = np.asarray(beam_bl(jnp.asarray(ells, dtype=float), fwhm)) ** 2
    theory = np.asarray(spectra.cl_bb(jnp.asarray(ells, dtype=float), r_in))

    band = (ells >= 40) & (ells <= 110)
    deconv = (bb_meas / bl2)[band]
    # Summed bandpower integrates over ~1e4 modes -> few-% cosmic-variance scatter.
    np.testing.assert_allclose(deconv.sum(), theory[band].sum(), rtol=0.15)


# --- additivity of the component maps --------------------------------------


def test_total_bb_is_sum_of_components() -> None:
    """anafast(total) ≈ anafast(CMB) + anafast(noise) (cross terms subdominant)."""
    spectra = CMBSpectra()
    sky = generate_band_sky(
        (100.0,),
        (30.0,),
        spectra=spectra,
        r_in=0.05,
        nside=NSIDE,
        lmax=LMAX,
        fg_model=None,
        cmb_seed=1,
    )
    w_inv = jnp.array([1.0e-3])
    hit = jnp.ones(NPIX)
    total = np.asarray(assemble_band_maps(sky, w_inv, hit, noise_key=jax.random.PRNGKey(2)))[0]
    cmb_only = np.asarray(sky.cmb_qu[0])
    noise_only = total - cmb_only

    ells = np.arange(LMAX + 1)
    band = (ells >= 20) & (ells <= 120)
    bb_total = _bb(total, LMAX)[band].sum()
    bb_parts = (_bb(cmb_only, LMAX) + _bb(noise_only, LMAX))[band].sum()
    np.testing.assert_allclose(bb_total, bb_parts, rtol=0.10)


# --- differentiability in w_inv --------------------------------------------


def test_assemble_grad_wrt_w_inv_matches_fd() -> None:
    sky = _zero_sky([30.0, 100.0], [30.0, 18.0])
    hit = jnp.asarray(1.0 + 0.5 * np.random.default_rng(0).random(NPIX))
    key = jax.random.PRNGKey(5)
    w0 = jnp.array([2.0e-4, 5.0e-4])

    def power(scale):
        maps = assemble_band_maps(sky, scale * w0, hit, noise_key=key)
        return jnp.mean(maps**2)

    g = float(jax.grad(power)(1.0))
    assert np.isfinite(g) and g > 0
    eps = 1e-4
    fd = float((power(1.0 + eps) - power(1.0 - eps)) / (2 * eps))
    np.testing.assert_allclose(g, fd, rtol=1e-5)


# --- PySM foreground path --------------------------------------------------


@pytest.mark.slow
def test_generate_band_sky_with_pysm_foregrounds() -> None:
    pytest.importorskip("pysm3")
    spectra = CMBSpectra()
    nside, lmax = 32, 64
    freqs = (30.0, 100.0)
    beams = (40.0, 12.0)
    sky = generate_band_sky(
        freqs,
        beams,
        spectra=spectra,
        r_in=0.0,
        nside=nside,
        lmax=lmax,
        fg_model="d1s1",
        cmb_seed=0,
    )
    assert sky.fg_qu.shape == (2, 2, 12 * nside * nside)
    fg = np.asarray(sky.fg_qu)
    assert np.all(np.isfinite(fg))
    assert not np.allclose(fg, 0.0)
    # Synchrotron makes 30 GHz brighter than 100 GHz.
    bb30 = _bb(fg[0], lmax)
    bb100 = _bb(fg[1], lmax)
    ells = np.arange(lmax + 1)
    band = (ells >= 10) & (ells <= 50)
    assert bb30[band].sum() > bb100[band].sum()


@pytest.mark.slow
def test_pysm_fg_iqu_monochromatic_bandpass_matches_default() -> None:
    """A per-band single-point Bandpass reproduces the monochromatic FG maps."""
    pytest.importorskip("pysm3")
    nside = 16
    freqs = (30.0, 100.0)
    base = pysm_fg_iqu(freqs, "d1s1", nside, fg_seed=0)
    bps = [Bandpass.monochromatic(f) for f in freqs]
    mono = pysm_fg_iqu(freqs, "d1s1", nside, fg_seed=0, bandpasses=bps)
    np.testing.assert_allclose(mono, base, rtol=1e-10, atol=1e-10)


@pytest.mark.slow
def test_pysm_fg_iqu_tophat_changes_amplitude_but_stays_correlated() -> None:
    """A finite top-hat color-corrects the FG amplitude; the pattern stays correlated."""
    pytest.importorskip("pysm3")
    nside = 16
    freqs = (30.0, 100.0)
    base = pysm_fg_iqu(freqs, "d1s1", nside, fg_seed=0)
    bps = [Bandpass.tophat(f, 0.3) for f in freqs]
    bp_iqu = pysm_fg_iqu(freqs, "d1s1", nside, fg_seed=0, bandpasses=bps)
    assert np.all(np.isfinite(bp_iqu))
    assert not np.allclose(bp_iqu, base)
    # Band-averaging a nearly fixed SED is close to an overall rescaling.
    corr = np.corrcoef(bp_iqu[0, 1].ravel(), base[0, 1].ravel())[0, 1]
    assert corr > 0.99


# --- foreground seed reproducibility (common random numbers) ----------------
# The seed assignment is tested on the preset dicts without network; the maps are tested
# (slow) on an s6-only Sky, whose templates are small.


def test_seeded_component_config_seeds_only_realizations() -> None:
    """Only stochastic *Realization components get a `seeds` field injected."""
    pytest.importorskip("pysm3")
    from augr.compsep_sims import _seeded_component_config

    cfg = _seeded_component_config("d10s6", fg_seed=0)
    assert "seeds" in cfg["s6"]  # PowerLawRealization
    assert "seeds" not in cfg["d10"]  # ModifiedBlackBody is a fixed template

    for model in ("d1s1", "d10s5"):
        cfg_fixed = _seeded_component_config(model, fg_seed=0)
        assert all("seeds" not in c for c in cfg_fixed.values())


def test_seeded_component_config_seed_varies_with_fg_seed() -> None:
    pytest.importorskip("pysm3")
    from augr.compsep_sims import _seeded_component_config

    s0 = _seeded_component_config("d10s6", fg_seed=0)["s6"]["seeds"]
    s1 = _seeded_component_config("d10s6", fg_seed=1)["s6"]["seeds"]
    assert s0 != s1


def test_seeded_component_config_does_not_mutate_presets() -> None:
    """PySM's global PRESET_MODELS dict is not mutated."""
    pytest.importorskip("pysm3")
    from pysm3.sky import PRESET_MODELS

    from augr.compsep_sims import _seeded_component_config

    assert "seeds" not in PRESET_MODELS["s6"]
    _seeded_component_config("d10s6", fg_seed=0)
    assert "seeds" not in PRESET_MODELS["s6"]


def test_component_seeds_are_the_combined_presets_seeds() -> None:
    """Per-component generation reuses the seeds each component has in the combined preset,
    and no two components or skies share a seed."""
    pytest.importorskip("pysm3")
    from augr.compsep_sims import _component_seeds, _seeded_component_config

    seen = []
    for s in (0, 1, 2, 7, 123_456):
        cfg = _seeded_component_config("d11s6", s)
        assert cfg["d11"]["seeds"] == _component_seeds(s, 0)
        assert cfg["s6"]["seeds"] == _component_seeds(s, 1)
        seen += cfg["d11"]["seeds"] + cfg["s6"]["seeds"]
    assert len(set(seen)) == len(seen)


def test_cmb_draws_are_independent_between_fields_and_sims() -> None:
    """E, lensing B and tensor B of neighbouring seeds share no random numbers.

    Correlation of the whitened alms over 2,076 modes: |rho| is about 0.02 for independent draws
    and 1 for shared ones. Measured largest off-diagonal 0.05; gate 0.15.
    """
    lmax = 64
    flat = np.r_[0.0, 0.0, np.ones(lmax - 1)]

    class _Flat:  # unit spectra, so the alms are the whitened random numbers
        def cl_lensing(self, ells):
            return jnp.asarray(flat)

        cl_tensor_r1 = cl_lensing

    draws = []
    for seed in range(4):
        draws += [cmb_e_alm(jnp.asarray(flat), lmax, seed=seed),
                  *cmb_b_alm_split(_Flat(), 1.0, lmax, seed=seed)]
    x = np.stack([np.asarray(d) for d in draws])
    rho = np.abs(x @ x.conj().T) / np.linalg.norm(x, axis=1)[:, None] / np.linalg.norm(x, axis=1)
    off = rho[~np.eye(len(x), dtype=bool)]
    print(f"largest correlation {off.max():.3f}, rms {np.sqrt((off**2).mean()):.3f}")
    assert off.max() < 0.15


@pytest.mark.slow
def test_fg_components_sum_to_the_total_and_redraw_bitwise() -> None:
    """Components sum to ``_fg_eb_alm`` to 1e-14 of the largest alm (measured <= 2.2e-16).

    ``draw_realization`` per seed is bit-identical to building at that seed, which would
    fail for a wrong field order in ``_REALIZATION_FIELDS``.
    """
    pytest.importorskip("pysm3")
    from augr.compsep_sims import _fg_eb_alm, fg_eb_alm_components

    freqs, lmax, nside = (30.0, 95.0, 150.0, 220.0, 353.0), 24, 16
    comps = fg_eb_alm_components(freqs, "d1s1", lmax, nside, fg_seeds=[0])
    total = np.asarray(_fg_eb_alm(freqs, "d1s1", lmax, nside, fg_seed=0))
    assert comps.shape == (1, 2, len(freqs), 2, total.shape[-1])
    np.testing.assert_allclose(comps[0].sum(axis=0), total, rtol=0, atol=1e-14 * np.abs(total).max())

    seeds = [5, 6]
    drawn = fg_eb_alm_components(freqs, "d11s6", lmax, nside, fg_seeds=seeds)
    fresh = fg_eb_alm_components(freqs, "d11s6", lmax, nside, fg_seeds=[6])
    assert np.array_equal(drawn[1], fresh[0])
    assert not np.array_equal(drawn[0], drawn[1])
    total6 = np.asarray(_fg_eb_alm(freqs, "d11s6", lmax, nside, fg_seed=6))
    np.testing.assert_allclose(
        drawn[1].sum(axis=0), total6, rtol=0, atol=1e-14 * np.abs(total6).max())


@pytest.mark.slow
def test_co_lines_bandpass_matches_pysm() -> None:
    """The delta-line path reproduces PySM's own bandpass integration of ``co3`` to 1e-14
    (measured 3.7e-16) in I, Q, U.

    Bands: a line well inside (223 GHz), lines on soft edges (129, 268 GHz) and a hard
    top-hat (108 GHz). A band holding no line is exactly zero. PySM 3.4.2 calls
    ``np.trapz`` (removed in numpy 2.0), shimmed here for the reference only.
    """
    pysm3 = pytest.importorskip("pysm3")
    import pysm3.units as u
    from pysm3.sky import PRESET_MODELS

    from augr.compsep_sims import _emission_iqu_bandpass

    nside = 16
    ours_sky = pysm3.Sky(nside=nside, component_config={"co3": dict(PRESET_MODELS["co3"])})
    ref_sky = pysm3.Sky(nside=nside, component_config={"co3": dict(PRESET_MODELS["co3"])},
                        output_unit="uK_CMB")
    had_trapz = hasattr(np, "trapz")
    if not had_trapz:
        np.trapz = np.trapezoid  # noqa: NPY201  (shim PySM's removed call)
    try:
        for bp in (Bandpass.smooth_tophat(223.0, 0.25, n_quad=51, grid_half_width=0.25),
                   Bandpass.smooth_tophat(268.0, 0.25, n_quad=51, grid_half_width=0.25),
                   Bandpass.smooth_tophat(129.0, 0.25, n_quad=51, grid_half_width=0.25),
                   Bandpass.tophat(108.0, 0.25, n_quad=64)):
            ours = _emission_iqu_bandpass(ours_sky, bp, u)
            ref = ref_sky.get_emission(
                np.asarray(bp.nu_ghz) * u.GHz, weights=np.asarray(bp.weights)).value
            for i in range(3):
                assert np.abs(ref[i]).max() > 0
                np.testing.assert_allclose(ours[i], ref[i], rtol=0,
                                           atol=1e-14 * np.abs(ref[i]).max())
    finally:
        if not had_trapz:
            del np.trapz  # noqa: NPY201  (remove the shim)
    none = Bandpass.smooth_tophat(155.0, 0.25, n_quad=51, grid_half_width=0.25)
    assert not np.any(_emission_iqu_bandpass(ours_sky, none, u))


@pytest.mark.slow
def test_line_emission_without_a_bandpass_raises() -> None:
    """A sky with CO has no single-frequency value: band-centre evaluation raises."""
    pytest.importorskip("pysm3")
    with pytest.raises(ValueError, match="line emission"):
        pysm_fg_iqu((223.0,), "d1s1a2co3", 16)
    with pytest.raises(ValueError, match="line emission"):
        pysm_fg_iqu((223.0,), "d1s1a2co3", 16, bandpasses=[Bandpass.monochromatic(223.0)])


@pytest.mark.slow
def test_ame_co_components_sum_to_the_total() -> None:
    """``d1s1a2co3`` is static, splits into four components that sum to the total
    under a bandpass, and its CO component is exactly zero in a band with no line."""
    pytest.importorskip("pysm3")
    from augr.compsep_sims import _fg_eb_alm, fg_eb_alm_components

    assert fg_model_is_static("d1s1a2co3") and fg_model_is_static("d12s7a2co3")
    freqs, lmax, nside = (30.0, 155.0, 223.0), 24, 16
    bps = [Bandpass.smooth_tophat(f, 0.25, n_quad=51, grid_half_width=0.25) for f in freqs]
    comps = fg_eb_alm_components(freqs, "d1s1a2co3", lmax, nside, fg_seeds=[0], bandpasses=bps)
    total = np.asarray(_fg_eb_alm(freqs, "d1s1a2co3", lmax, nside, bandpasses=bps))
    assert comps.shape == (1, 4, len(freqs), 2, total.shape[-1])
    np.testing.assert_allclose(comps[0].sum(axis=0), total, rtol=0,
                               atol=1e-14 * np.abs(total).max())
    co = comps[0, 3]
    assert not np.any(co[0]) and not np.any(co[1]) and np.any(co[2])
    assert np.any(comps[0, 2, 0])  # AME is there at 30 GHz


@pytest.mark.slow
def test_s6_realization_reproducible_and_seed_varying() -> None:
    """s6 small scales are bit-identical at a fixed fg_seed and differ across seeds.

    PySM's preset default (seeds=None) draws them from entropy, so the seeds are injected.
    """
    pysm3 = pytest.importorskip("pysm3")
    import pysm3.units as u

    from augr.compsep_sims import _seeded_component_config

    nside = 16

    def synch_emission(seed: int) -> np.ndarray:
        cfg = {"s6": _seeded_component_config("d10s6", seed)["s6"]}
        sky = pysm3.Sky(nside=nside, component_config=cfg)
        return np.asarray(sky.get_emission(23.0 * u.GHz).value)

    a0 = synch_emission(0)
    a0_again = synch_emission(0)
    a1 = synch_emission(1)

    assert np.all(np.isfinite(a0))
    np.testing.assert_array_equal(a0, a0_again)
    assert not np.allclose(a0, a1)


# --- harmonic-sky reuse across apertures ------------------------------------
# harmonic_sky() builds the beam-independent CMB + FG alm once; beam_harmonic_sky()
# applies the beams and must be bit-identical to generating the sky at those beams.


def test_beam_harmonic_sky_matches_generate_band_sky_cmb_only() -> None:
    """Beaming a shared harmonic sky == fresh generate_band_sky, at two apertures."""
    spectra = CMBSpectra()
    freqs = (30.0, 100.0)
    hsky = harmonic_sky(
        freqs, spectra=spectra, r_in=0.01, nside=NSIDE, lmax=LMAX, fg_model=None, cmb_seed=7
    )
    for beams in [(40.0, 12.0), (20.0, 8.0)]:
        reused = beam_harmonic_sky(hsky, beams)
        fresh = generate_band_sky(
            freqs,
            beams,
            spectra=spectra,
            r_in=0.01,
            nside=NSIDE,
            lmax=LMAX,
            fg_model=None,
            cmb_seed=7,
        )
        np.testing.assert_array_equal(np.asarray(reused.cmb_qu), np.asarray(fresh.cmb_qu))
        np.testing.assert_array_equal(np.asarray(reused.fg_qu), np.asarray(fresh.fg_qu))
        assert np.allclose(np.asarray(reused.fg_qu), 0.0)


def test_beam_harmonic_sky_rejects_wrong_band_count() -> None:
    spectra = CMBSpectra()
    hsky = harmonic_sky(
        (30.0, 100.0), spectra=spectra, r_in=0.0, nside=NSIDE, lmax=LMAX, fg_model=None
    )
    with pytest.raises(ValueError, match="bands"):
        beam_harmonic_sky(hsky, (40.0, 12.0, 5.0))


@pytest.mark.slow
def test_beam_harmonic_sky_matches_generate_band_sky_with_fg() -> None:
    """As the CMB-only test, with d1s1 foregrounds."""
    pytest.importorskip("pysm3")
    spectra = CMBSpectra()
    nside, lmax = 32, 64
    freqs = (30.0, 100.0)
    hsky = harmonic_sky(
        freqs, spectra=spectra, r_in=0.0, nside=nside, lmax=lmax, fg_model="d1s1", cmb_seed=3
    )
    for beams in [(40.0, 12.0), (25.0, 9.0)]:
        reused = beam_harmonic_sky(hsky, beams)
        fresh = generate_band_sky(
            freqs,
            beams,
            spectra=spectra,
            r_in=0.0,
            nside=nside,
            lmax=lmax,
            fg_model="d1s1",
            cmb_seed=3,
        )
        np.testing.assert_array_equal(np.asarray(reused.fg_qu), np.asarray(fresh.fg_qu))
        np.testing.assert_array_equal(np.asarray(reused.cmb_qu), np.asarray(fresh.cmb_qu))


@pytest.mark.slow
def test_static_fg_matches_per_seed_generation_and_refuses_stochastic() -> None:
    """Fixed-template presets ignore ``fg_seed``, so ``static_fg_eb_alm`` equals the foreground
    generated at any seed bitwise; stochastic presets are refused."""
    pytest.importorskip("pysm3")
    from augr.compsep_sims import _fg_eb_alm

    assert fg_model_is_static("d1s1") and fg_model_is_static("d10s5")
    assert not fg_model_is_static("d10s6") and not fg_model_is_static("s6")

    nside, lmax, freqs = 16, 24, (30.0, 150.0)
    once = static_fg_eb_alm(freqs, "d10s5", lmax, nside)
    np.testing.assert_array_equal(
        np.asarray(once), np.asarray(_fg_eb_alm(freqs, "d10s5", lmax, nside, fg_seed=12345))
    )
    with pytest.raises(ValueError, match="stochastic"):
        static_fg_eb_alm(freqs, "d10s6", lmax, nside)


# --- lensing/tensor split + lens_scale ---------------------------------------
# The split lets delensing rescale the sims' lensing B in-trace
# (mc_cutsky_cov_traced(cl_bb_res=...)) without touching the tensor signal.


def test_cmb_b_alm_split_reproduces_unsplit_at_r0() -> None:
    """At r=0 the lensing component equals the un-split draw bitwise and the tensor is zero."""
    sp = CMBSpectra()
    b_lens, b_tens = cmb_b_alm_split(sp, 0.0, LMAX, seed=3)
    np.testing.assert_array_equal(np.asarray(b_lens), np.asarray(cmb_b_alm(sp, 0.0, LMAX, seed=3)))
    assert float(jnp.max(jnp.abs(b_tens))) == 0.0


def test_cmb_b_alm_split_tensor_scales_as_sqrt_r() -> None:
    """The tensor component is one realization scaled by sqrt(r): 4x r gives 2x alm."""
    sp = CMBSpectra()
    _l1, t1 = cmb_b_alm_split(sp, 0.01, LMAX, seed=5)
    _l4, t4 = cmb_b_alm_split(sp, 0.04, LMAX, seed=5)
    np.testing.assert_allclose(np.asarray(t4), 2.0 * np.asarray(t1), rtol=1e-12)


def test_cmb_b_alm_split_components_are_independent_fields() -> None:
    """Lensing and tensor B are independent realizations (|correlation| < 0.2); correlated
    draws would give the wrong sample covariance."""
    sp = CMBSpectra()
    b_lens, b_tens = cmb_b_alm_split(sp, 0.1, LMAX, seed=7)
    x, y = np.asarray(b_lens), np.asarray(b_tens)
    corr = np.abs(np.vdot(x, y)) / np.sqrt(np.vdot(x, x).real * np.vdot(y, y).real)
    assert corr < 0.2, f"lensing/tensor correlation {corr:.3f} -- expected independent draws"


def test_harmonic_sky_split_lensing_totals_match_at_r0() -> None:
    """split_lensing=True leaves the r=0 realization bitwise unchanged."""
    kw = dict(spectra=CMBSpectra(), r_in=0.0, nside=NSIDE, lmax=LMAX, fg_model=None)
    plain = harmonic_sky((90.0, 150.0), cmb_seed=2, **kw)
    split = harmonic_sky((90.0, 150.0), cmb_seed=2, split_lensing=True, **kw)
    np.testing.assert_array_equal(np.asarray(split.cmb_b_alm), np.asarray(plain.cmb_b_alm))
    np.testing.assert_array_equal(
        np.asarray(split.cmb_b_lens_alm), np.asarray(plain.cmb_b_alm)
    )


def test_lens_scale_one_is_bitwise_identity() -> None:
    """lens_scale=1 changes nothing, bitwise."""
    hs = harmonic_sky(
        (90.0, 150.0), spectra=CMBSpectra(), r_in=0.05, nside=NSIDE, lmax=LMAX,
        fg_model=None, split_lensing=True,
    )
    base = beam_harmonic_sky(hs, (30.0, 30.0))
    same = beam_harmonic_sky(hs, (30.0, 30.0), lens_scale=jnp.ones(LMAX + 1))
    np.testing.assert_array_equal(np.asarray(same.cmb_qu), np.asarray(base.cmb_qu))


def test_lens_scale_zero_leaves_exactly_the_tensor_signal() -> None:
    """lens_scale=0 removes the lensing B and leaves the tensor B: equal to beaming the
    tensor alm directly, to 1e-10."""
    r_in = 0.05
    hs = harmonic_sky(
        (90.0, 150.0), spectra=CMBSpectra(), r_in=r_in, nside=NSIDE, lmax=LMAX,
        fg_model=None, split_lensing=True,
    )
    delensed = beam_harmonic_sky(hs, (30.0, 30.0), lens_scale=jnp.zeros(LMAX + 1))
    expected = cmb_band_qu(
        hs.cmb_b_alm - hs.cmb_b_lens_alm, (30.0, 30.0), LMAX, NSIDE, e_alm=hs.cmb_e_alm
    )
    np.testing.assert_allclose(
        np.asarray(delensed.cmb_qu), np.asarray(expected), rtol=1e-10, atol=1e-14
    )


def test_lens_scale_without_split_raises() -> None:
    """Without the split, lens_scale would rescale the tensor signal too, so it raises."""
    hs = harmonic_sky(
        (90.0, 150.0), spectra=CMBSpectra(), r_in=0.05, nside=NSIDE, lmax=LMAX,
        fg_model=None,
    )
    with pytest.raises(ValueError, match="split_lensing=True"):
        beam_harmonic_sky(hs, (30.0, 30.0), lens_scale=jnp.ones(LMAX + 1))


def test_lens_scale_is_differentiable() -> None:
    """The gradient of the map power in lens_scale matches the closed form to 1e-8."""
    hs = harmonic_sky(
        (90.0, 150.0), spectra=CMBSpectra(), r_in=0.0, nside=NSIDE, lmax=LMAX,
        fg_model=None, split_lensing=True,
    )

    def power(a):
        sky = beam_harmonic_sky(hs, (30.0, 30.0), lens_scale=a * jnp.ones(LMAX + 1))
        return jnp.mean(sky.cmb_qu**2)

    g = float(jax.grad(power)(0.5))
    # power = a^2 * const at r=0 and E=0, where lensing is the only signal.
    np.testing.assert_allclose(g, 2.0 * 0.5 * float(power(1.0)), rtol=1e-8)


def test_ame_only_presets_are_static_and_extend_their_base_sky() -> None:
    """``d10s5a2`` / ``d12s7a2`` are their base skies plus a2 only (no CO), and static."""
    pytest.importorskip("pysm3")
    from augr.compsep_sims import _FG_PRESETS

    for base in ("d10s5", "d12s7"):
        assert _FG_PRESETS[base + "a2"] == (*_FG_PRESETS[base], "a2")
        assert fg_model_is_static(base + "a2")
