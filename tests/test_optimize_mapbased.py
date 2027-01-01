"""Tests of augr.optimize_mapbased, the differentiable map-based sigma(r)
(``white_noise_power_continuous`` -> ``mc_cutsky_cov_traced`` -> ``sigma_r_from_external_cov``),
and of the delensing and residual legs of ``mc_cutsky_cov_traced``.

Gradients are checked against finite differences with common random numbers, so both see
the same sims. The module needs jht (the [masking] extra) and ducc0.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("jht")
pytest.importorskip("ducc0")

import jax
import jax.numpy as jnp

from augr import masking as mk
from augr.cleaning import nilc_cleaner
from augr.config import cleaned_map_instrument, simple_probe
from augr.delensing import load_lensing_spectra
from augr.foregrounds import NullForegroundModel
from augr.instrument import white_noise_power
from augr.optimize import make_optimization_context, sigma_r_from_external_cov
from augr.optimize_mapbased import (
    sigma_r_from_beam_design,
    sigma_r_from_noise_design,
    w_inv_from_noise_design,
)
from augr.signal import SignalModel
from augr.spectra import CMBSpectra
from augr.spectrum_stages import make_cutsky_mc_context, mc_cutsky_cov_traced

FREQS = (90.0, 150.0, 220.0)
BEAMS = (40.0, 30.0, 20.0)
# Fiducial noise design per band: detector counts, NETs [uK.sqrt(s)], efficiencies. It
# gives w_inv near the W_INV of test_spectrum_stages.
N_DET = (200.0, 400.0, 200.0)
NET = (60.0, 50.0, 80.0)
ETA = (0.5, 0.5, 0.5)
MISSION_YEARS = 4.0


# --- fast --------------------------------------------------------------------


def test_w_inv_matches_channel_white_noise_power() -> None:
    """w_inv_from_noise_design over a preset's channels equals the per-channel
    white_noise_power to 1e-12."""
    inst = simple_probe()
    years, f_sky = 5.0, 0.7
    n_det = jnp.array([float(ch.n_detectors) for ch in inst.channels])
    net = jnp.array([ch.net_per_detector for ch in inst.channels])
    eta = jnp.array([ch.efficiency.total for ch in inst.channels])

    got = w_inv_from_noise_design(n_det, net, eta, years, f_sky)
    expected = jnp.array([white_noise_power(ch, years, f_sky) for ch in inst.channels])

    np.testing.assert_allclose(np.asarray(got), np.asarray(expected), rtol=1e-12)


def test_w_inv_broadcasts_scalars() -> None:
    """Scalar efficiency broadcasts against per-band n_det / net."""
    n_det = jnp.array([100.0, 200.0, 300.0])
    net = jnp.array([50.0, 60.0, 70.0])
    out_scalar_eta = w_inv_from_noise_design(n_det, net, 0.5, 4.0, 0.6)
    out_array_eta = w_inv_from_noise_design(n_det, net, jnp.full(3, 0.5), 4.0, 0.6)
    assert out_scalar_eta.shape == (3,)
    np.testing.assert_allclose(np.asarray(out_scalar_eta), np.asarray(out_array_eta))


# --- shared slow setup -------------------------------------------------------


def _priors(lmax):
    ls = load_lensing_spectra()
    cl_ee = jnp.clip(ls.cl_ee_len[: lmax + 1], 0.0, None)
    cl_bb = jnp.clip(ls.cl_bb_len[: lmax + 1], 0.0, None)
    return cl_ee, cl_bb


def _bin_matrix(ell_min, ell_max, delta_ell, ell_per_bin_below, f_sky=0.6):
    sm = SignalModel(
        instrument=cleaned_map_instrument(f_sky=f_sky),
        foreground_model=NullForegroundModel(),
        cmb_spectra=CMBSpectra(),
        ell_min=ell_min,
        ell_max=ell_max,
        delta_ell=delta_ell,
        ell_per_bin_below=ell_per_bin_below,
    )
    return jnp.asarray(sm.bin_matrix)


def _setup(n_sims, *, nside=16, lmax=24, ell_max=24, delta_ell=8, ell_per_bin_below=2,
           split_lensing=False):
    """(mc_ctx, opt_ctx, cleaner) for a small CMB-only config."""
    cl_ee, cl_bb = _priors(lmax)
    bm = _bin_matrix(2, ell_max, delta_ell, ell_per_bin_below)
    true_b = mk.bin_spectrum(
        jnp.clip(CMBSpectra().cl_bb(jnp.arange(lmax + 1, dtype=float), 0.0), 0.0, None), bm, 2
    )
    cleaner = nilc_cleaner(clean_e=True)
    # Sets the context's var_pix_ref; the driver recomputes w_inv from the design.
    w_inv_fid = np.asarray(
        w_inv_from_noise_design(
            jnp.asarray(N_DET), jnp.asarray(NET), jnp.asarray(ETA), MISSION_YEARS, 0.6
        )
    )
    mc_ctx = make_cutsky_mc_context(
        cleaner=cleaner,
        freqs_ghz=FREQS,
        beam_fwhm_arcmin=BEAMS,
        w_inv=w_inv_fid,
        nside=nside,
        lmax=lmax,
        mask=mk.galactic_mask(nside, 0.6),
        cl_ee=cl_ee,
        cl_bb_prior_unbeamed=cl_bb,
        bin_matrix=bm,
        ell_min=2,
        true_bb_binned=true_b,
        n_sims=n_sims,
        base_seed=0,
        fg_model=None,
        r_in=0.0,
        split_lensing=split_lensing,
    )
    opt_ctx = make_optimization_context(
        cleaned_map_instrument(f_sky=0.6),
        NullForegroundModel(),
        CMBSpectra(),
        {"r": 0.0, "A_lens": 1.0},
        priors={},
        fixed_params=[],
        ell_min=2,
        ell_max=ell_max,
        delta_ell=delta_ell,
        ell_per_bin_below=ell_per_bin_below,
    )
    return mc_ctx, opt_ctx, cleaner


# --- slow: driver consistency + end-to-end gradient --------------------------


@pytest.mark.slow
def test_driver_matches_raw_w_inv_path() -> None:
    """sigma_r_from_noise_design equals the explicit w_inv -> covariance -> sigma(r)
    composition to 1e-12."""
    mc_ctx, opt_ctx, cleaner = _setup(12)
    n_det = jnp.asarray(N_DET)
    net = jnp.asarray(NET)
    eta = jnp.asarray(ETA)

    s_driver = float(
        sigma_r_from_noise_design(
            n_det,
            net,
            eta,
            MISSION_YEARS,
            mc_ctx=mc_ctx,
            opt_ctx=opt_ctx,
            cleaner=cleaner,
        )
    )

    w_inv = w_inv_from_noise_design(n_det, net, eta, MISSION_YEARS, mc_ctx.f_sky)
    cov = mc_cutsky_cov_traced(w_inv, mc_ctx, cleaner).covariance
    s_raw = float(sigma_r_from_external_cov(cov, opt_ctx))

    assert np.isfinite(s_driver) and s_driver > 0
    np.testing.assert_allclose(s_driver, s_raw, rtol=1e-12)


@pytest.mark.slow
def test_noise_design_grad_finite_and_fd_matched() -> None:
    """The gradient of map-based sigma(r) in n_det, net, eta and mission_years is finite, and
    matches central differences to 5% for the first NET and for mission_years."""
    mc_ctx, opt_ctx, cleaner = _setup(12)
    n_det = jnp.asarray(N_DET)
    net = jnp.asarray(NET)
    eta = jnp.asarray(ETA)
    years = MISSION_YEARS

    def loss(nd, ne, et, yr):
        return sigma_r_from_noise_design(
            nd, ne, et, yr, mc_ctx=mc_ctx, opt_ctx=opt_ctx, cleaner=cleaner
        )

    s0 = float(loss(n_det, net, eta, years))
    assert np.isfinite(s0) and s0 > 0

    g_ndet, g_net, g_eta, g_years = jax.grad(loss, argnums=(0, 1, 2, 3))(n_det, net, eta, years)
    for g in (g_ndet, g_net, g_eta):
        assert bool(jnp.all(jnp.isfinite(g)))
    assert np.isfinite(float(g_years))

    h_net = 0.05 * float(net[0])
    g_fd_net0 = (
        float(loss(n_det, net.at[0].add(h_net), eta, years))
        - float(loss(n_det, net.at[0].add(-h_net), eta, years))
    ) / (2 * h_net)
    np.testing.assert_allclose(float(g_net[0]), g_fd_net0, rtol=0.05)

    h_yr = 0.05 * years
    g_fd_years = (
        float(loss(n_det, net, eta, years + h_yr)) - float(loss(n_det, net, eta, years - h_yr))
    ) / (2 * h_yr)
    np.testing.assert_allclose(float(g_years), g_fd_years, rtol=0.05)


@pytest.mark.slow
def test_beam_design_grad_finite_and_fd_matched() -> None:
    """The gradient of map-based sigma(r) in the per-band FWHM and beam shape exponent ``p``
    matches central differences to 5%. At the context's beams (p = 1) the value equals the
    fixed-beam path to 1e-9."""
    mc_ctx, opt_ctx, cleaner = _setup(12)
    w_inv = w_inv_from_noise_design(
        jnp.asarray(N_DET), jnp.asarray(NET), jnp.asarray(ETA), MISSION_YEARS, mc_ctx.f_sky
    )
    fwhm = jnp.asarray(BEAMS)
    p = jnp.ones(len(BEAMS))

    def loss(bf, bp):
        return sigma_r_from_beam_design(
            bf, bp, w_inv=w_inv, mc_ctx=mc_ctx, opt_ctx=opt_ctx, cleaner=cleaner
        )

    s0 = float(loss(fwhm, p))
    assert np.isfinite(s0) and s0 > 0

    cov_ref = mc_cutsky_cov_traced(w_inv, mc_ctx, cleaner).covariance
    s_ref = float(sigma_r_from_external_cov(cov_ref, opt_ctx))
    np.testing.assert_allclose(s0, s_ref, rtol=1e-9)

    g_fwhm, g_p = jax.grad(loss, argnums=(0, 1))(fwhm, p)
    assert bool(jnp.all(jnp.isfinite(g_fwhm)))
    assert bool(jnp.all(jnp.isfinite(g_p)))

    h = 0.05 * float(fwhm[0])
    g_fd_fwhm0 = (float(loss(fwhm.at[0].add(h), p)) - float(loss(fwhm.at[0].add(-h), p))) / (2 * h)
    np.testing.assert_allclose(float(g_fwhm[0]), g_fd_fwhm0, rtol=0.05)

    hp = 0.05
    g_fd_p0 = (float(loss(fwhm, p.at[0].add(hp))) - float(loss(fwhm, p.at[0].add(-hp)))) / (2 * hp)
    np.testing.assert_allclose(float(g_p[0]), g_fd_p0, rtol=0.05)


@pytest.mark.slow
def test_noise_design_value_and_grad_jit_matches_eager() -> None:
    """jit(value_and_grad) reproduces the eager value to 1e-6 and the gradient to 1e-4, which
    allows for the ~1e-5 jit-vs-eager rounding difference."""
    mc_ctx, opt_ctx, cleaner = _setup(12)
    n_det = jnp.asarray(N_DET)
    net = jnp.asarray(NET)
    eta = jnp.asarray(ETA)
    years = MISSION_YEARS

    def loss(nd, ne, et, yr):
        return sigma_r_from_noise_design(
            nd, ne, et, yr, mc_ctx=mc_ctx, opt_ctx=opt_ctx, cleaner=cleaner
        )

    vg = jax.value_and_grad(loss, argnums=(0, 1, 2, 3))
    v_e, g_e = vg(n_det, net, eta, years)
    v_j, g_j = jax.jit(vg)(n_det, net, eta, years)

    np.testing.assert_allclose(float(v_j), float(v_e), rtol=1e-6)
    # Relative L2 norm of the whole vector: components near zero (~1e-7) are dominated by
    # rounding, so a per-component rtol would fail on noise.
    g_e_vec = np.concatenate([np.asarray(g).ravel() for g in (*g_e[:3], jnp.atleast_1d(g_e[3]))])
    g_j_vec = np.concatenate([np.asarray(g).ravel() for g in (*g_j[:3], jnp.atleast_1d(g_j[3]))])
    rel_l2 = float(np.linalg.norm(g_j_vec - g_e_vec) / np.linalg.norm(g_e_vec))
    assert rel_l2 < 1e-4, f"jit-vs-eager design-gradient rel-L2 = {rel_l2:.2e}"


# --- delensing: cl_bb_res= rescales the sims' lensing B to the residual spectrum ---


@pytest.mark.slow
def test_delens_off_is_bitwise_identical_to_the_unsplit_context() -> None:
    """At r_in = 0, split_lensing=True with no residual spectrum reproduces the plain
    context's bandpowers and covariance bitwise."""
    plain_ctx, _opt, cleaner = _setup(6)
    split_ctx, _opt2, _c2 = _setup(6, split_lensing=True)
    w_inv = w_inv_from_noise_design(
        jnp.asarray(N_DET), jnp.asarray(NET), jnp.asarray(ETA), MISSION_YEARS, 0.6
    )
    a = mc_cutsky_cov_traced(w_inv, plain_ctx, cleaner)
    b = mc_cutsky_cov_traced(w_inv, split_ctx, cleaner)
    np.testing.assert_array_equal(
        np.asarray(a.mean_bandpower), np.asarray(b.mean_bandpower)
    )
    np.testing.assert_array_equal(np.asarray(a.covariance), np.asarray(b.covariance))


@pytest.mark.slow
def test_delens_residual_scales_the_lensing_bandpower_exactly() -> None:
    """The bandpower is exactly quadratic in the alm rescale s = sqrt(C_res / C_lens).

    The map is lensing + noise, so ``b(s) = s^2 L + N + 2 s X`` with ``X`` the
    lensing-noise cross term, a few percent at finite n_sims. The quadratic solved from
    s = 0, 1/2, 1 predicts s = 3/4 to 1e-10, which fixes the amplitude convention.
    """
    split_ctx, opt_ctx, cleaner = _setup(6, split_lensing=True)
    w_inv = w_inv_from_noise_design(
        jnp.asarray(N_DET), jnp.asarray(NET), jnp.asarray(ETA), MISSION_YEARS, 0.6
    )
    ells = jnp.arange(25, dtype=float)
    full = jnp.clip(CMBSpectra().cl_bb(ells, 0.0), 0.0, None)

    def bandpower(s):
        traced = mc_cutsky_cov_traced(
            w_inv, split_ctx, cleaner, cl_bb_res=(s**2) * full, cl_bb_res_ells=ells
        )
        return np.asarray(traced.mean_bandpower)

    b0, b_half, b1 = bandpower(0.0), bandpower(0.5), bandpower(1.0)
    # Solve b(s) = N + 2 X s + L s^2 on {0, 1/2, 1}.
    n_term = b0
    l_term = 2.0 * b1 + 2.0 * n_term - 4.0 * b_half
    x_term = 0.5 * (b1 - n_term - l_term)
    s = 0.75
    predicted = n_term + 2.0 * x_term * s + l_term * s**2
    np.testing.assert_allclose(bandpower(s), predicted, rtol=1e-10)

    assert np.all(l_term > 0.0)
    assert np.all(np.abs(x_term) < 0.25 * l_term)

    # Less residual lensing -> better sigma(r).
    quarter = mc_cutsky_cov_traced(
        w_inv, split_ctx, cleaner, cl_bb_res=0.25 * full, cl_bb_res_ells=ells
    )
    base = mc_cutsky_cov_traced(w_inv, split_ctx, cleaner)
    assert float(sigma_r_from_external_cov(quarter.covariance, opt_ctx)) < float(
        sigma_r_from_external_cov(base.covariance, opt_ctx)
    )


@pytest.mark.slow
def test_delens_residual_is_differentiable() -> None:
    """d sigma(r) / d(residual lensing amplitude) is positive and matches a central
    difference to 5%."""
    split_ctx, opt_ctx, cleaner = _setup(6, split_lensing=True)
    w_inv = w_inv_from_noise_design(
        jnp.asarray(N_DET), jnp.asarray(NET), jnp.asarray(ETA), MISSION_YEARS, 0.6
    )
    ells = jnp.arange(25, dtype=float)
    full = jnp.clip(CMBSpectra().cl_bb(ells, 0.0), 0.0, None)

    def sigma_r_of(a):
        traced = mc_cutsky_cov_traced(
            w_inv, split_ctx, cleaner, cl_bb_res=a * full, cl_bb_res_ells=ells
        )
        return sigma_r_from_external_cov(traced.covariance, opt_ctx)

    a0 = 0.5
    g = float(jax.grad(sigma_r_of)(a0))
    assert np.isfinite(g) and g > 0.0  # more residual lensing -> worse sigma(r)
    h = 0.05
    fd = float((sigma_r_of(a0 + h) - sigma_r_of(a0 - h)) / (2 * h))
    np.testing.assert_allclose(g, fd, rtol=0.05)


@pytest.mark.slow
def test_delens_residual_needs_a_split_context() -> None:
    """A residual lensing spectrum with an unsplit ensemble raises."""
    plain_ctx, _opt, cleaner = _setup(4)
    w_inv = w_inv_from_noise_design(
        jnp.asarray(N_DET), jnp.asarray(NET), jnp.asarray(ETA), MISSION_YEARS, 0.6
    )
    ells = jnp.arange(25, dtype=float)
    with pytest.raises(ValueError, match="split_lensing=True"):
        mc_cutsky_cov_traced(
            w_inv, plain_ctx, cleaner,
            cl_bb_res=jnp.ones_like(ells), cl_bb_res_ells=ells,
        )


@pytest.mark.slow
def test_fg_residual_leg_is_exactly_zero_without_foregrounds() -> None:
    """Without foregrounds the residual leg (the cleaner's weights applied to the foreground
    maps) is exactly zero, and requesting it leaves the bandpowers bitwise unchanged."""
    mc_ctx, _opt, cleaner = _setup(6)  # 6 sims clears the Hartlap floor
    w_inv = w_inv_from_noise_design(
        jnp.asarray(N_DET), jnp.asarray(NET), jnp.asarray(ETA), MISSION_YEARS, 0.6
    )
    off = mc_cutsky_cov_traced(w_inv, mc_ctx, cleaner)
    on = mc_cutsky_cov_traced(w_inv, mc_ctx, cleaner, fg_residual=True)
    assert off.fg_residual_bandpower is None
    np.testing.assert_array_equal(np.asarray(on.fg_residual_bandpower), 0.0)
    np.testing.assert_array_equal(
        np.asarray(on.mean_bandpower), np.asarray(off.mean_bandpower)
    )


# --- residual="unmodelled": the blind ILC's chance-correlation loss ----------------


def _chance_setup(n_band, n_sims, base_seed=0, nside=16, lmax=24):
    """(ctx, cleaner, w_inv, true_b): MASTER context of CMB + noise, no foregrounds, with
    ``n_band`` bands of equal beam and noise."""
    cl_ee, cl_bb = _priors(lmax)
    bm = _bin_matrix(2, lmax, 8, 2)
    true_b = mk.bin_spectrum(
        jnp.clip(CMBSpectra().cl_bb(jnp.arange(lmax + 1, dtype=float), 0.0), 0.0, None), bm, 2
    )
    freqs = tuple(float(f) for f in np.geomspace(60.0, 300.0, n_band))
    w_inv = w_inv_from_noise_design(
        jnp.full(n_band, 300.0), jnp.full(n_band, 50.0), jnp.full(n_band, 0.5), 4.0, 0.6
    )
    cleaner = nilc_cleaner(clean_e=False, ridge=1e-18)
    ctx = make_cutsky_mc_context(
        cleaner=cleaner, freqs_ghz=freqs, beam_fwhm_arcmin=(30.0,) * n_band,
        w_inv=np.asarray(w_inv), nside=nside, lmax=lmax, mask=mk.galactic_mask(nside, 0.6),
        cl_ee=cl_ee, cl_bb_prior_unbeamed=cl_bb, bin_matrix=bm, ell_min=2,
        true_bb_binned=true_b, n_sims=n_sims, base_seed=base_seed, fg_model=None, r_in=0.0,
    )
    return ctx, cleaner, w_inv, true_b


def test_unmodelled_residual_matches_an_independent_per_sim_split() -> None:
    """unmodelled equals mean(C_full - C(cmb) - C(noise)) to 1e-10, with each sim rebuilt here
    from the public functions (beam, assemble, clean, project, MASTER).

    Without foregrounds the residual leg is exactly zero and the whole unmodelled bandpower
    is the chance term.
    """
    from augr.instrument import beam_bl
    from augr.pseudo_cl_jax import MasterBBJax
    from augr.spectrum_stages import assemble_band_maps, beam_harmonic_sky

    ctx, cleaner, w_inv, _ = _chance_setup(4, 6)
    tr = mc_cutsky_cov_traced(w_inv, ctx, cleaner, fg_residual=True, residual="unmodelled")
    np.testing.assert_array_equal(np.asarray(tr.fg_residual_bandpower), 0.0)
    np.testing.assert_array_equal(np.asarray(tr.chance_bandpower),
                                  np.asarray(tr.unmodelled_bandpower))

    ells = jnp.arange(ctx.lmax + 1, dtype=float)
    master = MasterBBJax.build(
        ctx.mask, bin_edges=ctx.master_bin_edges, nside=ctx.nside, lmax=ctx.lmax,
        lmax_mask=ctx.lmax_mask, beam_bl=beam_bl(ells, min(ctx.beam_fwhm_arcmin)),
    )
    split = []
    for i in range(ctx.n_sims):
        hsky = jax.tree_util.tree_map(lambda x, i=i: x[i], ctx.harmonic_skies)
        sky = beam_harmonic_sky(hsky, ctx.beam_fwhm_arcmin, ctx.beam_shape_p,
                                beam_fwhm_ref=ctx.beam_fwhm_arcmin)
        total = assemble_band_maps(sky, w_inv, ctx.hit_map, noise_key=ctx.noise_keys[i])
        res = cleaner(total, ctx.beam_fwhm_arcmin, ctx.beam_shape_p, lmax=ctx.lmax,
                      nside=ctx.nside)
        full = master.bb_from_b_alm(res.cleaned_b_alm)
        c_cmb = master.bb_from_b_alm(res.project(sky.cmb_qu))
        c_noise = master.bb_from_b_alm(res.project(total - sky.cmb_qu))
        split.append(np.asarray(full - c_cmb - c_noise))
    np.testing.assert_allclose(np.asarray(tr.unmodelled_bandpower), np.mean(split, axis=0),
                               rtol=1e-10, atol=0.0)
    np.testing.assert_allclose(np.asarray(tr.mean_bandpower),
                               np.asarray(mc_cutsky_cov_traced(w_inv, ctx, cleaner).mean_bandpower),
                               rtol=0.0, atol=0.0)


def test_residual_fg_default_is_unchanged() -> None:
    """residual defaults to 'fg', which carries no unmodelled fields; an unknown value, and
    'unmodelled' off the MASTER branch, raise."""
    ctx, cleaner, w_inv, _ = _chance_setup(3, 6)
    legacy = mc_cutsky_cov_traced(w_inv, ctx, cleaner, fg_residual=True)
    explicit = mc_cutsky_cov_traced(w_inv, ctx, cleaner, fg_residual=True, residual="fg")
    for a in ("covariance", "mean_bandpower", "fg_residual_bandpower"):
        np.testing.assert_array_equal(np.asarray(getattr(legacy, a)),
                                      np.asarray(getattr(explicit, a)))
    assert legacy.unmodelled_bandpower is None and legacy.chance_bandpower is None
    with pytest.raises(ValueError, match="residual must be"):
        mc_cutsky_cov_traced(w_inv, ctx, cleaner, fg_residual=True, residual="total")
    import dataclasses

    with pytest.raises(NotImplementedError, match="MASTER branch only"):
        mc_cutsky_cov_traced(w_inv, dataclasses.replace(ctx, estimator="wiener"), cleaner,
                             fg_residual=True, residual="unmodelled")


def test_chance_loss_is_negative_and_grows_with_band_count() -> None:
    """The ILC's chance-correlation loss at the lowest bin is negative and scales with
    the band count, ~(n_band - 1) / n_modes.

    Measured over four 64-sim ensembles: chance / C_true at bin 0 is -0.05 +/- 0.03 at 3
    bands and -0.24 +/- 0.02 at 12, a difference of 0.194 +/- 0.027. The 0.08 threshold is
    ~4 sd below that and ~3 sd above zero.
    """
    loss = {}
    for n_band in (3, 12):
        ctx, cleaner, w_inv, true_b = _chance_setup(n_band, 64, base_seed=10_000)
        tr = mc_cutsky_cov_traced(w_inv, ctx, cleaner, fg_residual=True, residual="unmodelled")
        loss[n_band] = float(tr.chance_bandpower[0] / true_b[0])
    assert loss[12] < -0.1
    assert loss[3] - loss[12] > 0.08
