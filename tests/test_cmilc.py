"""Tests of augr.cmilc: the constrained solve ``Aᵀw = e``, the moment SED columns (against
``augr.units``), active-channel degradation, and the foreground residual against blind NILC.

Tests on PySM skies (network download) and gradients through the SHT are ``slow``. The
module needs ducc0 (the [compsep] extra).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("ducc0")

from augr import units
from augr.bandpass import Bandpass
from augr.cmilc import (
    CMILC06_MOMENTS,
    CMILC08_MOMENTS,
    _cilc_weights_from_cov,
    _global_cilc_weights,
    cmilc_clean,
    moment_sed_vectors,
)
from augr.compsep_sims import assemble_band_maps, generate_band_sky
from augr.gnilc import alm2cl
from augr.nilc import _ilc_weights_from_cov, nilc_clean
from augr.nilc_forecast import nilc_spectra
from augr.spectra import CMBSpectra

# Wide 8-band config: cMILC08 (6 constraints) keeps 2 DoF for the variance minimization.
FREQS = (30.0, 45.0, 95.0, 150.0, 220.0, 280.0, 353.0, 402.0)
BEAMS = (72.0, 52.0, 28.0, 20.0, 14.0, 12.0, 10.0, 9.0)
W_INV = jnp.array([2.0e-4, 1.2e-4, 5.0e-5, 5.0e-5, 8.0e-5, 1.5e-4, 4.0e-4, 6.0e-4])


def _sim(nside: int, lmax: int, *, seed: int = 1, r_in: float = 0.0, fg_model=None):
    """Beamed sky + total and noise map sets ``(n_band, 2, npix)``."""
    sky = generate_band_sky(
        FREQS,
        BEAMS,
        spectra=CMBSpectra(),
        r_in=r_in,
        nside=nside,
        lmax=lmax,
        fg_model=fg_model,
        cmb_seed=seed,
    )
    hit = jnp.ones(12 * nside * nside)
    total = assemble_band_maps(sky, W_INV, hit, noise_key=jax.random.PRNGKey(seed))
    noise = total - sky.cmb_qu - sky.fg_qu
    return sky, total, noise


# ---------------------------------------------------------------------------
# Bandpass color correction of the moment SED columns
# ---------------------------------------------------------------------------

def test_moment_sed_vectors_monochromatic_bandpasses_match_default():
    """A per-band monochromatic Bandpass reproduces the band-center mixing matrix."""
    A0 = np.asarray(moment_sed_vectors(FREQS))
    bps = [Bandpass.monochromatic(f) for f in FREQS]
    A1 = np.asarray(moment_sed_vectors(FREQS, bandpasses=bps))
    np.testing.assert_allclose(A1, A0, rtol=1e-12, atol=1e-12)


def test_moment_sed_vectors_cmb_column_stays_flat_under_bandpass():
    """The CMB constraint column stays exactly 1 (flat SED band-averages to 1)."""
    bps = [Bandpass.tophat(f, 0.25) for f in FREQS]
    A = np.asarray(moment_sed_vectors(FREQS, bandpasses=bps))
    np.testing.assert_allclose(A[:, 0], 1.0, rtol=1e-12)


def test_moment_sed_vectors_tophat_shifts_fg_columns():
    """A finite top-hat color-corrects (moves) the foreground moment columns."""
    A0 = np.asarray(moment_sed_vectors(FREQS))
    bps = [Bandpass.tophat(f, 0.30) for f in FREQS]
    A1 = np.asarray(moment_sed_vectors(FREQS, bandpasses=bps))
    assert not np.allclose(A1[:, 1:], A0[:, 1:])


def test_moment_sed_vectors_bandpass_length_mismatch_raises():
    with pytest.raises(ValueError, match="bandpasses"):
        moment_sed_vectors(FREQS, bandpasses=[Bandpass.tophat(FREQS[0], 0.25)])


def test_moment_sed_vectors_grad_through_bandpass_centers():
    """The gradient of the color-corrected mixing matrix with respect to the band centers is
    finite and non-zero."""

    def total_A(centers):
        bps = [Bandpass.smooth_tophat(c, 0.25) for c in centers]
        return jnp.sum(moment_sed_vectors(centers, bandpasses=bps))

    centers = jnp.asarray(FREQS, dtype=float)
    g = jax.grad(total_A)(centers)
    assert g.shape == centers.shape
    assert jnp.all(jnp.isfinite(g))
    assert jnp.any(g != 0.0)


def _band_mean(cl: np.ndarray, lo: int, hi: int) -> float:
    ell = np.arange(cl.shape[-1])
    return float(cl[(ell >= lo) & (ell < hi)].mean())


# --- constrained-ILC weight solve (pure linear algebra, no maps) -----------


def test_cilc_reduces_to_ilc() -> None:
    """A = ones, e = [1] recovers the blind NILC weights to 1e-12."""
    rng = np.random.default_rng(0)
    n = 6
    a = rng.normal(size=(n, n))
    cov = jnp.asarray(a @ a.T + n * np.eye(n))
    w_c = _cilc_weights_from_cov(cov, jnp.ones((n, 1)), jnp.array([1.0]))
    w_i = _ilc_weights_from_cov(cov)
    np.testing.assert_allclose(np.asarray(w_c), np.asarray(w_i), rtol=1e-12, atol=1e-14)


def test_cilc_constraint_holds() -> None:
    """The constrained weights satisfy Aᵀw = e to 1e-12 for an arbitrary A."""
    rng = np.random.default_rng(1)
    n, k = 7, 4
    a = rng.normal(size=(n, n))
    cov = jnp.asarray(a @ a.T + n * np.eye(n))
    A = jnp.asarray(rng.normal(size=(n, k)))
    e = jnp.asarray([1.0, 0.0, 0.0, 0.0])
    w = _cilc_weights_from_cov(cov, A, e)
    np.testing.assert_allclose(np.asarray(A.T @ w), np.asarray(e), rtol=0, atol=1e-12)


def test_cilc_constraint_holds_batched() -> None:
    """The per-pixel (batched-cov) path satisfies the constraint at every pixel."""
    rng = np.random.default_rng(2)
    n, k, npix = 6, 3, 5
    a = rng.normal(size=(n, n))
    cov = jnp.broadcast_to(jnp.asarray(a @ a.T + n * np.eye(n)), (npix, n, n))
    A = jnp.asarray(rng.normal(size=(n, k)))
    e = jnp.asarray([1.0, 0.0, 0.0])
    w = _cilc_weights_from_cov(cov, A, e)  # (npix, n)
    resid = jnp.einsum("nk,pn->pk", A, w) - e
    np.testing.assert_allclose(np.asarray(resid), 0.0, atol=1e-12)


def test_cilc_prewhitened_solve_matches_direct() -> None:
    """The whitened constrained solve equals the direct ``C⁻¹A(AᵀC⁻¹A)⁻¹e`` at a diagonal
    spread (1e8) fp64 still handles unwhitened."""
    rng = np.random.default_rng(3)
    n, k = 7, 4
    a = rng.normal(size=(n, n))
    scale = 10.0 ** np.linspace(-2, 2, n)
    cov_np = (a @ a.T + n * np.eye(n)) * np.outer(scale, scale)
    A = rng.normal(size=(n, k))
    e = np.array([1.0, 0.0, 0.0, 0.0])
    cia = np.linalg.solve(cov_np, A)
    w_direct = cia @ np.linalg.solve(A.T @ cia, e)
    w = _cilc_weights_from_cov(jnp.asarray(cov_np), jnp.asarray(A), jnp.asarray(e))
    np.testing.assert_allclose(np.asarray(w), w_direct, rtol=1e-11, atol=1e-14)


# --- moment SED mixing matrix ----------------------------------------------


def test_moment_sed_vectors_match_units() -> None:
    """Each column equals the ``augr.units`` SED (× log-derivative); the CMB column is ones."""
    A = moment_sed_vectors(FREQS, moments=CMILC08_MOMENTS)
    nu = jnp.asarray(FREQS)
    bd, td, bs = 1.6, 19.6, -3.1  # FIDUCIAL_BK15 pivots
    f_d = units.dust_sed(nu, bd, td)
    f_s = units.sync_sed(nu, bs)
    assert A.shape == (len(FREQS), 1 + len(CMILC08_MOMENTS))
    np.testing.assert_allclose(np.asarray(A[:, 0]), 1.0, atol=1e-14)  # CMB = flat
    np.testing.assert_allclose(np.asarray(A[:, 1]), np.asarray(f_d), rtol=1e-12)  # f_dust
    np.testing.assert_allclose(np.asarray(A[:, 2]), np.asarray(f_s), rtol=1e-12)  # f_sync
    np.testing.assert_allclose(
        np.asarray(A[:, 3]), np.asarray(f_d * units.dust_sed_deriv_beta(nu)), rtol=1e-12
    )  # ∂_β f_dust
    np.testing.assert_allclose(
        np.asarray(A[:, 4]), np.asarray(f_s * units.sync_sed_deriv_beta(nu)), rtol=1e-12
    )  # ∂_β f_sync
    np.testing.assert_allclose(
        np.asarray(A[:, 5]), np.asarray(f_d * units.dust_sed_deriv_T(nu, td)), rtol=1e-12
    )  # ∂_T f_dust


def test_moment_sed_column_counts() -> None:
    assert moment_sed_vectors(FREQS, moments=CMILC08_MOMENTS).shape[1] == 6
    assert moment_sed_vectors(FREQS, moments=CMILC06_MOMENTS).shape[1] == 4


def test_moment_sed_unknown_key_raises() -> None:
    with pytest.raises(ValueError, match="unknown moment key"):
        moment_sed_vectors(FREQS, moments=("f_dust", "nope"))


# --- active-channel degradation (synthetic beta + mask; no SHT) -------------


def test_active_channel_degradation() -> None:
    """A band with fewer active channels than constraints keeps the leading columns of A
    (CMB first), and the truncated constraint still holds on its active channels."""
    rng = np.random.default_rng(3)
    n_band, npix = 6, 48
    beta = jnp.asarray(rng.normal(size=(2, n_band, npix)))
    A = moment_sed_vectors(FREQS[:n_band], moments=CMILC08_MOMENTS)  # (6, 6) -> k_full = 6
    e = jnp.zeros(A.shape[1]).at[0].set(1.0)
    active = np.array(
        [[True] * 6, [True, True, True, False, False, False]]  # band 0: 6 active; band 1: 3 active
    )
    weights, cols = _global_cilc_weights(beta, A, e, 1e-10, active)
    assert cols == (6, 3)  # band 1 degrades to CMB + 2 moments

    # band 0: full constraint; band 1: leading-3-column constraint on its active channels.
    np.testing.assert_allclose(np.asarray(A.T @ weights[0]), np.asarray(e), atol=1e-10)
    idx1 = np.array([0, 1, 2])
    np.testing.assert_allclose(
        np.asarray(A[idx1][:, :3].T @ weights[1][idx1]), np.asarray(e[:3]), atol=1e-10
    )
    np.testing.assert_allclose(np.asarray(weights[1][3:]), 0.0, atol=0)  # inactive -> exactly 0


# --- end-to-end on maps (no network) ----------------------------------------


def test_cmilc_cmb_transfer_unity() -> None:
    """The CMB constraint gives unit transfer (2e-3 over 20 <= ℓ <= 50) through the full
    cleaner and ``nilc_spectra``, on a foreground-free sky."""
    nside, lmax = 32, 64
    sky, total, _ = _sim(nside, lmax, fg_model=None)
    res, info = cmilc_clean(total, BEAMS, FREQS, lmax=lmax, nside=nside, return_diagnostics=True)
    assert info["n_constraints"] == 6
    assert all(k == 6 for k in info["retained_columns_per_band"])  # all bands resolve at low lmax

    zero = jnp.zeros_like(total)
    spec = nilc_spectra(res, total_qu=total, noise_qu=zero, fg_qu=zero, cmb_qu=sky.cmb_qu)
    transfer = float(np.mean(spec.transfer[(spec.ells >= 20) & (spec.ells <= 50)]))
    np.testing.assert_allclose(transfer, 1.0, rtol=2e-3)


# The localized arm is slow for its compile time.
@pytest.mark.parametrize(
    "localization_fwhm_arcmin", [None, pytest.param(600.0, marks=pytest.mark.slow)]
)
def test_cmilc_under_jit_matches_eager(localization_fwhm_arcmin) -> None:
    """cMILC under ``jit`` matches eager to 1e-13 absolute on maps of order 1.

    Each band's retained constraint count is a shape, so the active-channel mask must be
    built from the concrete beams even under a trace. The high ``beam_band_limit`` drops
    some channels from the upper bands. Measured 2.6e-15 (global), 3.2e-15 (localized).
    """
    nside, lmax = 32, 64
    _, total, _ = _sim(nside, lmax)
    kw = dict(lmax=lmax, nside=nside, moments=CMILC06_MOMENTS, clean_e=True,
              beam_band_limit=0.95, localization_fwhm_arcmin=localization_fwhm_arcmin)
    eager = cmilc_clean(total, BEAMS, FREQS, **kw)
    # Inactive channels carry exactly zero weight (all pixels, on the localized path).
    w = np.asarray(eager.weights).reshape(*np.shape(eager.weights)[:2], -1)
    assert np.any(np.all(w == 0.0, axis=-1)), "no channel dropped out; mask not exercised"
    jitted = jax.jit(lambda t: cmilc_clean(t, BEAMS, FREQS, **kw).cleaned_qu())(total)
    np.testing.assert_allclose(
        np.asarray(jitted), np.asarray(eager.cleaned_qu()), rtol=0, atol=1e-13
    )


# --- foreground residual on PySM d10 (spatially varying β_dust, T_dust) ------
# Slow: PySM downloads its templates on a cold cache.


@pytest.mark.slow
def test_cmilc_reduces_fg_residual_vs_nilc() -> None:
    """On d10s5, cMILC08 leaves less than half of the NILC foreground residual over
    30 <= ℓ < 100 (measured 0.03-0.17 of it across ℓ)."""
    pytest.importorskip("pysm3")
    nside, lmax = 64, 128
    sky, total, _ = _sim(nside, lmax, fg_model="d10s5", seed=1)
    res_nilc = nilc_clean(total, BEAMS, lmax=lmax, nside=nside)
    res_cmilc = cmilc_clean(total, BEAMS, FREQS, lmax=lmax, nside=nside, moments=CMILC08_MOMENTS)

    fg_nilc = np.asarray(alm2cl(res_nilc.project(sky.fg_qu), lmax))
    fg_cmilc = np.asarray(alm2cl(res_cmilc.project(sky.fg_qu), lmax))
    assert np.all(np.isfinite(fg_cmilc))
    nilc_band = _band_mean(fg_nilc, 30, 100)
    cmilc_band = _band_mean(fg_cmilc, 30, 100)
    assert cmilc_band > 0
    assert cmilc_band < 0.5 * nilc_band, (cmilc_band, nilc_band, cmilc_band / nilc_band)


@pytest.mark.slow
def test_cmilc_bandpass_matched_beats_mismatched() -> None:
    """On a bandpass-integrated dust sky, color-corrected cMILC SEDs leave a smaller
    foreground residual than band-center SEDs, so the sky and the SED columns use
    consistent bandpass integrals."""
    pytest.importorskip("pysm3")
    nside, lmax = 64, 128
    bps = [Bandpass.tophat(f, 0.4) for f in FREQS]
    sky = generate_band_sky(
        FREQS,
        BEAMS,
        spectra=CMBSpectra(),
        r_in=0.0,
        nside=nside,
        lmax=lmax,
        fg_model="d10",
        cmb_seed=1,
        bandpasses=bps,
    )
    hit = jnp.ones(12 * nside * nside)
    total = assemble_band_maps(sky, W_INV, hit, noise_key=jax.random.PRNGKey(1))

    res_matched = cmilc_clean(
        total, BEAMS, FREQS, lmax=lmax, nside=nside, moments=CMILC08_MOMENTS, bandpasses=bps
    )
    res_mismatch = cmilc_clean(
        total, BEAMS, FREQS, lmax=lmax, nside=nside, moments=CMILC08_MOMENTS, bandpasses=None
    )
    fg_matched = np.asarray(alm2cl(res_matched.project(sky.fg_qu), lmax))
    fg_mismatch = np.asarray(alm2cl(res_mismatch.project(sky.fg_qu), lmax))
    assert np.all(np.isfinite(fg_matched))
    matched_band = _band_mean(fg_matched, 30, 100)
    mismatch_band = _band_mean(fg_mismatch, 30, 100)
    assert matched_band > 0
    assert matched_band < mismatch_band, (matched_band, mismatch_band)


# --- differentiability ------------------------------------------------------


@pytest.mark.slow
def test_cmilc_differentiable_in_noise() -> None:
    """The gradient of the cleaned BB power in the noise scale matches finite differences to
    2e-2, including the dependence of the weights on the data covariance."""
    nside, lmax = 32, 64
    sky = generate_band_sky(
        FREQS,
        BEAMS,
        spectra=CMBSpectra(),
        r_in=0.0,
        nside=nside,
        lmax=lmax,
        fg_model=None,
        cmb_seed=2,
    )
    hit = jnp.ones(12 * nside * nside)
    key = jax.random.PRNGKey(2)
    ell = jnp.arange(lmax + 1)
    band = (ell >= 4) & (ell <= 50)

    def power(scale):
        total = assemble_band_maps(sky, scale * W_INV, hit, noise_key=key)
        res = cmilc_clean(total, BEAMS, FREQS, lmax=lmax, nside=nside)
        return jnp.sum(jnp.where(band, alm2cl(res.cleaned_b_alm, lmax), 0.0))

    g = float(jax.grad(power)(1.0))
    assert np.isfinite(g)
    eps = 1e-3
    fd = float((power(1.0 + eps) - power(1.0 - eps)) / (2 * eps))
    np.testing.assert_allclose(g, fd, rtol=2e-2, atol=1e-12)


def test_global_cilc_binary_cov_weight_equals_a_cilc_on_the_kept_pixels():
    """A binary covariance weight reproduces an independent numpy constrained ILC over the
    kept pixels, w = C^-1 A (A^T C^-1 A)^-1 e, to 1e-10."""
    rng = np.random.default_rng(5)
    n_j, n_band, npix = 2, 6, 3072
    plane = np.where(np.arange(npix) < npix // 3, 30.0, 1.0)
    sed = (np.arange(1, n_band + 1) / 3.0) ** 1.7
    beta = (rng.standard_normal((n_j, 1, npix))
            + sed[None, :, None] * plane * rng.standard_normal((n_j, 1, npix))
            + rng.uniform(0.2, 2.0, (1, n_band, 1)) * rng.standard_normal((n_j, n_band, npix)))
    A = np.stack([np.ones(n_band), sed, sed * np.log(np.arange(1, n_band + 1))], axis=1)
    e = np.array([1.0, 0.0, 0.0])
    keep = np.arange(npix) >= npix // 3
    active = np.ones((n_j, n_band), dtype=bool)
    w, cols = _global_cilc_weights(jnp.asarray(beta), jnp.asarray(A), jnp.asarray(e), 0.0,
                                   active, jnp.asarray(keep, dtype=float))
    assert cols == (3, 3)
    ref = []
    for j in range(n_j):
        b = beta[j][:, keep]
        ci_a = np.linalg.solve(b @ b.T / keep.sum(), A)
        ref.append(ci_a @ np.linalg.solve(A.T @ ci_a, e))
    np.testing.assert_allclose(np.asarray(w), np.stack(ref), rtol=1e-10, atol=0)
    w_full, _ = _global_cilc_weights(jnp.asarray(beta), jnp.asarray(A), jnp.asarray(e), 0.0,
                                     active)
    assert np.max(np.abs(np.asarray(w) - np.asarray(w_full))) > 1e-2
