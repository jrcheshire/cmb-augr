"""Scale-dependent localization patches (``augr.nilc.band_localization``) in the cleaners."""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("ducc0")

from augr.cleaning import cmilc_cleaner, nilc_cleaner
from augr.gnilc import build_gnilc
from augr.nilc import (
    _localized_weights,
    band_localization,
    cosine_needlet_bands,
    default_needlet_peaks,
    needlet_beta,
    patch_modes,
)

FREQS = (30.0, 95.0, 150.0, 353.0)
BEAMS = (60.0, 40.0, 30.0, 25.0)
NSIDE, LMAX = 16, 24


def _maps(seed=0):
    """(total, CMB + noise) band maps: white-noise stand-ins with one correlated "dust"."""
    rng = np.random.default_rng(seed)
    npix = 12 * NSIDE**2
    cmb = rng.normal(size=(1, 2, npix))
    noise = 0.3 * rng.normal(size=(4, 2, npix))
    dust = (np.asarray(FREQS)[:, None, None] / 150.0) ** 1.5 * rng.normal(size=(1, 2, npix))
    nuis = cmb + noise
    return jnp.asarray(nuis + 3.0 * dust), jnp.asarray(nuis)


def _bands(lmax=128):
    return cosine_needlet_bands(lmax, default_needlet_peaks(lmax))


def test_patch_modes_limits():
    """Whole sky: ``2l + 1`` for a single multipole, and the variance count
    ``(sum (2l+1) b^2)^2 / sum (2l+1) b^4`` in general. Wide patch: ``sigma^2 / 2`` of it."""
    one = np.zeros((1, 21))
    one[0, 10] = 0.7
    np.testing.assert_allclose(patch_modes(one, None), [21.0])
    bands = _bands()
    g = 2.0 * np.arange(bands.shape[1]) + 1.0
    sky = (bands**2 @ g) ** 2 / (bands**4 @ g)
    np.testing.assert_allclose(patch_modes(bands, None), sky, rtol=1e-9)
    sigma = np.deg2rad(30.0) / np.sqrt(8 * np.log(2))
    np.testing.assert_allclose(patch_modes(bands, 1800.0)[-2], sky[-2] * sigma**2 / 2, rtol=0.02)


def test_band_localization_meets_the_minimum():
    """Each patch holds ``min_modes``, none is smaller than asked for, and a band that would
    need more than 60 deg is global."""
    bands = _bands()
    fwhm = band_localization(bands, 600.0, 100.0, n_band=4)
    assert fwhm[0] is None and fwhm[-1] is not None
    for j, f in enumerate(fwhm):
        if f is None:
            assert patch_modes(bands, 3600.0)[j] < 100.0
        elif f > 600.0:
            np.testing.assert_allclose(patch_modes(bands, f)[j], 100.0, rtol=1e-6)
        else:
            assert patch_modes(bands, f)[j] >= 100.0
    assert band_localization(bands, 2400.0, 1.0, n_band=4) == (2400.0,) * len(bands)


def test_band_localization_warns_only_for_small_fixed_patches():
    bands = _bands()
    with pytest.warns(UserWarning, match=r"needlet bands \[0, 1, 2.*localization_min_modes"):
        assert band_localization(bands, 600.0, None, n_band=4) == (600.0,) * len(bands)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert band_localization(bands, None, None, n_band=4) is None
        band_localization(bands, 600.0, 100.0, n_band=4)
        band_localization(bands, 7200.0, None, n_band=2)
    with pytest.raises(ValueError, match="needs localization_fwhm"):
        band_localization(bands, None, 100.0, n_band=4)
    with pytest.raises(ValueError, match="must be positive"):
        band_localization(bands, 600.0, 0.0, n_band=4)


@pytest.mark.parametrize("name", ["nilc", "cmilc", "gnilc"])
def test_min_modes_beyond_the_sky_gives_the_global_weights(name):
    """With every band global, a localized run returns the global weights in every pixel."""
    total, nuis = _maps()

    def weights(**kw):
        if name == "gnilc":
            r = build_gnilc(total, nuis, BEAMS, lmax=LMAX, nside=NSIDE, **kw)
            return np.asarray(r.residual_weights)
        cleaner = nilc_cleaner(**kw) if name == "nilc" else cmilc_cleaner(
            FREQS, moments=("f_dust",), **kw)
        return np.asarray(cleaner(total, BEAMS, lmax=LMAX, nside=NSIDE).weights)

    want = weights()
    got = weights(localization_fwhm_arcmin=600.0, localization_min_modes=1e9)
    assert got.ndim == 3
    np.testing.assert_allclose(got, np.broadcast_to(want[..., None], got.shape), rtol=1e-12)


@pytest.mark.parametrize("name", ["nilc", "gnilc"])
def test_mixed_global_and_localized_bands_run_under_jit(name):
    """Large scales global, small scales localized: constant resp. varying in pixels."""
    total, nuis = _maps()
    kw = dict(localization_fwhm_arcmin=600.0, localization_min_modes=20.0)

    def weights(t):
        if name == "gnilc":
            return build_gnilc(t, nuis, BEAMS, lmax=LMAX, nside=NSIDE, **kw).residual_weights
        return nilc_cleaner(**kw)(t, BEAMS, lmax=LMAX, nside=NSIDE).weights

    w = np.asarray(jax.jit(weights)(total))
    fwhm = band_localization(_bands(LMAX), 600.0, 20.0, n_band=4)
    assert {f is None for f in fwhm} == {True, False}
    for wj, f in zip(w, fwhm, strict=True):
        assert (np.ptp(wj, axis=-1).max() == 0.0) == (f is None)


@pytest.mark.slow
@pytest.mark.parametrize("n_band", [4, 8])
def test_predicted_cmb_loss_matches_a_simulation(n_band):
    """The fraction of CMB removed by chance, ``(n_band - 1) / modes``, which sets the
    warning, against the measured ``1 - <cleaned x CMB> / <CMB x CMB>``."""
    nside, lmax, fwhm = 32, 48, 1800.0
    bands = cosine_needlet_bands(lmax, default_needlet_peaks(lmax))
    rng = np.random.default_rng(1)
    n_alm = (lmax + 1) * (lmax + 2) // 2
    n_sims = 6

    def white():
        a = rng.normal(size=n_alm) + 1j * rng.normal(size=n_alm)
        a[: lmax + 1] = np.sqrt(2.0) * a[: lmax + 1].real
        return a

    lost = []
    for _ in range(n_sims):
        cmb = white()
        total = jnp.asarray(np.stack([cmb + white() for _ in range(n_band)]))
        beta = needlet_beta(total, bands, lmax=lmax, nside=nside)
        beta_c = needlet_beta(
            jnp.asarray(np.broadcast_to(cmb, total.shape)), bands, lmax=lmax, nside=nside
        )
        w = _localized_weights(beta, fwhm, lmax=lmax, nside=nside, n_iter=3, ridge=1e-10,
                               active=jnp.ones((len(bands), n_band)))
        # cleaned - CMB, needlet band by needlet band, against the CMB
        err = jnp.sum(w * (beta - beta_c), axis=1)
        lost.append(-jnp.mean(err * beta_c[:, 0], axis=1) / jnp.mean(beta_c[:, 0] ** 2, axis=1))
    lost = np.mean(lost, axis=0)
    predicted = (n_band - 1) / patch_modes(bands, fwhm)
    use = (predicted > 0.02) & (predicted < 0.3)
    assert use.sum() >= 2
    np.testing.assert_allclose(lost[use], predicted[use], rtol=0.25)  # measured 0.15
