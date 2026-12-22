"""Per-band calibration gains on the MASTER branch (make_cutsky_mc_context(gain_rms=))."""
from __future__ import annotations

import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from augr.cleaning import nilc_cleaner
from augr.spectrum_stages import (
    GAIN_STREAM,
    _band_gains,
    make_cutsky_mc_context,
    mc_cutsky_cov_traced,
)
from tests.test_spectrum_stages import W_INV, _ctx_kwargs


def _fg(n_band: int, lmax: int, amp: float = 3.0, seed: int = 7) -> jnp.ndarray:
    """A fixed synthetic foreground: (n_band, 2, n_alm) E/B alm, band-scaled power law."""
    ell = np.arange(lmax + 1, dtype=float)
    cl = np.where(ell >= 2, amp * (np.maximum(ell, 2) / 10.0) ** -2.4, 0.0)
    rng = np.random.default_rng(seed)
    ell_i, m_i = hp.Alm.getlm(lmax)
    sd = np.sqrt(cl[ell_i])

    def draw():  # Gaussian alm with power cl; m = 0 modes real
        z = rng.standard_normal(ell_i.size) + 1j * rng.standard_normal(ell_i.size)
        return np.where(m_i == 0, sd * z.real, sd * z / np.sqrt(2.0))

    return jnp.asarray(np.stack([np.stack([draw(), draw()]) * (1.0 + 0.5 * b)
                                 for b in range(n_band)]))


def _single_band_kwargs(n_sims: int) -> dict:
    """One band, negligible noise: the ILC weight is exactly 1, so the cleaned map is the
    observed band map and its bandpowers carry the gain as (1 + g)^2."""
    kw = _ctx_kwargs(n_sims)
    kw.update(freqs_ghz=(150.0,), beam_fwhm_arcmin=(30.0,), w_inv=(1e-30,),
              fg_eb_alm=_fg(1, kw["lmax"]))
    return kw


def test_zero_gains_are_bitwise_identity() -> None:
    """gain_rms=None and all-zero gains give byte-identical outputs (x * 1.0 is exact)."""
    kw = _ctx_kwargs(6)
    kw["fg_eb_alm"] = _fg(len(kw["freqs_ghz"]), kw["lmax"])
    cleaner = nilc_cleaner(clean_e=False)
    outs = []
    for g in (None, np.zeros(len(kw["freqs_ghz"]))):
        ctx = make_cutsky_mc_context(cleaner=cleaner, estimator="master", gain_rms=g, **kw)
        tr = mc_cutsky_cov_traced(jnp.asarray(W_INV), ctx, cleaner, fg_residual=True,
                                  residual="unmodelled")
        outs.append([np.asarray(x) for x in (tr.covariance, tr.debiased_bandpowers,
                                             tr.fg_residual_bandpower, tr.chance_bandpower)])
    for a, b in zip(*outs, strict=True):
        assert np.array_equal(a, b)


def test_gains_scale_the_sky_and_the_projections() -> None:
    """Single band, no noise: per-sim bandpowers scale by (1 + g)^2 and the FG residual
    (projected from the gain-scaled FG) by the mean of (1 + g)^2."""
    kw = _single_band_kwargs(6)
    cleaner = nilc_cleaner(clean_e=False)
    ctx0 = make_cutsky_mc_context(cleaner=cleaner, estimator="master", **kw)
    ctxg = make_cutsky_mc_context(cleaner=cleaner, estimator="master",
                                  gain_rms=np.array([0.1]), **kw)
    g = np.asarray(ctxg.band_gains)[:, 0]
    assert np.all(np.abs(g) > 1e-3)  # the gains are live, so the check below is not vacuous
    w = jnp.asarray(kw["w_inv"])
    t0 = mc_cutsky_cov_traced(w, ctx0, cleaner, fg_residual=True)
    tg = mc_cutsky_cov_traced(w, ctxg, cleaner, fg_residual=True)
    ratio = np.asarray(tg.debiased_bandpowers) / np.asarray(t0.debiased_bandpowers)
    np.testing.assert_allclose(ratio, np.broadcast_to(((1 + g) ** 2)[:, None], ratio.shape),
                               rtol=1e-9)
    np.testing.assert_allclose(np.asarray(tg.fg_residual_bandpower),
                               np.mean((1 + g) ** 2) * np.asarray(t0.fg_residual_bandpower),
                               rtol=1e-9)


def test_gains_are_per_sim_deterministic_and_independent_of_n_sims() -> None:
    kw = _ctx_kwargs(6)
    cleaner = nilc_cleaner(clean_e=False)
    rms = np.array([1e-2, 2e-2, 5e-2])
    a = make_cutsky_mc_context(cleaner=cleaner, estimator="master", gain_rms=rms, **kw)
    b = make_cutsky_mc_context(cleaner=cleaner, estimator="master", gain_rms=rms,
                               **{**kw, "n_sims": 8})
    assert a.band_gains.shape == (6, 3)
    np.testing.assert_array_equal(np.asarray(a.band_gains), np.asarray(b.band_gains)[:6])
    # Drawn from each sim's noise key on its own stream, scaled per band.
    keys = jnp.stack([jax.random.PRNGKey(s) for s in range(4000)])
    draws = np.asarray(_band_gains(rms, keys, 3, "master"))
    np.testing.assert_allclose(draws.std(axis=0), rms, rtol=0.05)
    assert abs(np.corrcoef(draws[:, 0], draws[:, 1])[0, 1]) < 0.05
    first = jax.random.normal(jax.random.fold_in(keys[0], GAIN_STREAM), (3,))
    np.testing.assert_array_equal(draws[0], np.asarray(first) * rms)


@pytest.mark.parametrize("bad, err", [
    (dict(gain_rms=np.array([0.01, 0.01])), ValueError),
    (dict(gain_rms=np.array([0.01, -0.01, 0.01])), ValueError),
    (dict(gain_rms=np.array([0.01, 0.01, 0.01]), estimator="wiener"), ValueError),
])
def test_gain_rms_validation(bad, err) -> None:
    kw = _ctx_kwargs(6)
    with pytest.raises(err):
        make_cutsky_mc_context(cleaner=nilc_cleaner(clean_e=True),
                               **{"estimator": "master", **bad}, **kw)


def test_response_leg_single_band() -> None:
    """Single band, no noise, no foreground: the weight is 1, so each sim's response leg is
    ((1 + g)^2 - 1) C(cmb) and the reported mean is the mean of that over sims."""
    kw = _single_band_kwargs(6)
    kw["fg_eb_alm"] = jnp.zeros_like(kw["fg_eb_alm"])
    cleaner = nilc_cleaner(clean_e=False)
    ctx0 = make_cutsky_mc_context(cleaner=cleaner, estimator="master", **kw)
    ctxg = make_cutsky_mc_context(cleaner=cleaner, estimator="master",
                                  gain_rms=np.array([0.1]), **kw)
    g = np.asarray(ctxg.band_gains)[:, 0]
    assert np.all(np.abs(g) > 1e-3)
    w = jnp.asarray(kw["w_inv"])
    t0 = mc_cutsky_cov_traced(w, ctx0, cleaner, fg_residual=True, residual="unmodelled")
    tg = mc_cutsky_cov_traced(w, ctxg, cleaner, fg_residual=True, residual="unmodelled")
    assert t0.response_bandpower is None
    want = np.mean(((1 + g) ** 2 - 1)[:, None] * np.asarray(t0.debiased_bandpowers), axis=0)
    np.testing.assert_allclose(np.asarray(tg.response_bandpower), want, rtol=1e-9)


def test_response_leg_zero_gains_is_zero() -> None:
    """All-zero gains: the gained and ungained CMB are the same array, so the leg is 0."""
    kw = _ctx_kwargs(6)
    kw["fg_eb_alm"] = _fg(len(kw["freqs_ghz"]), kw["lmax"])
    cleaner = nilc_cleaner(clean_e=False)
    ctx = make_cutsky_mc_context(cleaner=cleaner, estimator="master",
                                 gain_rms=np.zeros(len(kw["freqs_ghz"])), **kw)
    tr = mc_cutsky_cov_traced(jnp.asarray(W_INV), ctx, cleaner, fg_residual=True,
                              residual="unmodelled")
    assert np.array_equal(np.asarray(tr.response_bandpower),
                          np.zeros_like(np.asarray(tr.response_bandpower)))
