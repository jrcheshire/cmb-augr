"""Tests for augr.pseudo_cl: MASTER BB bandpowers on an apodized mask.

The estimator must recover a known input BB bandpower in the mean on a cut, apodized
sky, with the mask's mode coupling deconvolved. Truth is ``W @ C_ℓ^{BB,theory}``: the
workspace's own bandpower window applied to an analytic spectrum the estimator never
sees, so nothing is divided by a quantity derived from the recovery.

Sims are B-only and enter through :meth:`MasterBB.field_from_b_alm`, as a cleaned map
whose E was discarded does. Fast tests run at nside 64 / lmax 128; the ``slow`` twin
repeats the recovery at nside 128 / lmax 256. Requires pymaster.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

pytest.importorskip("pymaster")

import healpy as hp

from augr.compsep_sims import cmb_b_alm
from augr.masking import galactic_mask
from augr.pseudo_cl import (
    MasterBB,
    apodize_mask,
    mask_moments,
    master_bin_edges,
)
from augr.spectra import CMBSpectra

R_IN = 0.01
APO_DEG = 2.0
F_SKY = 0.7

# ---------------------------------------------------------------------------
# fast: mask preparation and binning algebra (no NaMaster workspace)
# ---------------------------------------------------------------------------


def test_apodize_mask_zero_is_passthrough():
    """A zero apodization scale returns the mask unchanged."""
    m = galactic_mask(64, F_SKY)
    out = apodize_mask(m, 0.0)
    np.testing.assert_allclose(out, np.asarray(m, dtype=np.float64), rtol=0, atol=0)


def test_apodize_mask_reduces_sky_and_smooths():
    """A taper strictly loses sky and introduces intermediate weights."""
    m = np.asarray(galactic_mask(64, F_SKY), dtype=np.float64)
    ap = apodize_mask(m, APO_DEG, "C2")
    assert ap.mean() < m.mean()
    assert np.all(ap >= 0.0) and np.all(ap <= 1.0 + 1e-12)
    # the input is binary; the output must not be
    interior = (ap > 1e-6) & (ap < 1.0 - 1e-6)
    assert interior.sum() > 0


def test_mask_moments_binary_reduces_to_mean():
    """For a binary mask w^i = w, so w2**2/w4 == <w>.

    The bare mean that augr.masking.f_sky_of returns is therefore the effective sky
    fraction for sharp masks only; an apodized mask needs f_sky_eff.
    """
    m = np.asarray(galactic_mask(64, F_SKY), dtype=np.float64)
    mom = mask_moments(m)
    assert mom.f_sky_eff == pytest.approx(mom.w1, rel=1e-12)


def test_mask_moments_apodized_is_below_mean():
    """Apodizing makes w2**2/w4 < <w>: modes are lost beyond the area lost."""
    m = np.asarray(galactic_mask(128, F_SKY), dtype=np.float64)
    mom = mask_moments(apodize_mask(m, APO_DEG, "C2"))
    assert mom.f_sky_eff < mom.w1


def test_master_bin_edges_structure():
    """One wide low bin then uniform blocks, contiguous, never exceeding ell_max."""
    edges = master_bin_edges(2, 256, 20, 29)
    assert edges[0] == (2, 29)
    assert edges[-1][1] == 256
    for (_, hi), (lo2, _) in itertools.pairwise(edges):
        assert lo2 == hi + 1
    assert all(lo <= hi for lo, hi in edges)


def test_master_bin_edges_uniform_when_low_bin_disabled():
    edges = master_bin_edges(2, 41, 20, low_bin_hi=0)
    assert edges[0] == (2, 21)
    assert edges[-1][1] == 41


def test_master_bin_edges_rejects_bad_input():
    with pytest.raises(ValueError, match="ell_max"):
        master_bin_edges(30, 10)
    with pytest.raises(ValueError, match="delta_ell"):
        master_bin_edges(2, 100, 0)


# ---------------------------------------------------------------------------
# fast: workspace, BPWF, and the recovery gate
# ---------------------------------------------------------------------------


def _build(nside, lmax, *, purify_b=False, lmax_mask=None):
    m = np.asarray(galactic_mask(nside, F_SKY), dtype=np.float64)
    ap = apodize_mask(m, APO_DEG, "C2")
    edges = master_bin_edges(2, lmax, 20, 29)
    return MasterBB.build(
        ap,
        bin_edges=edges,
        nside=nside,
        lmax=lmax,
        purify_b=purify_b,
        lmax_mask=lmax_mask,
    )


def test_build_rejects_nside_mismatch():
    m = np.asarray(galactic_mask(32, F_SKY), dtype=np.float64)
    with pytest.raises(ValueError, match="nside"):
        MasterBB.build(m, bin_edges=master_bin_edges(2, 64, 20, 29), nside=64, lmax=64)


def test_build_rejects_bins_past_lmax():
    m = np.asarray(galactic_mask(64, F_SKY), dtype=np.float64)
    with pytest.raises(ValueError, match="lmax"):
        MasterBB.build(m, bin_edges=[(2, 200)], nside=64, lmax=128)


def test_bpwf_shape_rows_sum_to_unity_and_null_monopole():
    """Window rows sum to 1 and the ell = 0, 1 columns are exactly zero.

    ``SignalModel`` does not re-normalize user-supplied windows, so a row sum below 1 would
    lower every predicted bandpower.
    """
    master = _build(64, 128)
    w = master.window
    assert w.shape == (master.n_bins, master.lmax + 1)
    assert master.window_ells.shape == (master.lmax + 1,)
    np.testing.assert_allclose(w.sum(axis=1), 1.0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(w[:, :2], 0.0, rtol=0, atol=0)


def test_save_window_roundtrips_through_augr_loader():
    """save_window must be readable by augr.bandpower_windows unchanged."""
    from augr.bandpower_windows import load_bandpower_window

    master = _build(64, 128)
    import pathlib
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "bpwf_bb.npz"
        master.save_window(p)
        ells, w = load_bandpower_window(str(p))
    np.testing.assert_allclose(ells, master.window_ells)
    np.testing.assert_allclose(w, master.window)


def test_window_feeds_forecast_from_spectra():
    """MasterBB.window runs through forecast_from_spectra(bandpower_window=...).

    The A_res + external-covariance forecast returns finite numbers, and a Gaussian prior on
    A_res does not loosen sigma(r).
    """
    from augr.forecast import forecast_from_spectra

    lmax = 128
    master = _build(64, lmax)
    spec = CMBSpectra()
    ell = np.arange(lmax + 1, dtype=float)
    cl_bb = np.array(spec.cl_bb(ell, R_IN), dtype=np.float64)
    cl_bb[:2] = 0.0

    # a plausible residual template + a positive-definite MC-like covariance
    template = 0.05 * cl_bb
    bp = master.window @ cl_bb
    cov = np.diag((0.1 * bp) ** 2)

    res = forecast_from_spectra(
        template_ells=ell,
        template_cl=template,
        f_sky=master.f_sky_eff,
        r_fid=R_IN,
        ell_min=2,
        ell_max=lmax,
        external_covariance=cov,
        bandpower_window=master.window,
        bandpower_window_ells=master.window_ells,
    )
    assert np.isfinite(res.sigma_r_flat) and res.sigma_r_flat > 0
    assert np.isfinite(res.sigma_r_gauss) and res.sigma_r_gauss > 0
    # a Gaussian prior on A_res cannot loosen the r constraint
    assert res.sigma_r_gauss <= res.sigma_r_flat * (1 + 1e-9)
    assert np.isfinite(res.delta_r)


def test_forecast_bpwf_requires_both_args():
    """bandpower_window without bandpower_window_ells raises ValueError."""
    from augr.forecast import forecast_from_spectra

    master = _build(64, 128)
    with pytest.raises(ValueError, match="bandpower_window"):
        forecast_from_spectra(
            template_ells=np.arange(129, dtype=float),
            template_cl=np.ones(129),
            f_sky=0.7,
            external_covariance=np.eye(master.n_bins),
            bandpower_window=master.window,
        )


def test_purify_b_requires_matching_lmax_mask():
    """purify_b=True defaults lmax_mask to lmax, because NaMaster's own default raises.

    NaMaster builds the mask alm at 3*nside-1 but purifies at lmax.
    """
    master = _build(64, 128, purify_b=True)
    assert master.purify_b is True
    assert master.lmax_mask == 128
    # the mismatched combination is what NaMaster rejects
    m = np.asarray(galactic_mask(64, F_SKY), dtype=np.float64)
    ap = apodize_mask(m, APO_DEG, "C2")
    import pymaster as nmt

    # numpy raises on the alm-length mismatch (18528 at lmax 191 vs 8385 at lmax 128)
    with pytest.raises(ValueError, match="broadcast"):
        nmt.NmtField(ap, [np.zeros(hp.nside2npix(64))] * 2, spin=2,
                     purify_b=True, lmax=128, lmax_mask=3 * 64 - 1)


def _recovery(nside, lmax, n_sims, seed0=0):
    """Mean recovered bandpower and its SEM against W @ C_ell^theory."""
    master = _build(nside, lmax)
    spec = CMBSpectra()
    ell = np.arange(lmax + 1, dtype=float)
    cl_theory = np.array(spec.cl_bb(ell, R_IN), dtype=np.float64)  # copy: jax arrays are read-only
    cl_theory[:2] = 0.0
    truth = master.window @ cl_theory

    rec = np.array(
        [
            master.bb_from_b_alm(cmb_b_alm(spec, R_IN, lmax, seed=seed0 + i))
            for i in range(n_sims)
        ]
    )
    return master, truth, rec


def _assert_recovers(master, truth, rec):
    n = rec.shape[0]
    mean = rec.mean(axis=0)
    sem = rec.std(axis=0, ddof=1) / np.sqrt(n)
    centers = master.bin_centers
    hi = centers >= 30
    assert hi.sum() >= 3, "need several well-measured bins to test"

    ratio = mean[hi] / truth[hi]
    # per-bin: consistent with unity at 4 sigma of the measured ensemble error
    tol = 4.0 * sem[hi] / truth[hi]
    assert np.all(np.abs(ratio - 1.0) < tol), (ratio, tol)
    # band-aggregate absolute normalization
    assert abs(np.mean(ratio) - 1.0) < 0.01, np.mean(ratio)
    # the reionization bin is few-mode; assert only that it is not broken
    assert 0.7 < mean[0] / truth[0] < 1.3, mean[0] / truth[0]


def test_master_bb_recovers_input_bb():
    """MASTER recovers the known input BB in the mean on an apodized cut sky.

    Measured: band-mean ratio 0.99799, max per-bin |dev| 0.0063, mean SEM/truth 0.0065.
    Dropping the deconvolution gives 0.687, the <w^2> suppression. Also sensitive to an
    omitted NmtField(lmax=), a transposed or mis-sliced window, and a Q/U spin-convention
    error in field_from_b_alm.

    A missing apodization is not caught, since MASTER deconvolves the mean of a sharp mask
    equally well; the apodize_mask and mask_moments tests cover the taper.
    """
    master, truth, rec = _recovery(64, 128, 32)
    _assert_recovers(master, truth, rec)


@pytest.mark.slow
def test_master_bb_recovers_input_bb_production_resolution():
    """The same recovery at nside 128 / lmax 256.

    Measured: band-mean ratio 0.99924, max per-bin |dev| 0.0107, mean SEM/truth 0.0046.
    """
    master, truth, rec = _recovery(128, 256, 32)
    _assert_recovers(master, truth, rec)


@pytest.mark.slow
def test_purified_and_unpurified_agree_on_a_b_only_sky():
    """With E identically zero there is nothing to purify, so the two estimators must agree.

    Both pin lmax_mask=lmax, so they differ only in purify_b. Measured max fractional
    difference over 8 sims: 0.039; gate 0.10, loose because a per-bin max over 8 sims is
    noisy.
    """
    spec = CMBSpectra()
    plain = _build(64, 128, purify_b=False, lmax_mask=128)
    pure = _build(64, 128, purify_b=True, lmax_mask=128)
    a, b = [], []
    for i in range(8):
        alm = cmb_b_alm(spec, R_IN, 128, seed=100 + i)
        a.append(plain.bb_from_b_alm(alm))
        b.append(pure.bb_from_b_alm(alm))
    ma, mb = np.mean(a, axis=0), np.mean(b, axis=0)
    hi = plain.bin_centers >= 30
    np.testing.assert_allclose(ma[hi], mb[hi], rtol=0.10)
