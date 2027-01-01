"""Tests for augr.masking: cut-sky B-mode estimation via jht's masked Wiener filter.

Fast tests cover the mask, inverse-noise, binning and debias algebra, the exact
bandpower window and the dense solve. Slow tests check the estimator on simulated skies:
E->B leakage far below the lensing-BB floor on two masks, unbiased recovery of a B-only
input after the transfer + leakage debias, and a NaMaster normalization check.

Requires jht (the [masking] extra); the NaMaster check also needs pymaster.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

pytest.importorskip("jht")

import healpy as hp
import jax
import jax.numpy as jnp

from augr import masking as mk
from augr.compsep_sims import cmb_b_alm, cmb_e_alm, cmb_eb_qu
from augr.delensing import load_lensing_spectra
from augr.instrument import beam_bl
from augr.sht import alm_size
from augr.signal import _build_bin_matrix, _make_bin_edges
from augr.spectra import CMBSpectra

# ---------------------------------------------------------------------------
# fast: masks
# ---------------------------------------------------------------------------


def test_gal_cut_mask_full_sky():
    """b_cut = 0 leaves the whole sky (all ones)."""
    m = mk.gal_cut_mask(16, 0.0)
    assert m.shape == (hp.nside2npix(16),)
    assert float(jnp.min(m)) == 1.0


def test_galactic_mask_hits_target_fsky():
    """galactic_mask(nside, f_sky) realizes ~f_sky up to pixelization."""
    for target in (0.4, 0.6, 0.8):
        m = mk.galactic_mask(128, target)
        assert set(np.unique(np.asarray(m))) <= {0.0, 1.0}  # binary
        assert mk.f_sky_of(m) == pytest.approx(target, abs=0.02)


def test_load_mask_roundtrip(tmp_path):
    """load_mask reads a FITS mask and ud_grades to the requested nside."""
    m = np.asarray(mk.galactic_mask(64, 0.7))
    path = str(tmp_path / "mask.fits")
    hp.write_map(path, m, overwrite=True)
    loaded = mk.load_mask(path)
    np.testing.assert_allclose(np.asarray(loaded), m)
    up = mk.load_mask(path, nside=128)
    assert up.shape == (hp.nside2npix(128),)


# ---------------------------------------------------------------------------
# fast: inverse-noise
# ---------------------------------------------------------------------------


def test_inv_noise_map_mask_and_hits():
    """inv_noise is 0 off-mask / at zero hits, and scales linearly with hits."""
    nside = 16
    npix = hp.nside2npix(nside)
    hits = jnp.asarray(np.linspace(1.0, 5.0, npix))
    mask = mk.gal_cut_mask(nside, 30.0)
    var_pix = 2.0
    inv = mk.inv_noise_map(hits, var_pix, mask=mask)
    assert float(jnp.max(jnp.where(jnp.asarray(mask) > 0, 0.0, inv))) == 0.0
    # on-mask: inv = hits / (var_pix * max_hits)
    expect = np.asarray(hits) / (var_pix * float(jnp.max(hits)))
    on = np.asarray(mask) > 0
    np.testing.assert_allclose(np.asarray(inv)[on], expect[on], rtol=1e-12)

    # zero-hit pixels → zero inv_noise (no mask)
    h2 = jnp.asarray(np.where(np.arange(npix) % 2 == 0, 0.0, 3.0))
    inv2 = mk.inv_noise_map(h2, 1.0)
    assert float(jnp.max(inv2[::2])) == 0.0


def test_var_pix_ref_uniform_hits_is_the_plain_mean():
    """Uniform hits: bitwise the observed-pixel mean of (Q² + U²)/2."""
    nside = 16
    npix = hp.nside2npix(nside)
    mask = mk.gal_cut_mask(nside, 30.0)
    qu = jnp.asarray(np.random.default_rng(3).standard_normal((2, npix)) * 1.7)
    obs = jnp.asarray(mask) > 0
    plain = float(jnp.mean((qu[0] ** 2 + qu[1] ** 2)[obs]) / 2.0)
    assert mk.var_pix_ref_from_noise(qu, jnp.ones(npix), mask) == plain


def test_var_pix_ref_recovers_the_max_exposure_level():
    """Noise drawn at ``σ²(p) = v · max(H)/H(p)`` on the L2 envelope returns ``v``.

    This is :func:`inv_noise_map`'s convention, so the filter's ``N⁻¹`` matches the noise.
    Measured at nside 32 / 30° cut over 200 seeds: estimate/v mean 0.9997, std 0.013,
    max |dev| 0.036; gate 0.07 (~5 sigma). The plain observed-pixel mean gives 4.6-4.8.
    """
    from augr.hit_maps import l2_hit_map

    nside = 32
    hits = np.asarray(l2_hit_map(nside), dtype=float)
    mask = mk.gal_cut_mask(nside, 30.0)
    v = 2.0
    sig2 = v * hits.max() / hits
    qu = jnp.asarray(np.random.default_rng(0).standard_normal((2, hits.size)) * np.sqrt(sig2))
    est = mk.var_pix_ref_from_noise(qu, jnp.asarray(hits), mask)
    assert abs(est / v - 1.0) < 0.07


# ---------------------------------------------------------------------------
# fast: binning + debias algebra
# ---------------------------------------------------------------------------


def test_bin_spectrum_matches_manual():
    """bin_spectrum slices from ell_min and applies the bin matrix."""
    ell_min, ell_max = 2, 50
    edges = _make_bin_edges(ell_min, ell_max, 2, 10)
    bm, _ = _build_bin_matrix(np.arange(ell_min, ell_max + 1), edges, "tophat")
    cl = jnp.asarray(np.arange(0, ell_max + 5, dtype=float) ** 2)  # full ℓ=0.. grid
    binned = mk.bin_spectrum(cl, bm, ell_min)
    manual = np.asarray(bm) @ np.asarray(cl)[ell_min : ell_min + bm.shape[1]]
    assert binned.shape == (bm.shape[0],)
    np.testing.assert_allclose(np.asarray(binned), manual, rtol=1e-12)


def test_debias_inverts_model_nondegenerate():
    """debias recovers C_true from C_rec = F·C_true + leak, with F, leak and C_true all
    distinct per bin.
    """
    F = jnp.asarray([0.6, 0.7, 0.8, 0.9, 0.95])
    leak = jnp.asarray([3.0, 2.0, 1.0, 0.5, 0.2])
    c_true = jnp.asarray([10.0, 8.0, 6.0, 4.0, 2.0])

    # B-only sims (E=0, so leak=0): rec = F·c_true, two sims with identical CRN mean
    rec_b_only = jnp.stack([F * c_true, F * c_true])
    F_rec = mk.transfer_function(rec_b_only, c_true)
    np.testing.assert_allclose(np.asarray(F_rec), np.asarray(F), rtol=1e-12)

    # E-only sims (B=0): rec = leak
    rec_e_only = jnp.stack([leak, leak])
    leak_rec = mk.leakage_template(rec_e_only)
    np.testing.assert_allclose(np.asarray(leak_rec), np.asarray(leak), rtol=1e-12)

    c_rec = F * c_true + leak
    recovered = mk.debias_bandpower(c_rec, F_rec, leak_rec)
    np.testing.assert_allclose(np.asarray(recovered), np.asarray(c_true), rtol=1e-12)


# ---------------------------------------------------------------------------
# fast: estimator shape-smoke
# ---------------------------------------------------------------------------


def test_masked_wiener_bb_shape_finite():
    """Estimator returns a finite per-ℓ C_BB of length lmax+1."""
    nside, lmax = 32, 48
    npix = hp.nside2npix(nside)
    cl_ee = jnp.ones(lmax + 1).at[:2].set(0.0) * 1e-2
    cl_bb = jnp.ones(lmax + 1).at[:2].set(0.0) * 1e-3
    rng = np.random.default_rng(0)
    qu = jnp.asarray(rng.standard_normal((2, npix)))
    mask = mk.galactic_mask(nside, 0.7)
    invn = mk.inv_noise_map(jnp.ones(npix), 1.0, mask=mask)
    cl = mk.masked_wiener_bb(qu, invn, cl_ee, cl_bb, nside=nside, lmax=lmax)
    assert cl.shape == (lmax + 1,)
    assert bool(jnp.all(jnp.isfinite(cl)))


def _small_wiener_problem(nside=16, lmax=24):
    npix = hp.nside2npix(nside)
    cl_ee = jnp.ones(lmax + 1).at[:2].set(0.0) * 1e-2
    cl_bb = jnp.ones(lmax + 1).at[:2].set(0.0) * 1e-3
    qu = jnp.asarray(np.random.default_rng(1).standard_normal((2, npix)))
    invn = mk.inv_noise_map(jnp.ones(npix), 1.0, mask=mk.galactic_mask(nside, 0.6))
    return qu, invn, cl_ee, cl_bb, dict(nside=nside, lmax=lmax)


def test_masked_wiener_default_call_is_the_stock_jht_solve():
    """With no precond / return_info the call is jht's stock-``cg`` path, bitwise."""
    import jht

    qu, invn, cl_ee, cl_bb, kw = _small_wiener_problem()
    ours = mk.masked_wiener_eb_alm(qu, invn, cl_ee, cl_bb, **kw)
    stock = jht.wiener(qu, (cl_ee, cl_bb), kw["nside"], kw["lmax"], spin=2,
                       inv_noise=invn, max_iter=1000, tol=1e-8)
    assert bool(jnp.array_equal(ours, stock))


def test_masked_wiener_return_info_reports_a_truncated_solve():
    """``max_iter=3`` reports an unconverged solve; the default budget reaches ``rel <= 1e-8``."""
    qu, invn, cl_ee, cl_bb, kw = _small_wiener_problem()
    _alm, info = mk.masked_wiener_eb_alm(qu, invn, cl_ee, cl_bb, max_iter=3,
                                         return_info=True, **kw)
    assert int(info.n_iter) == 3
    assert float(info.rel_residual) > 1e-8
    cl, info = mk.masked_wiener_bb(qu, invn, cl_ee, cl_bb, return_info=True, **kw)
    assert cl.shape == (kw["lmax"] + 1,)
    assert float(info.rel_residual) <= 1e-8 and int(info.n_iter) < 1000


def test_wiener_preconditioner_low_block_size():
    """The exact block covers the spin-2 DOFs with ``l <= ell_split``: ``2((l_s+1)^2 - 4)``."""
    qu, invn, cl_ee, cl_bb, kw = _small_wiener_problem()
    p8 = mk.wiener_preconditioner(invn, cl_ee, cl_bb, ell_split=8, **kw)
    assert p8.low_idx.shape == (2 * (9**2 - 4),)
    assert p8.low_inv.shape == (154, 154)
    diag = mk.wiener_preconditioner(invn, cl_ee, cl_bb, ell_split=None, **kw)
    assert diag.low_idx.shape == (0,)
    # ell_split >= lmax: the block is the whole operator, so the PCG finishes at once.
    full = mk.wiener_preconditioner(invn, cl_ee, cl_bb, ell_split=kw["lmax"], **kw)
    _alm, info = mk.masked_wiener_eb_alm(qu, invn, cl_ee, cl_bb, precond=full,
                                         return_info=True, **kw)
    assert int(info.n_iter) <= 2


# ---------------------------------------------------------------------------
# exact bandpower window (dense B→B response)
# ---------------------------------------------------------------------------
# nside 16 / lmax 24 (n_dof 1242), lensing priors, non-uniform hits, binary f_sky 0.6
# mask. var_pix 1e-5 puts the filter between noise- and signal-dominated (diag K
# 0.03-0.29 at l = 2..7), where the l-coupling is large: off-diagonal mass ~0.4 of the
# diagonal.

_WNS, _WLMAX, _WVAR = 16, 24, 1e-5


@pytest.fixture(scope="module")
def dense_window():
    ls = load_lensing_spectra()
    cl_ee = jnp.clip(ls.cl_ee_len[: _WLMAX + 1], 0.0, None)
    cl_bb = jnp.clip(ls.cl_bb_len[: _WLMAX + 1], 0.0, None)
    hits = jnp.asarray(np.linspace(1.0, 3.0, hp.nside2npix(_WNS)))
    invn = mk.inv_noise_map(hits, _WVAR, mask=mk.galactic_mask(_WNS, 0.6))
    normal = mk.wiener_normal_matrix(invn, nside=_WNS, lmax=_WLMAX)
    K = mk.wiener_bb_response(normal, cl_ee, cl_bb, lmax=_WLMAX)
    return invn, cl_ee, cl_bb, normal, K


def test_wiener_normal_matrix_reproduces_the_jht_wiener_mean(dense_window):
    """``P (P A P + I)⁻¹ P b`` from the dense ``A`` == ``jht.wiener`` on a random map.

    Checks the operator, the DOF layout and the per-DOF ℓ index. Measured 4.4e-12
    (max|Δx| / max|x|) against a tol-1e-13 CG solve; gate 1e-10.
    """
    import jht

    invn, cl_ee, cl_bb, normal, _K = dense_window
    npix = hp.nside2npix(_WNS)
    qu = jnp.asarray(np.random.default_rng(3).standard_normal((2, npix)))
    ell = mk._dof_ell(_WLMAX)
    n_e = ell.size // 2
    pw = np.sqrt(np.concatenate([np.asarray(cl_ee)[ell[:n_e]], np.asarray(cl_bb)[ell[n_e:]]]))
    b = np.asarray(jht.alm_to_real(
        jht.adjoint_synthesis(invn[None, :] * qu, _WNS, _WLMAX, spin=2), _WLMAX, spin=2))
    x_dense = pw * np.linalg.solve(pw[:, None] * normal * pw[None, :] + np.eye(ell.size), pw * b)
    alm = jht.wiener(qu, (cl_ee, cl_bb), _WNS, _WLMAX, spin=2, inv_noise=invn, tol=1e-13,
                     max_iter=5000)
    x_cg = np.asarray(jht.alm_to_real(alm, _WLMAX, spin=2))
    assert np.max(np.abs(x_dense - x_cg)) / np.max(np.abs(x_cg)) < 1e-10


@pytest.mark.parametrize("l0", [2, 9])
def test_wiener_bb_response_matches_direct_cg_solves(dense_window, l0):
    """``K[:, l0]`` == output B power summed over CG solves of every unit B DOF at ``l0``.

    Independent of the dense algebra and the prior-ratio formula. Measured 2.0e-11 (l0=2)
    and 3.5e-13 (l0=9), max|ΔK| / max|K[:, l0]|; gate 1e-9.
    """
    import jht

    invn, cl_ee, cl_bb, _normal, K = dense_window
    ell = mk._dof_ell(_WLMAX)
    n_e = ell.size // 2
    col = np.zeros(_WLMAX + 1)
    for d in np.flatnonzero(ell[n_e:] == l0):
        unit = np.zeros(ell.size)
        unit[n_e + d] = 1.0
        qu = jht.synthesis(jht.real_to_alm(jnp.asarray(unit), _WLMAX, spin=2), _WNS, _WLMAX, spin=2)
        out, info = jht.wiener(qu, (cl_ee, cl_bb), _WNS, _WLMAX, spin=2, inv_noise=invn,
                               tol=1e-13, max_iter=20000, return_info=True)
        assert float(info.rel_residual) <= 1e-13
        col += np.asarray(jht.bandpower(out, _WLMAX, spin=2)[1])
    assert np.max(np.abs(K[:, l0] - col)) / np.max(np.abs(col)) < 1e-9


def test_wiener_bb_response_scale_matches_scaled_noise(dense_window):
    """``K(A(N⁻¹), scale=s)`` == ``K(A(s·N⁻¹))``: one normal matrix serves every ``var_pix_ref``.

    Measured 4.1e-15; gate 1e-12.
    """
    invn, cl_ee, cl_bb, normal, _K = dense_window
    s = 3.7
    k_scaled = mk.wiener_bb_response(normal, cl_ee, cl_bb, lmax=_WLMAX, scale=s)
    normal_s = mk.wiener_normal_matrix(invn * s, nside=_WNS, lmax=_WLMAX)
    k_direct = mk.wiener_bb_response(normal_s, cl_ee, cl_bb, lmax=_WLMAX)
    assert np.max(np.abs(k_scaled - k_direct)) / np.max(np.abs(k_direct)) < 1e-12


def test_debiased_window_reproduces_its_calibration_spectrum(dense_window):
    """With ``transfer`` = the analytic ``F_b`` at ``C``, ``W @ C`` == ``bin(C)``.

    Fixes the ℓ offsets between ``bin_matrix`` (from ``ell_min``), ``K`` (from 0) and ``W``
    (``ell_min`` to lmax). Measured 2e-16; gate 1e-12.
    """
    _invn, _ee, cl_bb, _normal, K = dense_window
    edges = _make_bin_edges(2, 20, 2, 5)
    bm, _ = _build_bin_matrix(np.arange(2, 21), edges, "tophat")
    c = np.asarray(cl_bb) * 1.3
    F = mk.analytic_transfer(K, bm, 2, common_fwhm_arcmin=60.0, true_cl_bb=c)
    W, ells = mk.debiased_window(K, bm, 2, common_fwhm_arcmin=60.0, transfer=F)
    assert ells[0] == 2 and ells[-1] == _WLMAX and W.shape == (bm.shape[0], _WLMAX - 1)
    ratio = (W @ c[ells]) / np.asarray(mk.bin_spectrum(c, bm, 2))
    assert np.max(np.abs(ratio - 1.0)) < 1e-12


def test_wiener_bb_response_rejects_a_zero_bb_prior(dense_window):
    """The ``P⁻¹`` form needs ``C_BB > 0`` on ℓ = 2..lmax."""
    _invn, cl_ee, cl_bb, normal, _K = dense_window
    with pytest.raises(ValueError, match="positive"):
        mk.wiener_bb_response(normal, cl_ee, cl_bb.at[7].set(0.0), lmax=_WLMAX)


@pytest.mark.slow
def test_wiener_bb_response_predicts_the_mc_mean(dense_window):
    """Mean raw Wiener BB of noise-free B-only sims == ``K @ C`` for a non-lensing ``C``.

    The truth is a power law drawn with ``healpy.synalm``, so neither the DOF-variance
    convention nor the spectrum comes from ``K``'s construction. Every solve is checked
    converged, since a truncated one changes the mean. Measured over ℓ = 2..24 with 48 sims:
    χ²/dof 1.07 with ``K``, 36.5 with ``K``'s diagonal alone; gates < 2 and > 10.
    """
    import jax
    import jht

    invn, cl_ee, cl_bb, _normal, K = dense_window
    ell = np.arange(_WLMAX + 1)
    c = np.where(ell >= 2, 1e-6 * (np.maximum(ell, 2) / 10.0) ** -1.0, 0.0)
    n_sims = 48
    alms = []
    for i in range(n_sims):
        np.random.seed(1000 + i)  # noqa: NPY002 - healpy.synalm uses the global RNG
        alms.append(hp.synalm(c, lmax=_WLMAX, new=True))
    b = jnp.asarray(np.array(alms))
    qu = jax.vmap(lambda a: jht.synthesis(jnp.stack([jnp.zeros_like(a), a]), _WNS, _WLMAX, spin=2))(b)
    solve = jax.jit(jax.vmap(lambda q: mk.masked_wiener_bb(
        q, invn, cl_ee, cl_bb, nside=_WNS, lmax=_WLMAX, tol=1e-10, max_iter=20000,
        return_info=True)))
    recs, info = solve(qu)
    assert float(jnp.max(info.rel_residual)) <= 1e-10
    recs = np.asarray(recs)
    mean, err = recs.mean(0), recs.std(0, ddof=1) / np.sqrt(n_sims)

    def chi2_dof(pred):
        z = (mean - pred)[2:] / err[2:]
        return float(np.mean(z**2))

    assert chi2_dof(K @ c) < 2.0
    assert chi2_dof(np.diag(K) * c) > 10.0


# ---------------------------------------------------------------------------
# dense direct solve (wiener_factor / masked_wiener_eb_alm_dense)
# ---------------------------------------------------------------------------
# Same problem as the window fixture, but A at unit noise (the factor's input).


@pytest.fixture(scope="module")
def dense_solve():
    ls = load_lensing_spectra()
    cl_ee = jnp.clip(ls.cl_ee_len[: _WLMAX + 1], 0.0, None)
    cl_bb = jnp.clip(ls.cl_bb_len[: _WLMAX + 1], 0.0, None)
    npix = hp.nside2npix(_WNS)
    hits = jnp.asarray(np.linspace(1.0, 3.0, npix))
    mask = mk.galactic_mask(_WNS, 0.6)
    unit = mk.inv_noise_map(hits, 1.0, mask=mask)
    normal = mk.wiener_normal_matrix(unit, nside=_WNS, lmax=_WLMAX)
    invn = mk.inv_noise_map(hits, _WVAR, mask=mask)
    qu = jnp.asarray(np.random.default_rng(3).standard_normal((3, 2, npix)))
    return dict(cl_ee=cl_ee, cl_bb=cl_bb, hits=hits, mask=mask, unit=unit, normal=normal,
                invn=invn, qu=qu)


def _real(alm):
    import jax
    import jht

    return np.asarray(jax.vmap(lambda a: jht.alm_to_real(a, _WLMAX, spin=2))(alm))


@pytest.mark.parametrize("on_device", [False, True])
def test_dense_wiener_matches_the_jht_wiener_mean(dense_solve, on_device):
    """The direct solve == ``jht.wiener`` (tol 1e-13) on a stack of maps, both factor routes.

    Measured 4.0e-12 (host LAPACK) / 3.6e-12 (device) as max|Δx| / max|x|; gate 1e-10. A
    factor cut to its diagonal is off by 1.0 (gate > 0.1).
    """
    import jht

    d = dense_solve
    f = mk.wiener_factor(d["normal"], d["cl_ee"], d["cl_bb"], lmax=_WLMAX, var_pix_ref=_WVAR,
                         on_device=on_device)
    assert not np.any(np.tril(np.asarray(f.chol_t), -1))  # Lᵀ: upper-triangular
    dense = mk.masked_wiener_eb_alm_dense(d["qu"], d["invn"], f, nside=_WNS, lmax=_WLMAX)
    cg = jnp.stack([jht.wiener(q, (d["cl_ee"], d["cl_bb"]), _WNS, _WLMAX, spin=2,
                               inv_noise=d["invn"], tol=1e-13, max_iter=20000) for q in d["qu"]])
    x_cg = _real(cg)
    assert np.max(np.abs(_real(dense) - x_cg)) / np.max(np.abs(x_cg)) < 1e-10

    diag = mk.WienerFactor(jnp.diag(jnp.diagonal(f.chol_t)), f.pw, var_pix_ref=_WVAR,
                           lmax=_WLMAX)
    bad = mk.masked_wiener_eb_alm_dense(d["qu"], d["invn"], diag, nside=_WNS, lmax=_WLMAX)
    assert np.max(np.abs(_real(bad) - x_cg)) / np.max(np.abs(x_cg)) > 0.1


def test_dense_solve_does_not_copy_the_factor(dense_solve):
    """The compiled solve's scratch is far below one copy of the factor (``8 n_dof²`` bytes).

    A copy is 41 GiB at lmax 192. Gated on ``memory_analysis().temp_size_in_bytes`` at n_dof
    1242, for the bare solve and inside the loops, batches and gradients the sim map uses:
    the compiler can copy in those while the bare call is clean. Measured 0.05-0.09 of a
    copy; gate 0.15. The control, a triangular solve on the whole row-major ``L``, is 1.005.
    """
    import jax
    from jax.scipy.linalg import solve_triangular

    d = dense_solve
    f = mk.wiener_factor(d["normal"], d["cl_ee"], d["cl_bb"], lmax=_WLMAX, var_pix_ref=_WVAR)
    n = f.chol_t.shape[0]
    b = jnp.ones((6, n))
    bs = jnp.ones((3, 6, n))
    batched = jax.vmap(mk._dense_solve, in_axes=(None, 0))

    def scratch(fn, *args):
        temp = jax.jit(fn).lower(*args).compile().memory_analysis().temp_size_in_bytes
        return temp / (8 * n * n)

    def mapped(f, bs):
        step = jax.checkpoint(lambda b: mk._dense_solve(f, b), prevent_cse=False)
        return jax.lax.map(step, bs)

    def mapped_batches(f, bs):
        return jax.lax.map(lambda b: batched(f, b), bs)

    def grad(f, bs):
        return jax.grad(lambda s: jnp.sum(mapped(f, s * bs) ** 2))(1.0)

    def row_major(low, b):
        z = solve_triangular(low, b.T, lower=True)
        return solve_triangular(low, z, lower=True, trans="T").T

    got = {
        "bare": scratch(mk._dense_solve, f, b),
        "vmap": scratch(batched, f, bs),
        "map": scratch(mapped, f, bs),
        "map of vmap": scratch(mapped_batches, f, jnp.stack([bs, bs])),
        "grad of map": scratch(grad, f, bs),
    }
    assert max(got.values()) < 0.15, got
    assert scratch(row_major, jnp.asarray(np.asarray(f.chol_t).T.copy()), b) > 0.9


@pytest.mark.parametrize("n", [1, 63, 64, 65, 200])
def test_dense_solve_block_edges(n):
    """The blocked solve and its gradient == ``np.linalg.solve`` around the block size (64)."""
    import jax

    rng = np.random.default_rng(n)
    u = np.triu(rng.standard_normal((n, n))) / np.sqrt(n)
    u[np.arange(n), np.arange(n)] = 1.0 + rng.random(n)
    f = mk.WienerFactor(jnp.asarray(u), jnp.ones(n), var_pix_ref=1.0, lmax=2)
    b = rng.standard_normal((4, n))
    assert mk._solve_block(n) == 64
    ref = np.linalg.solve(u.T @ u, b.T).T
    got = np.asarray(mk._dense_solve(f, jnp.asarray(b)))
    assert np.max(np.abs(got - ref)) / np.max(np.abs(ref)) < 1e-12
    # d/dx of sum(b * solve(x)) is solve(b), whatever x.
    grad = np.asarray(jax.grad(lambda x: jnp.sum(b * mk._dense_solve(f, x)))(jnp.zeros((4, n))))
    assert np.max(np.abs(grad - ref)) / np.max(np.abs(ref)) < 1e-12


def test_dense_wiener_single_map_and_bandpower_shapes(dense_solve):
    """One ``(2, npix)`` map gives the stacked row to 1e-12 (a different solve shape, so not
    bitwise); ``masked_wiener_bb_dense`` returns ``(n, lmax+1)`` / ``(lmax+1,)``.
    """
    d = dense_solve
    f = mk.wiener_factor(d["normal"], d["cl_ee"], d["cl_bb"], lmax=_WLMAX, var_pix_ref=_WVAR)
    many = mk.masked_wiener_eb_alm_dense(d["qu"], d["invn"], f, nside=_WNS, lmax=_WLMAX)
    one = mk.masked_wiener_eb_alm_dense(d["qu"][1], d["invn"], f, nside=_WNS, lmax=_WLMAX)
    assert one.shape == many.shape[1:]
    assert float(jnp.max(jnp.abs(one - many[1])) / jnp.max(jnp.abs(many[1]))) < 1e-12
    cl = mk.masked_wiener_bb_dense(d["qu"], d["invn"], f, nside=_WNS, lmax=_WLMAX)
    assert cl.shape == (3, _WLMAX + 1)
    assert mk.masked_wiener_bb_dense(d["qu"][0], d["invn"], f, nside=_WNS,
                                     lmax=_WLMAX).shape == (_WLMAX + 1,)
    with pytest.raises(ValueError, match="lmax"):
        mk.masked_wiener_eb_alm_dense(d["qu"], d["invn"], f, nside=_WNS, lmax=_WLMAX - 1)


def test_dense_wiener_residual_flags_a_factor_for_another_filter(dense_solve):
    """The re-evaluated residual is ~1e-15 for the factor's own filter and O(1) for another.

    Measured: own filter <= 2.9e-15; var_pix_ref x2 0.50, a GAL50 mask 0.056-0.12,
    uniform hits 0.70-1.09. Gates 1e-12 and 1e-3, both far from ``tol`` = 1e-8.
    """
    d = dense_solve
    f = mk.wiener_factor(d["normal"], d["cl_ee"], d["cl_bb"], lmax=_WLMAX, var_pix_ref=_WVAR)

    def rel(w):
        _a, info = mk.masked_wiener_eb_alm_dense(d["qu"], w, f, nside=_WNS, lmax=_WLMAX,
                                                 return_info=True)
        assert np.all(np.asarray(info.n_iter) == 0)
        return np.asarray(info.rel_residual)

    assert np.all(rel(d["invn"]) < 1e-12)
    others = (
        mk.inv_noise_map(d["hits"], 2 * _WVAR, mask=d["mask"]),
        mk.inv_noise_map(d["hits"], _WVAR, mask=mk.galactic_mask(_WNS, 0.5)),
        mk.inv_noise_map(jnp.ones_like(d["hits"]), _WVAR, mask=d["mask"]),
    )
    for w in others:
        assert np.all(rel(w) > 1e-3)


def test_normal_matrix_mismatch_tells_the_right_matrix_from_a_wrong_one(dense_solve):
    """normal_matrix_mismatch is ~0 for the matrix's own operator and O(1) for another.

    Measured 4.3e-16 (gate 1e-12); 0.50 at 2x the noise and 0.32 on a GAL50 mask (gate 0.1).
    """
    d = dense_solve
    kw = dict(nside=_WNS, lmax=_WLMAX)
    assert mk.normal_matrix_mismatch(d["normal"], d["unit"], **kw) < 1e-12
    assert mk.normal_matrix_mismatch(d["normal"], 2.0 * d["unit"], **kw) > 0.1
    other = mk.inv_noise_map(d["hits"], 1.0, mask=mk.galactic_mask(_WNS, 0.5))
    assert mk.normal_matrix_mismatch(d["normal"], other, **kw) > 0.1


# ---------------------------------------------------------------------------
# slow: leakage, recovery and normalization on simulated skies
# ---------------------------------------------------------------------------

# nside=128 / lmax=192 covers the reionization (ℓ≲10) and recombination (ℓ~80) bumps.
_NS, _LMAX, _FWHM = 128, 192, 30.0
_ELL_MIN, _ELL_MAX = 2, 150


def _validation_setup():
    ls = load_lensing_spectra()
    ell = np.arange(_LMAX + 1)
    bl = np.asarray(beam_bl(jnp.asarray(ell, dtype=float), _FWHM))
    cl_ee = jnp.clip(ls.cl_ee_len[: _LMAX + 1], 0.0, None)
    cl_bb_len = jnp.clip(ls.cl_bb_len[: _LMAX + 1], 0.0, None)
    # beamed priors describe the (beamed) data covariance; the transfer function
    # absorbs the beam multiplicatively so debias recovers the unbeamed C_ℓ.
    cl_ee_p = cl_ee * bl**2
    cl_bb_p = cl_bb_len * bl**2
    spec = CMBSpectra()
    edges = _make_bin_edges(_ELL_MIN, _ELL_MAX, 2, 20)
    bm, centers = _build_bin_matrix(np.arange(_ELL_MIN, _ELL_MAX + 1), edges, "tophat")
    return ls, ell, bl, cl_ee, cl_bb_len, cl_ee_p, cl_bb_p, spec, bm, centers


def _estimate(qu, invn, cl_ee_p, cl_bb_p, bm, *, npix, var_pix, seed):
    noise = jnp.asarray(np.random.default_rng(seed).standard_normal((2, npix)) * np.sqrt(var_pix))
    cl = mk.masked_wiener_bb(qu + noise, invn, cl_ee_p, cl_bb_p, nside=_NS, lmax=_LMAX)
    return mk.bin_spectrum(cl, bm, _ELL_MIN)


def _b_only_qu(spec, r, seed):
    b = cmb_b_alm(spec, r, _LMAX, seed=seed)
    return cmb_eb_qu(jnp.zeros_like(b), b, _FWHM, _LMAX, _NS)


def _e_only_qu(cl_ee, seed):
    e = cmb_e_alm(cl_ee, _LMAX, seed=seed)
    return cmb_eb_qu(e, jnp.zeros_like(e), _FWHM, _LMAX, _NS)


@pytest.mark.slow
def test_purity_null_multimask():
    """E-only (B=0) input leaves recovered B below 5% of the lensing-BB floor.

    Asserted per bin and per sim, on two masks, in the signal-dominated limit. Measured
    ~2-7e-4; the 0.05 gate is a loose robustness bound.
    """
    _ls, _ell, _bl, cl_ee, cl_bb_len, cl_ee_p, cl_bb_p, _spec, bm, _c = _validation_setup()
    npix = hp.nside2npix(_NS)
    var_pix = 1e-5
    true_bb_floor = mk.bin_spectrum(cl_bb_len, bm, _ELL_MIN)

    for f_sky in (0.6, 0.4):
        mask = mk.galactic_mask(_NS, f_sky)
        invn = mk.inv_noise_map(jnp.ones(npix), var_pix, mask=mask)
        for s in range(2):
            rec = _estimate(
                _e_only_qu(cl_ee, 200 + s),
                invn,
                cl_ee_p,
                cl_bb_p,
                bm,
                npix=npix,
                var_pix=var_pix,
                seed=s + 50,
            )
            ratio = np.asarray(rec) / np.asarray(true_bb_floor)
            assert np.max(np.abs(ratio)) < 0.05, (f_sky, s, np.max(np.abs(ratio)))


@pytest.mark.slow
def test_fidelity_recovers_input_bb():
    """The transfer + leakage debias recovers the input BB of an E + B sky in the mean.

    F_b comes from 1000 noiseless B-only sims, the leakage from 1000 noiseless E-only ones, as
    in ``mc_cutsky_bandpowers``, and the recovery from 1000 others with noise, whose own power is
    subtracted. F_b absorbs the beam B_ℓ² and the Wiener gain. The sampling error is 1.8% in the
    lowest bin (one sim scatters by 40%) and 0.3% in the highest. Gates: 8%, and 2% above it.
    """
    nside, lmax, fwhm, r, n_sims = 32, 48, 180.0, 0.01, 1000
    npix, var_pix = hp.nside2npix(nside), 1e-5 / 16
    ell = np.arange(lmax + 1)
    bl2 = np.asarray(beam_bl(jnp.asarray(ell, dtype=float), fwhm)) ** 2
    ls, spec = load_lensing_spectra(), CMBSpectra()
    cl_ee = jnp.clip(ls.cl_ee_len[: lmax + 1], 0.0, None)
    cl_bb_len = jnp.clip(ls.cl_bb_len[: lmax + 1], 0.0, None)
    bm, _ = _build_bin_matrix(np.arange(2, 41), _make_bin_edges(2, 40, 2, 13), "tophat")
    true_b = mk.bin_spectrum(spec.cl_bb(jnp.asarray(ell, dtype=float), r), bm, 2)

    mask = mk.galactic_mask(nside, 0.6)
    unit = mk.inv_noise_map(jnp.ones(npix), 1.0, mask=mask)
    factor = mk.wiener_factor(
        mk.wiener_normal_matrix(unit, nside=nside, lmax=lmax),
        cl_ee * bl2, cl_bb_len * bl2, lmax=lmax, var_pix_ref=var_pix, overwrite=True)

    @jax.jit
    def estimate(alm_e, alm_b, noise, factor):
        qu = jax.vmap(lambda e, b: cmb_eb_qu(e, b, fwhm, lmax, nside))(alm_e, alm_b) + noise
        cl = mk.masked_wiener_bb_dense(qu, unit / var_pix, factor, nside=nside, lmax=lmax)
        return jax.vmap(lambda c: mk.bin_spectrum(c, bm, 2))(cl)

    def run(draw, seed0, noise_rms=0.0):
        """Binned estimates of ``n_sims`` skies, ``draw(seed) -> (alm_e, alm_b)``."""
        out = []
        for start in range(seed0, seed0 + n_sims, 50):
            e, b = zip(*[draw(s) for s in range(start, start + 50)], strict=True)
            noise = np.random.default_rng(start).normal(0.0, noise_rms, (50, 2, npix))
            out.append(estimate(jnp.stack(e), jnp.stack(b), jnp.asarray(noise), factor))
        return jnp.concatenate(out)

    zero = jnp.zeros(alm_size(lmax), dtype=complex)
    b_only = lambda s: (zero, cmb_b_alm(spec, r, lmax, seed=s))  # noqa: E731
    e_only = lambda s: (cmb_e_alm(cl_ee, lmax, seed=s), zero)  # noqa: E731

    transfer = mk.transfer_function(run(b_only, 0), true_b)
    assert np.all(np.asarray(transfer) > 0) and np.all(np.asarray(transfer) < 1.2)
    leak = mk.leakage_template(run(e_only, 10_000))
    rms = np.sqrt(var_pix)
    both = run(lambda s: (e_only(s)[0], b_only(s)[1]), 20_000, rms)
    noise = jnp.mean(run(lambda s: (zero, zero), 30_000, rms), axis=0)
    recovered = jnp.mean(mk.debias_bandpower(both - noise, transfer, leak), axis=0)
    ratio = np.asarray(recovered / true_b)
    print("recovered / input:", np.round(ratio, 4))
    assert abs(ratio[0] - 1.0) < 0.08, ratio
    assert np.all(np.abs(ratio[1:] - 1.0) < 0.02), ratio


@pytest.mark.slow
def test_namaster_mean_bandpower_crosscheck():
    """NaMaster's decoupled BB matches the analytic input to 30% in the median above ℓ=40.

    A B-only sim on a sharp mask, so plain MASTER (``purify_b=False``) applies.

    .. warning::
       This does not test the masked-Wiener estimator.
       ``transfer_function(rec[None, :], true_b)`` is ``rec / true_b`` for a single sim, so
       ``debiased`` equals ``true_b`` identically. The Wiener normalization is tested by
       :func:`test_fidelity_recovers_input_bb`, with a transfer from independent sims.
    """
    pymaster = pytest.importorskip("pymaster")
    _ls, ell, _bl, _cl_ee, _cl_bb_len, cl_ee_p, cl_bb_p, spec, bm, centers = _validation_setup()
    npix = hp.nside2npix(_NS)
    var_pix = 1e-5
    mask = mk.galactic_mask(_NS, 0.6)
    invn = mk.inv_noise_map(jnp.ones(npix), var_pix, mask=mask)

    b = cmb_b_alm(spec, 0.05, _LMAX, seed=7)
    qu = np.asarray(cmb_eb_qu(jnp.zeros_like(b), b, _FWHM, _LMAX, _NS))
    qu = qu + np.random.default_rng(7).standard_normal((2, npix)) * np.sqrt(var_pix)

    # NmtField's lmax must match the bin lmax (it defaults to 3·nside−1).
    fld = pymaster.NmtField(np.asarray(mask), [qu[0], qu[1]], spin=2, purify_b=False, lmax=_LMAX)
    edges = _make_bin_edges(_ELL_MIN, _ELL_MAX, 2, 20)
    bpws = np.full(_LMAX + 1, -1, dtype=int)
    for ib, (lo, hi) in enumerate(edges):
        bpws[lo : hi + 1] = ib
    bins = pymaster.NmtBin(
        bpws=bpws, ells=np.arange(_LMAX + 1), weights=np.ones(_LMAX + 1), lmax=_LMAX
    )
    wsp = pymaster.NmtWorkspace.from_fields(fld, fld, bins)
    cl_nmt = wsp.decouple_cell(pymaster.compute_coupled_cell(fld, fld))[3]  # BB
    nmt_b = cl_nmt[: len(centers)]

    # Equal to true_b by construction (see the warning above).
    cl_bb_true = jnp.clip(spec.cl_bb(jnp.asarray(ell, dtype=float), 0.05), 0.0, None)
    true_b = mk.bin_spectrum(cl_bb_true, bm, _ELL_MIN)
    rec = mk.bin_spectrum(
        mk.masked_wiener_bb(jnp.asarray(qu), invn, cl_ee_p, cl_bb_p, nside=_NS, lmax=_LMAX),
        bm,
        _ELL_MIN,
    )
    debiased = np.asarray(rec / mk.transfer_function(rec[None, :], true_b))

    # Skip the lowest, few-mode bins, where single-sim scatter is large.
    sel = np.asarray(centers) > 40
    ratio = debiased[sel] / nmt_b[sel]
    assert np.all(np.isfinite(ratio))
    assert np.abs(np.median(ratio) - 1.0) < 0.3, np.median(ratio)


# ---------------------------------------------------------------------------
# Differentiable mask families (the sky-coverage design axis)
# ---------------------------------------------------------------------------


def test_smooth_gal_cut_mask_is_differentiable_in_both_parameters():
    """The sigmoid mask's f_sky has finite gradients in the cut latitude and the width.

    gal_cut_mask / galactic_mask threshold with a comparison and carry no gradient.
    """
    import jax

    nside = 32
    d_bcut = float(jax.grad(
        lambda b: jnp.mean(mk.smooth_gal_cut_mask(nside, b, 5.0)))(25.0))
    d_width = float(jax.grad(
        lambda w: jnp.mean(mk.smooth_gal_cut_mask(nside, 25.0, w)))(5.0))
    assert np.isfinite(d_bcut) and np.isfinite(d_width)
    # cutting to higher |b| can only remove sky
    assert d_bcut < 0.0


def test_smooth_gal_cut_mask_f_sky_is_monotone_and_bounded():
    nside = 32
    f = [float(jnp.mean(mk.smooth_gal_cut_mask(nside, b, 5.0)))
         for b in (10.0, 20.0, 30.0, 40.0, 50.0)]
    assert all(a > b for a, b in itertools.pairwise(f)), f
    assert min(f) > 0.0 and max(f) < 1.0


def test_smooth_mask_approaches_the_sharp_cut_as_width_shrinks():
    """The sigmoid mask tends to gal_cut_mask as the width shrinks, in f_sky.

    Measured |f_sky - sharp| at nside=32, cut 25 deg: 9.1e-3 / 4.7e-3 / 4.5e-3 / 1.1e-5 at
    width 5 / 1 / 0.5 / 0.05 deg. It plateaus once the taper is narrower than the HEALPix
    ring spacing, so width_deg should stay at or above a pixel scale.
    """
    nside = 32
    sharp = np.asarray(mk.gal_cut_mask(nside, 25.0)).mean()
    wide = np.abs(np.asarray(mk.smooth_gal_cut_mask(nside, 25.0, 5.0)).mean() - sharp)
    narrow = np.abs(np.asarray(mk.smooth_gal_cut_mask(nside, 25.0, 0.05)).mean() - sharp)
    assert wide < 2e-2, wide
    assert narrow < 1e-4, narrow
    assert narrow < wide


def test_admission_rank_and_level_sets_reproduce_a_nested_family():
    """At integer t with a narrow width, the level set IS the family member."""
    nside = 32
    cuts = [10.0, 20.0, 30.0, 40.0]
    stack = jnp.stack([mk.gal_cut_mask(nside, c) for c in cuts])
    rank = mk.admission_rank(stack)
    assert set(np.asarray(rank).astype(int).tolist()) == {0, 1, 2, 3, 4}

    # rank >= k <=> admitted by the k most permissive cuts
    for k, cut in enumerate(sorted(cuts), start=1):
        recovered = np.asarray(mk.level_set_mask(rank, k - 0.5, width=1e-3))
        np.testing.assert_allclose(recovered, np.asarray(mk.gal_cut_mask(nside, cut)),
                                   atol=1e-6)


def test_level_set_mask_f_sky_is_monotone_in_t():
    """f_sky does not increase with t, so the design coordinate has no folds."""
    nside = 32
    rank = mk.admission_rank(
        jnp.stack([mk.gal_cut_mask(nside, c) for c in (10.0, 20.0, 30.0, 40.0)]))
    f = [float(jnp.mean(mk.level_set_mask(rank, t))) for t in np.arange(-0.5, 4.0, 0.5)]
    assert all(a >= b for a, b in itertools.pairwise(f)), f


def test_admission_rank_rejects_a_non_nested_family():
    """A non-nested stack raises, unless check=False.

    Its rank field would look well-formed, but the level sets would not be the input masks.
    """
    nside = 32
    overlapping = jnp.stack([mk.gal_cut_mask(nside, 20.0),
                             1.0 - mk.gal_cut_mask(nside, 40.0)])
    with pytest.raises(ValueError, match="not nested"):
        mk.admission_rank(overlapping)
    assert mk.admission_rank(overlapping, check=False).shape == (hp.nside2npix(nside),)
