"""Tests for augr.spectrum_stages: the cut-sky Monte-Carlo spectrum stage.

Most tests run at nside 16 / lmax 24 with ``fg_model=None`` or synthetic foregrounds, so
none needs PySM. They cover the eager and traced forwards, the masked-Wiener (CG and
dense) and MASTER estimators, the foreground-residual legs, gradients, checkpointing,
batching and device sharding. ``test_purity_null_through_cleaner`` (slow, nside 64)
checks that E→B leakage through the full cleaner stays below the lensing-BB floor.

Requires jht (the [masking] extra) and ducc0 (the SHTs).
"""

from __future__ import annotations

import dataclasses
import functools
import os

import numpy as np
import pytest

pytest.importorskip("jht")
pytest.importorskip("ducc0")

import jax
import jax.numpy as jnp

from augr import masking as mk
from augr.cleaning import cmilc_cleaner, nilc_cleaner
from augr.config import cleaned_map_instrument
from augr.delensing import load_lensing_spectra
from augr.foregrounds import NullForegroundModel
from augr.instrument import beam_bl
from augr.signal import SignalModel
from augr.spectra import CMBSpectra
from augr.spectrum_stages import (
    _edges_from_bin_matrix,
    beamed_prior,
    cutsky_bb_bandpower,
    make_cutsky_mc_context,
    mc_cutsky_bandpowers,
    mc_cutsky_cov_traced,
    share_constant_fg,
)

FREQS = (90.0, 150.0, 220.0)
BEAMS = (40.0, 30.0, 20.0)
W_INV = (1e-4, 8e-5, 1.2e-4)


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


def _priors(lmax):
    ls = load_lensing_spectra()
    cl_ee = jnp.clip(ls.cl_ee_len[: lmax + 1], 0.0, None)
    cl_bb = jnp.clip(ls.cl_bb_len[: lmax + 1], 0.0, None)
    return cl_ee, cl_bb


# --- fast --------------------------------------------------------------------


def test_beamed_prior_scales_by_bc_squared() -> None:
    lmax = 24
    cl = jnp.ones(lmax + 1)
    bc = 30.0
    out = beamed_prior(cl, bc, lmax)
    expected = beam_bl(jnp.arange(lmax + 1, dtype=float), bc) ** 2
    assert out.shape == (lmax + 1,)
    np.testing.assert_allclose(np.asarray(out), np.asarray(expected), rtol=1e-12)


def test_cutsky_bb_bandpower_shape_finite() -> None:
    import jax

    nside, lmax = 16, 24
    cl_ee, cl_bb = _priors(lmax)
    bc = float(min(BEAMS))
    qu = jax.random.normal(jax.random.PRNGKey(0), (2, 12 * nside * nside)) * 1e-2
    mask = mk.galactic_mask(nside, 0.6)
    invn = mk.inv_noise_map(jnp.ones(12 * nside * nside), 1e-4, mask=mask)
    bm = _bin_matrix(2, 24, 8, 2)
    out = cutsky_bb_bandpower(
        qu,
        invn,
        beamed_prior(cl_ee, bc, lmax),
        beamed_prior(cl_bb, bc, lmax),
        bin_matrix=bm,
        ell_min=2,
        nside=nside,
        lmax=lmax,
    )
    assert out.shape == (bm.shape[0],)
    assert bool(jnp.all(jnp.isfinite(out)))


def _run_mc(n_sims, *, nside=16, lmax=24, ell_max=24, delta_ell=8, ell_per_bin_below=2, workers=1,
            **mc_kw):
    cl_ee, cl_bb = _priors(lmax)
    bm = _bin_matrix(2, ell_max, delta_ell, ell_per_bin_below)
    true_b = mk.bin_spectrum(
        jnp.clip(CMBSpectra().cl_bb(jnp.arange(lmax + 1, dtype=float), 0.0), 0.0, None), bm, 2
    )
    return mc_cutsky_bandpowers(
        cleaner=nilc_cleaner(clean_e=True),
        freqs_ghz=FREQS,
        beam_fwhm_arcmin=BEAMS,
        w_inv=W_INV,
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
        workers=workers,
        **mc_kw,
    )


@pytest.mark.slow
def test_mc_workers_parity() -> None:
    """workers=2 (spawn pool) is bit-identical to serial; each sim has its own seed."""
    serial = _run_mc(8, workers=1)
    parallel = _run_mc(8, workers=2)
    assert np.array_equal(serial.debiased_bandpowers, parallel.debiased_bandpowers)
    assert np.array_equal(serial.rec_full, parallel.rec_full)


@pytest.mark.slow
def test_mc_cutsky_bandpowers_shapes_and_covariance() -> None:
    res = _run_mc(12)
    n_bins = res.transfer.shape[0]
    assert res.debiased_bandpowers.shape == (12, n_bins)
    assert res.covariance.shape == (n_bins, n_bins)
    assert np.allclose(res.covariance, res.covariance.T)  # symmetric
    assert np.all(np.linalg.eigvalsh(res.covariance) > 0)  # positive-definite
    assert np.all(np.isfinite(res.transfer)) and np.all(res.transfer > 0)
    assert res.f_sky == pytest.approx(0.6, abs=0.02)
    assert res.var_pix_ref > 0
    assert res.rec_transfer.shape == (12, n_bins)


@pytest.mark.slow
def test_analytic_transfer_matches_the_mc_transfer() -> None:
    """``masking.analytic_transfer`` from the exact ``K`` == the NILC MC transfer ``F_b``.

    ``K`` is built for the run's own filter (``var_pix_ref``, B_c-beamed priors, mask,
    uniform hits), so this checks that the cleaned CMB-B reaches the filter at unit gain
    and that both follow the same beam and truth conventions. Per-bin z uses the per-sim
    ``rec_transfer`` spread. Measured at 16 sims: |z| <= 1.32 with ``K``, 5.8-8.6 with its
    diagonal alone; gates max |z| < 3.5 and > 5.
    """
    lmax, nside, n_sims = 24, 16, 16
    res = _run_mc(n_sims)
    cl_ee, cl_bb = _priors(lmax)
    bc = float(min(BEAMS))
    invn = mk.inv_noise_map(jnp.ones(12 * nside**2), res.var_pix_ref,
                            mask=mk.galactic_mask(nside, 0.6))
    K = mk.wiener_bb_response(
        mk.wiener_normal_matrix(invn, nside=nside, lmax=lmax),
        beamed_prior(cl_ee, bc, lmax), beamed_prior(cl_bb, bc, lmax), lmax=lmax,
    )
    bm = _bin_matrix(2, 24, 8, 2)
    c_true = np.clip(np.asarray(CMBSpectra().cl_bb(jnp.arange(lmax + 1, dtype=float), 0.0)), 0.0, None)
    per_sim = res.rec_transfer / np.asarray(mk.bin_spectrum(c_true, bm, 2))[None, :]
    np.testing.assert_allclose(per_sim.mean(0), res.transfer, rtol=1e-12)
    err = per_sim.std(0, ddof=1) / np.sqrt(n_sims)

    def z(kernel):
        f = mk.analytic_transfer(kernel, bm, 2, common_fwhm_arcmin=bc, true_cl_bb=c_true)
        return (f - res.transfer) / err

    assert np.max(np.abs(z(K))) < 3.5
    assert np.max(np.abs(z(np.diag(np.diag(K))))) > 5.0


@pytest.mark.slow
def test_mc_hartlap_guard_raises_for_too_few_sims() -> None:
    # n_bins = 3 here, so n_sims = 4 <= n_bins + 2 trips the Hartlap guard.
    with pytest.raises(ValueError, match="Hartlap"):
        _run_mc(4)


# --- slow: purity null through the full cleaner ------------------------------


@pytest.mark.slow
def test_purity_null_through_cleaner() -> None:
    """E→B leakage through the cleaner and the Wiener filter is below 10% of the lensing BB.

    ``res.leakage`` is the E-only leg's mean: the cleaned CMB-E projected through each sim's
    weights, then masked-Wiener filtered. Dividing by the transfer puts it on the
    beam-free scale of the floor.
    """
    # lmax stays within jht's validated ceiling (1.5*nside); above it the Wiener
    # accuracy degrades and inflates the leakage.
    nside, lmax = 64, 96
    _cl_ee, cl_bb = _priors(lmax)
    res = _run_mc(16, nside=nside, lmax=lmax, ell_max=80, delta_ell=20, ell_per_bin_below=2)
    bm = _bin_matrix(2, 80, 20, 2)
    floor = np.asarray(mk.bin_spectrum(cl_bb, bm, 2))
    # The transfer absorbs the filter suppression and B_c^2.
    leak_true = np.asarray(res.leakage) / np.asarray(res.transfer)
    ratio = np.abs(leak_true) / floor
    # Largest in the lowest bin (ℓ≲21), ~0.08 of the floor; <1% above the bump.
    assert np.max(ratio) < 0.1, (
        f"E->B leakage not sub-dominant: max leak/floor = {np.max(ratio):.3e}"
    )


# --- differentiable (jax.grad-in-w_inv) cut-sky MC ---------------------------


def _traced_setup(n_sims, *, nside=16, lmax=24, ell_max=24, delta_ell=8, ell_per_bin_below=2,
                  **ctx_kw):
    """A Wiener CutskyMCContext + cleaner with _run_mc's tiny CMB-only config."""
    cl_ee, cl_bb = _priors(lmax)
    bm = _bin_matrix(2, ell_max, delta_ell, ell_per_bin_below)
    true_b = mk.bin_spectrum(
        jnp.clip(CMBSpectra().cl_bb(jnp.arange(lmax + 1, dtype=float), 0.0), 0.0, None), bm, 2
    )
    cleaner = nilc_cleaner(clean_e=True)
    ctx = make_cutsky_mc_context(
        cleaner=cleaner,
        freqs_ghz=FREQS,
        beam_fwhm_arcmin=BEAMS,
        w_inv=W_INV,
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
        estimator="wiener",
        **ctx_kw,
    )
    return ctx, cleaner


@pytest.mark.slow
def test_traced_matches_forward_covariance() -> None:
    """mc_cutsky_cov_traced reproduces mc_cutsky_bandpowers at the fiducial w_inv.

    Same seeds and math, but ``lax.map`` and the python loop fuse differently in XLA, and
    the CG solve amplifies that difference to its own tolerance. The agreement tracks the
    Wiener tol: max relative difference 1.0e-6 / 9.6e-9 / 3.3e-11 at tol 1e-8 / 1e-10 /
    1e-12. Gate 1e-5 at the default 1e-8.
    """
    ctx, cleaner = _traced_setup(12)
    traced = mc_cutsky_cov_traced(jnp.asarray(W_INV), ctx, cleaner)
    fwd = _run_mc(12)
    np.testing.assert_allclose(
        np.asarray(traced.covariance), np.asarray(fwd.covariance), rtol=1e-5, atol=1e-16
    )
    np.testing.assert_allclose(
        np.asarray(traced.debiased_bandpowers),
        np.asarray(fwd.debiased_bandpowers),
        rtol=1e-5,
        atol=1e-16,
    )
    assert traced.f_sky == pytest.approx(fwd.f_sky)


@pytest.mark.slow
def test_traced_sigma_r_grad_in_w_inv() -> None:
    """jax.grad of the map-based sigma(r) w.r.t. w_inv is finite and matches FD to 5%.

    Path: w_inv -> cut-sky MC component separation -> sample covariance ->
    sigma_r_from_external_cov. The noise keys are fixed, so autodiff and the central
    difference see the same sims.
    """
    import jax

    from augr.optimize import make_optimization_context, sigma_r_from_external_cov

    ctx, cleaner = _traced_setup(12)
    opt_ctx = make_optimization_context(
        cleaned_map_instrument(f_sky=0.6),
        NullForegroundModel(),
        CMBSpectra(),
        {"r": 0.0, "A_lens": 1.0},
        priors={},
        fixed_params=[],
        ell_min=2,
        ell_max=24,
        delta_ell=8,
        ell_per_bin_below=2,
    )

    def loss(w):
        cov = mc_cutsky_cov_traced(w, ctx, cleaner).covariance
        return sigma_r_from_external_cov(cov, opt_ctx)

    w0 = jnp.asarray(W_INV)
    s0 = float(loss(w0))
    assert np.isfinite(s0) and s0 > 0

    g = jax.grad(loss)(w0)
    assert bool(jnp.all(jnp.isfinite(g)))

    h = 0.05 * float(w0[0])
    g_fd0 = (float(loss(w0.at[0].add(h))) - float(loss(w0.at[0].add(-h)))) / (2 * h)
    np.testing.assert_allclose(float(g[0]), g_fd0, rtol=0.05)


@pytest.mark.slow
def test_traced_cov_jit_matches_eager() -> None:
    """mc_cutsky_cov_traced under jax.jit, with traced beams, matches eager to 1e-6."""
    import jax

    ctx, cleaner = _traced_setup(8)
    w0 = jnp.asarray(W_INV)
    bf = jnp.asarray(BEAMS)
    bp = jnp.ones(len(BEAMS))

    def cov_of(w, a, b):
        return mc_cutsky_cov_traced(w, ctx, cleaner, beam_fwhm=a, beam_p=b).covariance

    cov_eager = cov_of(w0, bf, bp)
    cov_jit = jax.jit(cov_of)(w0, bf, bp)
    np.testing.assert_allclose(np.asarray(cov_jit), np.asarray(cov_eager), rtol=1e-6, atol=1e-30)


# --- masked-Wiener preconditioner + convergence check ------------------------


def test_wiener_context_builds_the_preconditioner() -> None:
    """Wiener contexts carry a preconditioner by default; MASTER and opt-out carry none.

    Spin-2 DOFs with ``l <= ell_split`` number ``2((ell_split+1)^2 - 4)``; the default 32
    exceeds lmax=24 here, so the block is the whole operator.
    """
    ctx, cleaner = _traced_setup(6)
    assert ctx.wiener_precond.low_idx.shape == (2 * (25**2 - 4),)
    vpr = ctx.var_pix_ref  # skip the setup clean on the rebuilds
    ctx8, _ = _traced_setup(6, wiener_ell_split=8, var_pix_ref=vpr)
    assert ctx8.wiener_precond.low_idx.shape == (2 * (9**2 - 4),)
    off, _ = _traced_setup(6, wiener_precond=False, var_pix_ref=vpr)
    assert off.wiener_precond is None
    master = make_cutsky_mc_context(cleaner=cleaner, estimator="master", **_ctx_kwargs(6))
    assert master.wiener_precond is None


def test_traced_wiener_records_convergence_and_raises_when_truncated() -> None:
    """A truncated solve raises in the traced forward; ``wiener_check=False`` only records.

    ``ell_split=8`` keeps the preconditioned CG iterative (the default block is exact at
    lmax=24). The record-only arm shows that the same context does truncate.
    """
    ctx, cleaner = _traced_setup(6, wiener_ell_split=8)
    w = jnp.asarray(W_INV)
    ok = mc_cutsky_cov_traced(w, ctx, cleaner)
    assert 0 < float(ok.wiener_max_rel_residual) <= ctx.tol
    assert 0 < int(ok.wiener_max_n_iter) < ctx.max_iter

    trunc, _ = _traced_setup(6, wiener_ell_split=8, max_iter=3, var_pix_ref=ctx.var_pix_ref)
    with pytest.raises(RuntimeError, match="did not converge"):
        np.asarray(mc_cutsky_cov_traced(w, trunc, cleaner).covariance)
    rec = mc_cutsky_cov_traced(w, trunc, cleaner, wiener_check=False)
    assert float(rec.wiener_max_rel_residual) > trunc.tol
    assert int(rec.wiener_max_n_iter) == 3


@pytest.mark.slow
def test_traced_wiener_truncation_raises_under_jit_and_grad() -> None:
    """The ``eqx.error_if`` guard survives ``jax.jit`` and ``jax.grad``."""
    import jax

    trunc, cleaner = _traced_setup(6, wiener_ell_split=8, max_iter=3)
    w = jnp.asarray(W_INV)
    with pytest.raises(RuntimeError, match="did not converge"):
        np.asarray(jax.jit(lambda v: mc_cutsky_cov_traced(v, trunc, cleaner).covariance)(w))
    with pytest.raises(RuntimeError, match="did not converge"):
        np.asarray(jax.grad(
            lambda v: jnp.sum(mc_cutsky_cov_traced(v, trunc, cleaner).covariance))(w))


@pytest.mark.slow
def test_eager_mc_records_convergence_and_raises_when_truncated() -> None:
    """mc_cutsky_bandpowers reports its worst solve, and raises on a truncated one."""
    res = _run_mc(6, wiener_ell_split=8)
    assert 0 < res.wiener_max_rel_residual <= 1e-8
    assert 0 < res.wiener_max_n_iter < 1000
    with pytest.raises(RuntimeError, match="did not converge"):
        _run_mc(6, wiener_ell_split=8, max_iter=3, var_pix_ref=res.var_pix_ref)


# Two converged Wiener paths agree only to the CG-tolerance floor (tol 1e-8).
# Measured max|a-b| / max|b|: debiased 2.9e-7, covariance 5.1e-7, transfer 3.0e-9,
# leakage 3.5e-6, sigma(r) gradient 3.6e-7.
_PRECOND_FLOOR = 1e-5


def _max_rel(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


@pytest.mark.slow
def test_preconditioned_forward_matches_the_unpreconditioned_solve() -> None:
    """The preconditioner changes iteration counts (44 vs 201), not the solution.

    Both arms converge (the plain one at ``max_iter=5000``) on the same sims and filter.
    """
    pc, cleaner = _traced_setup(8, wiener_ell_split=8)
    plain, _ = _traced_setup(8, wiener_precond=False, max_iter=5000, var_pix_ref=pc.var_pix_ref)
    w = jnp.asarray(W_INV)
    a = mc_cutsky_cov_traced(w, pc, cleaner)
    b = mc_cutsky_cov_traced(w, plain, cleaner)
    for name in ("debiased_bandpowers", "covariance", "transfer", "leakage"):
        assert _max_rel(getattr(a, name), getattr(b, name)) < _PRECOND_FLOOR, name
    assert int(a.wiener_max_n_iter) < int(b.wiener_max_n_iter) // 2


@pytest.mark.slow
def test_preconditioned_gradient_matches_and_backward_solves_converge() -> None:
    """jax.grad of sigma(r) agrees with and without the preconditioner, and at 5x budget.

    jht reports nothing about the backward pass's transpose solves, which need more
    iterations than the forward ones. Bitwise equality at ``max_iter`` 1000 and 5000 shows
    they converged inside the default.
    """
    import jax

    from augr.optimize import make_optimization_context, sigma_r_from_external_cov

    pc, cleaner = _traced_setup(8, wiener_ell_split=8)
    vpr = pc.var_pix_ref
    plain, _ = _traced_setup(8, wiener_precond=False, max_iter=5000, var_pix_ref=vpr)
    big, _ = _traced_setup(8, wiener_ell_split=8, max_iter=5000, var_pix_ref=vpr)
    opt_ctx = make_optimization_context(
        cleaned_map_instrument(f_sky=0.6), NullForegroundModel(), CMBSpectra(),
        {"r": 0.0, "A_lens": 1.0}, priors={}, fixed_params=[], ell_min=2, ell_max=24,
        delta_ell=8, ell_per_bin_below=2,
    )

    def grad_for(ctx):
        return np.asarray(jax.grad(lambda w: sigma_r_from_external_cov(
            mc_cutsky_cov_traced(w, ctx, cleaner).covariance, opt_ctx))(jnp.asarray(W_INV)))

    g = grad_for(pc)
    assert np.all(np.isfinite(g))
    assert _max_rel(g, grad_for(plain)) < _PRECOND_FLOOR
    assert np.array_equal(g, grad_for(big))


# --- masked-Wiener dense direct solve ----------------------------------------
#
# _traced_setup's binary f_sky = 0.6 mask with non-uniform hits and a two-component
# isotropic foreground, so every leg (data, CMB-B, CMB-E, FG total, per component)
# goes through the solve. The CG reference uses ell_split=8 so that it iterates.

_DENSE_NS, _DENSE_LMAX = 16, 24


@functools.lru_cache(maxsize=1)
def _dense_inputs(n_sims):
    hits = jnp.asarray(np.linspace(1.0, 3.0, 12 * _DENSE_NS**2))
    comps = jnp.stack([_isotropic_fg(n_sims + 1, _DENSE_LMAX, slope=1.5),
                       _isotropic_fg(n_sims + 1, _DENSE_LMAX, slope=-3.0, seed0=77_000)], axis=1)
    unit = mk.inv_noise_map(hits, 1.0, mask=mk.galactic_mask(_DENSE_NS, 0.6))
    normal = mk.wiener_normal_matrix(unit, nside=_DENSE_NS, lmax=_DENSE_LMAX)
    return hits, comps, normal


def _dense_setup(n_sims, **ctx_kw):
    """(dense ctx, cleaner, kwargs that rebuild the same sims and filter for a CG twin)."""
    hits, comps, normal = _dense_inputs(n_sims)
    kw = dict(hit_map=hits, fg_comp_eb_alm=comps)
    ctx, cleaner = _traced_setup(n_sims, wiener_solver="dense", wiener_normal=normal, **kw,
                                 **ctx_kw)
    return ctx, cleaner, dict(kw, var_pix_ref=ctx.var_pix_ref)


def test_dense_context_carries_a_factor_and_validates_its_inputs(tmp_path) -> None:
    """A dense context holds a factor for its own ``var_pix_ref`` and no preconditioner; a
    ``.npy`` path gives the same factor bit for bit; bad configurations raise.
    """
    ctx, cleaner, kw = _dense_setup(6)
    assert ctx.wiener_solver == "dense" and ctx.wiener_precond is None
    assert ctx.wiener_factor.var_pix_ref == ctx.var_pix_ref
    _hits, _comps, normal = _dense_inputs(6)
    path = tmp_path / "normal.npy"
    np.save(path, normal)
    from_path, _ = _traced_setup(6, wiener_solver="dense", wiener_normal=str(path), **kw)
    assert np.array_equal(np.asarray(from_path.wiener_factor.chol_t),
                          np.asarray(ctx.wiener_factor.chol_t))
    assert np.array_equal(np.load(path), normal)  # the caller's array was not touched

    with pytest.raises(ValueError, match="'cg' or 'dense'"):
        _traced_setup(6, wiener_solver="direct", **kw)
    with pytest.raises(ValueError, match="needs wiener_normal"):
        _traced_setup(6, wiener_solver="dense", **kw)
    with pytest.raises(ValueError, match="does not describe"):
        _traced_setup(6, wiener_solver="dense", wiener_normal=2.0 * normal, **kw)
    with pytest.raises(ValueError, match="estimator='wiener' only"):
        make_cutsky_mc_context(cleaner=cleaner, estimator="master", wiener_solver="dense",
                               wiener_normal=normal, **_ctx_kwargs(6))


def test_dense_context_factors_on_the_host_on_a_gpu_backend(monkeypatch) -> None:
    """A dense context factors on the host even on a GPU backend, unless asked otherwise.

    jax's GPU Cholesky has returned wrong factors for large matrices (n ~ 74,000, lmax 192),
    so the device route is opt-in.
    """
    calls = []
    real = mk.wiener_factor

    def spy(*args, **kwargs):
        calls.append(kwargs["on_device"])
        return real(*args, **kwargs)

    monkeypatch.setattr(mk, "wiener_factor", spy)
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    hits, comps, normal = _dense_inputs(6)
    kw = dict(hit_map=hits, fg_comp_eb_alm=comps, wiener_solver="dense", wiener_normal=normal)
    host, _ = _traced_setup(6, **kw)
    _traced_setup(6, wiener_factor_on_device=True, var_pix_ref=host.var_pix_ref, **kw)
    assert calls == [False, True]


_DENSE_OUTPUTS = ("debiased_bandpowers", "covariance", "transfer", "leakage",
                  "fg_residual_bandpower", "fg_residual_components", "rec_transfer")


@pytest.mark.slow
def test_dense_forward_matches_the_converged_cg() -> None:
    """Every output of the dense forward == the CG forward at tol 1e-14, same sims and filter.

    The gap is the CG's own error, falling ~100x per 100x in tol. At tol 1e-14 measured
    max|Δ| / max|ref| <= 3.9e-13; gate 1e-10. The tol-1e-10 arm (debiased 5.0e-10) shows
    that the comparison resolves CG error.
    """
    ctx, cleaner, kw = _dense_setup(6)
    w = jnp.asarray(W_INV)
    a = mc_cutsky_cov_traced(w, ctx, cleaner, fg_residual=True)
    assert int(a.wiener_max_n_iter) == 0 and float(a.wiener_max_rel_residual) < 1e-12
    cg, _ = _traced_setup(6, wiener_ell_split=8, tol=1e-14, max_iter=50000, **kw)
    b = mc_cutsky_cov_traced(w, cg, cleaner, fg_residual=True)
    assert int(b.wiener_max_n_iter) > 5
    for name in _DENSE_OUTPUTS:
        assert _max_rel(getattr(a, name), getattr(b, name)) < 1e-10, name
    loose, _ = _traced_setup(6, wiener_ell_split=8, tol=1e-10, max_iter=50000, **kw)
    c = mc_cutsky_cov_traced(w, loose, cleaner, fg_residual=True)
    tight_gap = _max_rel(a.debiased_bandpowers, b.debiased_bandpowers)
    assert _max_rel(a.debiased_bandpowers, c.debiased_bandpowers) > 10 * tight_gap


def test_dense_forward_raises_on_a_filter_it_was_not_built_for() -> None:
    """The residual guard fires when ``inv_noise`` and the factor disagree, naming the
    residual's decade. With ``wiener_check=False`` nothing is checked and the residual
    reads NaN.
    """
    ctx, cleaner, _kw = _dense_setup(6)
    bad = dataclasses.replace(ctx, inv_noise=2.0 * ctx.inv_noise)
    w = jnp.asarray(W_INV)
    with pytest.raises(RuntimeError, match=r"residual in \[1e-1, 1e0\) \(tol 1e-08\)"):
        np.asarray(mc_cutsky_cov_traced(w, bad, cleaner).covariance)
    rec = mc_cutsky_cov_traced(w, bad, cleaner, wiener_check=False)
    assert np.isnan(float(rec.wiener_max_rel_residual))


def test_dense_residual_decades() -> None:
    """Each residual maps to the message naming its decade, non-finite to the NaN one; the
    check fires above ``tol`` and on NaN.
    """
    from augr.spectrum_stages import _dense_residual_bad, _dense_residual_msgs, _residual_decade

    bad = [bool(_dense_residual_bad(jnp.asarray(r), 1e-8)) for r in (1e-9, 1e-8, 2e-8, np.nan)]
    assert bad == [False, False, True, True]
    msgs = _dense_residual_msgs(1e-8)
    for rel, span in [(3e-16, "[1e-16, 1e-15)"), (2e-7, "[1e-7, 1e-6)"), (0.5, "[1e-1, 1e0)"),
                      (1.0, "[1e0, 1e1)"), (1e5, ">= 1e2"), (1e-20, "[1e-16, 1e-15)"),
                      (np.nan, "NaN or inf"), (np.inf, "NaN or inf")]:
        assert span in msgs[int(_residual_decade(jnp.asarray(rel)))], (rel, span)


@pytest.mark.slow
def test_dense_gradient_matches_the_converged_cg() -> None:
    """``jax.grad`` of sigma(r) in ``w_inv``: dense vs CG at tol 1e-14.

    Measured 2.5e-14, and 1.7e-11 at tol 1e-12 (the CG's error); gate 1e-11.
    """
    from augr.optimize import make_optimization_context, sigma_r_from_external_cov

    ctx, cleaner, kw = _dense_setup(8)
    cg, _ = _traced_setup(8, wiener_ell_split=8, tol=1e-14, max_iter=50000, **kw)
    opt_ctx = make_optimization_context(
        cleaned_map_instrument(f_sky=0.6), NullForegroundModel(), CMBSpectra(),
        {"r": 0.0, "A_lens": 1.0}, priors={}, fixed_params=[], ell_min=2, ell_max=24,
        delta_ell=8, ell_per_bin_below=2,
    )

    def grad_for(c):
        return np.asarray(jax.grad(lambda w: sigma_r_from_external_cov(
            mc_cutsky_cov_traced(w, c, cleaner).covariance, opt_ctx))(jnp.asarray(W_INV)))

    g = grad_for(ctx)
    assert np.all(np.isfinite(g)) and np.any(g != 0.0)
    assert _max_rel(g, grad_for(cg)) < 1e-11


@pytest.mark.slow
def test_dense_sim_batch_agrees_with_the_unbatched_map() -> None:
    """``sim_batch`` 2 / 3 on the dense branch, values and gradient. Measured <= 5.0e-15
    (leakage) and 2.1e-15 (gradient); gate 1e-12."""
    ctx, cleaner, _kw = _dense_setup(6)
    w = jnp.asarray(W_INV)
    ref = mc_cutsky_cov_traced(w, ctx, cleaner, fg_residual=True)
    g_ref = jax.grad(lambda v: _sq_cov(v, ctx, cleaner))(w)
    for b in (2, 3):
        got = mc_cutsky_cov_traced(w, ctx, cleaner, fg_residual=True, sim_batch=b)
        for name in ("debiased_bandpowers", "covariance", "leakage", "fg_residual_components"):
            assert _max_rel(getattr(got, name), getattr(ref, name)) < 1e-12, (b, name)
        g = jax.grad(lambda v, bb=b: _sq_cov(v, ctx, cleaner, sim_batch=bb))(w)
        assert _max_rel(g, g_ref) < 1e-12, b


# --- MASTER estimator path ---------------------------------------------------


def _master_setup(n_sims, *, nside=16, lmax=24, ell_max=24, delta_ell=8):
    """As _traced_setup, but estimator='master' and a smooth mask.

    MASTER needs a tapered mask: a hard step puts ~1.6e-3 of its power above the band limit,
    a resolved taper 1.7e-8.
    """
    cl_ee, cl_bb = _priors(lmax)
    bm = _bin_matrix(2, ell_max, delta_ell, 2)
    true_b = mk.bin_spectrum(
        jnp.clip(CMBSpectra().cl_bb(jnp.arange(lmax + 1, dtype=float), 0.0), 0.0, None), bm, 2
    )
    cleaner = nilc_cleaner(clean_e=True)
    ctx = make_cutsky_mc_context(
        cleaner=cleaner, freqs_ghz=FREQS, beam_fwhm_arcmin=BEAMS, w_inv=W_INV,
        nside=nside, lmax=lmax, mask=mk.smooth_gal_cut_mask(nside, 25.0, 8.0),
        cl_ee=cl_ee, cl_bb_prior_unbeamed=cl_bb, bin_matrix=bm, ell_min=2,
        true_bb_binned=true_b, n_sims=n_sims, base_seed=0, fg_model=None, r_in=0.0,
        estimator="master",
    )
    return ctx, cleaner


def _ctx_kwargs(n_sims, *, nside=16, lmax=24, ell_max=24, delta_ell=8):
    """The _master_setup kwargs without cleaner / estimator."""
    cl_ee, cl_bb = _priors(lmax)
    bm = _bin_matrix(2, ell_max, delta_ell, 2)
    true_b = mk.bin_spectrum(
        jnp.clip(CMBSpectra().cl_bb(jnp.arange(lmax + 1, dtype=float), 0.0), 0.0, None),
        bm, 2,
    )
    return dict(
        freqs_ghz=FREQS, beam_fwhm_arcmin=BEAMS, w_inv=W_INV, nside=nside, lmax=lmax,
        mask=mk.smooth_gal_cut_mask(nside, 25.0, 8.0), cl_ee=cl_ee,
        cl_bb_prior_unbeamed=cl_bb, bin_matrix=bm, ell_min=2, true_bb_binned=true_b,
        n_sims=n_sims, base_seed=0, fg_model=None, r_in=0.0,
    )


def test_master_context_skips_the_var_pix_ref_setup_clean():
    """MASTER uses no inverse-noise filter, so its context runs no setup clean.

    The cleaner's calls are counted: 0 for MASTER, whose var_pix_ref and inv_noise are None,
    and 1 for Wiener, which has both.
    """
    kw = _ctx_kwargs(6)
    calls = {"n": 0}
    base = nilc_cleaner(clean_e=True)

    def counting(*a, **k):
        calls["n"] += 1
        return base(*a, **k)

    for estimator, expected in (("master", 0), ("wiener", 1)):
        calls["n"] = 0
        ctx = make_cutsky_mc_context(cleaner=counting, estimator=estimator, **kw)
        assert calls["n"] == expected, f"{estimator}: cleaner ran {calls['n']} times"
        if estimator == "master":
            assert ctx.var_pix_ref is None
            assert ctx.inv_noise is None
        else:
            assert ctx.var_pix_ref is not None
            assert ctx.inv_noise is not None


def test_master_bandpowers_are_unchanged_by_skipping_the_setup_clean():
    """MASTER's covariance is byte-identical with and without a supplied var_pix_ref."""
    kw = _ctx_kwargs(6)
    cleaner = nilc_cleaner(clean_e=True)
    wiener = make_cutsky_mc_context(cleaner=cleaner, estimator="wiener", **kw)

    skipped = make_cutsky_mc_context(cleaner=cleaner, estimator="master", **kw)
    supplied = make_cutsky_mc_context(
        cleaner=cleaner, estimator="master",
        var_pix_ref=float(wiener.var_pix_ref), **kw,
    )
    a = mc_cutsky_cov_traced(jnp.asarray(W_INV), skipped, cleaner)
    b = mc_cutsky_cov_traced(jnp.asarray(W_INV), supplied, cleaner)
    assert np.array_equal(np.asarray(a.covariance), np.asarray(b.covariance))


def test_master_accepts_a_clean_e_false_cleaner():
    """MASTER gives the same covariance, exactly, for clean_e=True and clean_e=False.

    It reads only the B solution, which does not depend on ``clean_e`` (tests/test_nilc.py),
    and it runs no setup clean, whose noise leg would project E.
    """
    kw = _ctx_kwargs(6)
    out = {}
    for flag in (True, False):
        cleaner = nilc_cleaner(clean_e=flag)
        ctx = make_cutsky_mc_context(cleaner=cleaner, estimator="master", **kw)
        out[flag] = np.asarray(
            mc_cutsky_cov_traced(jnp.asarray(W_INV), ctx, cleaner).covariance
        )
    assert np.array_equal(out[True], out[False])


def test_wiener_rejects_a_context_built_without_inv_noise():
    """A MASTER-built context on the Wiener branch raises a ValueError naming inv_noise."""
    kw = _ctx_kwargs(6)
    cleaner = nilc_cleaner(clean_e=True)
    ctx = make_cutsky_mc_context(cleaner=cleaner, estimator="master", **kw)
    # estimator is a static field, which eqx.tree_at cannot change.
    ctx_w = dataclasses.replace(ctx, estimator="wiener")
    with pytest.raises(ValueError, match=r"needs ctx\.inv_noise"):
        mc_cutsky_cov_traced(jnp.asarray(W_INV), ctx_w, cleaner)


def test_edges_from_bin_matrix_matches_the_signal_model_binning():
    """MASTER bin edges are read off bin_matrix, so they equal the Fisher bins."""
    bm = _bin_matrix(2, 24, 8, 2)
    assert _edges_from_bin_matrix(bm, 2) == ((2, 9), (10, 17), (18, 24))


def test_edges_from_bin_matrix_rejects_a_gappy_bin():
    """A non-contiguous bin raises."""
    bm = np.zeros((2, 23))
    bm[0, [0, 1, 5]] = 1.0   # gap
    bm[1, 6:] = 1.0
    with pytest.raises(ValueError, match="non-contiguous"):
        _edges_from_bin_matrix(jnp.asarray(bm), 2)


def test_master_context_carries_the_mask_as_a_traced_leaf():
    """The MASTER context holds the mask as a pytree leaf and f_sky as a static float.

    The leaf is what makes sky coverage differentiable; the Wiener context folds its mask
    into inv_noise at build time.
    """
    import jax

    ctx, _ = _master_setup(2)
    leaves = jax.tree_util.tree_leaves(ctx)
    assert any(leaf.shape == ctx.mask.shape and jnp.allclose(leaf, ctx.mask)
               for leaf in leaves if hasattr(leaf, "shape"))
    assert isinstance(ctx.f_sky, float)


@pytest.mark.slow
def test_master_path_has_unit_transfer_and_zero_leakage():
    """MASTER is unbiased by construction: transfer is exactly 1 and leakage exactly 0.

    It needs no calibration legs, so the debiased bandpowers average to mean_bandpower.
    """
    ctx, cleaner = _master_setup(6)
    out = mc_cutsky_cov_traced(jnp.asarray(W_INV), ctx, cleaner)
    np.testing.assert_array_equal(np.asarray(out.transfer), 1.0)
    np.testing.assert_array_equal(np.asarray(out.leakage), 0.0)
    np.testing.assert_allclose(np.asarray(out.debiased_bandpowers).mean(axis=0),
                               np.asarray(out.mean_bandpower), rtol=1e-12)
    assert np.all(np.isfinite(np.asarray(out.covariance)))


def test_wiener_path_rejects_a_mask_override():
    """mask= on the Wiener path raises.

    The Wiener mask is fixed in inv_noise at context build, so an override would have no
    effect.
    """
    ctx, cleaner = _traced_setup(2)
    with pytest.raises(ValueError, match="only meaningful for estimator"):
        mc_cutsky_cov_traced(jnp.asarray(W_INV), ctx, cleaner,
                             mask=mk.smooth_gal_cut_mask(16, 25.0, 8.0))


@pytest.mark.slow
def test_master_mask_override_is_differentiable():
    """d sigma(r) / d(mask cut latitude) through the full MC forward matches central FD.

    The FD error is curvature, not Monte-Carlo noise: measured |grad - FD|/|FD| 0.44 / 0.087
    / 0.021 / 0.0051 / 0.0008 at h = 2 / 1 / 0.5 / 0.25 / 0.1 deg, falling as h^2. Gate 0.05
    at h = 0.25, and the error must shrink from h = 0.5.
    """
    import jax

    from augr.config import cleaned_map_instrument as _inst
    from augr.optimize import make_optimization_context, sigma_r_from_external_cov

    ctx, cleaner = _master_setup(6)
    opt_ctx = make_optimization_context(
        _inst(f_sky=0.6), NullForegroundModel(), CMBSpectra(),
        {"r": 0.0, "A_lens": 1.0}, priors={}, fixed_params=[],
        ell_min=2, ell_max=24, delta_ell=8, ell_per_bin_below=2)

    def sigma_of_cut(b_cut):
        cov = mc_cutsky_cov_traced(
            jnp.asarray(W_INV), ctx, cleaner,
            mask=mk.smooth_gal_cut_mask(16, b_cut, 8.0)).covariance
        return sigma_r_from_external_cov(cov, opt_ctx)

    g = float(jax.grad(sigma_of_cut)(25.0))
    assert np.isfinite(g)
    errs = []
    for h in (0.5, 0.25):
        fd = (float(sigma_of_cut(25.0 + h)) - float(sigma_of_cut(25.0 - h))) / (2 * h)
        errs.append(abs(g - fd) / abs(fd))
    assert errs[-1] < 0.05, f"grad {g:.6e}, FD rel errors {errs}"
    assert errs[0] > errs[-1], f"FD error should shrink with h: {errs}"


@pytest.mark.slow
def test_master_and_wiener_agree_on_sigma_r():
    """MASTER and the masked-Wiener filter give sigma(r) within a factor of 2.

    MASTER is prior-free and unbiased by construction; the Wiener filter carries a signal
    prior fixed at r=0, which suppresses ambiguous low-l modes and lowers the variance.
    Measured with 24 sims on shared noise: 1.95e-3 vs 1.65e-3, ratio 1.18.

    The gate catches MASTER being fed the full cleaned Q/U in place of the cleaned B alm.
    Lensing E (~100x the B power) then leaks into pseudo-BB; the 2x2 decoupling removes it
    in the mean but not in the variance, and the ratio is ~13.
    """
    ctx_m, cleaner = _master_setup(24)
    ctx_w, _ = _traced_setup(24)
    from augr.config import cleaned_map_instrument as _inst
    from augr.optimize import make_optimization_context, sigma_r_from_external_cov

    opt_ctx = make_optimization_context(
        _inst(f_sky=0.6), NullForegroundModel(), CMBSpectra(),
        {"r": 0.0, "A_lens": 1.0}, priors={}, fixed_params=[],
        ell_min=2, ell_max=24, delta_ell=8, ell_per_bin_below=2)

    def sigma(ctx):
        out = mc_cutsky_cov_traced(jnp.asarray(W_INV), ctx, cleaner)
        return float(sigma_r_from_external_cov(out.covariance, opt_ctx))

    s_master, s_wiener = sigma(ctx_m), sigma(ctx_w)
    ratio = s_master / s_wiener
    assert 0.5 < ratio < 2.0, (
        f"MASTER {s_master:.3e} vs Wiener {s_wiener:.3e} (ratio {ratio:.2f}). "
        "A ratio near 13 means MASTER is being fed the E+B cleaned map instead "
        "of the cleaned B alm."
    )


# --- foreground-residual leg on the masked-Wiener path ------------------------


def _with_fg(ctx, fg_eb_alm):
    """``ctx`` with a per-sim ``(n_sims, n_band, 2, n_alm)`` foreground attached."""
    hs = dataclasses.replace(ctx.harmonic_skies, fg_eb_alm=fg_eb_alm)
    return dataclasses.replace(ctx, harmonic_skies=hs)


def _twin_fg(e_alm, b_alm):
    """A flat-SED (CMB-unit) foreground: the same ``(n_sims, n_alm)`` E/B in every band.

    The cleaner's weights sum to one on a flat SED, so this foreground comes out of the
    clean exactly as a CMB component would.
    """
    fg = jnp.stack([e_alm, b_alm], axis=1)[:, None]
    return jnp.broadcast_to(fg, (fg.shape[0], len(FREQS), *fg.shape[2:]))


def _isotropic_fg(n_sims, lmax, *, amp=10.0, slope=-3.0, seed0=10_000):
    """Independent isotropic B-only foreground per sim: lensing-BB shape, power-law SED.

    Returns ``(n_sims, n_band, 2, n_alm)``. Lensing-shaped because the Wiener transfer is
    calibrated on that shape and a sharp-mask filter couples neighbouring l, so another shape
    carries a real calibration offset. B-only because MASTER reads only the cleaned B, so
    foreground E->B leakage differs between the estimators.
    """
    import healpy as hp

    _, cl_bb = _priors(lmax)
    sed = jnp.asarray([(f / 150.0) ** slope for f in FREQS])
    g = []
    for s in range(n_sims):
        np.random.seed(seed0 + s)  # noqa: NPY002 - healpy.synalm uses the global RNG
        g.append(hp.synalm(np.asarray(cl_bb) * amp, lmax=lmax, new=True))
    g = jnp.asarray(np.stack(g))
    fg = jnp.zeros((n_sims, len(FREQS), 2, g.shape[1]), dtype=g.dtype)
    return fg.at[:, :, 1].set(sed[None, :, None] * g[:, None, :])


def test_cmilc_runs_in_the_traced_forward():
    """cMILC cleans inside the per-sim map and passes the CMB with unit response.

    On one context (one inv_noise) any cleaner with unit CMB response leaves the same cleaned
    CMB B, so cMILC's transfer must equal NILC's. Measured 3e-10; gate 3e-9. Contexts built
    per cleaner differ by ~4x, because var_pix_ref comes from each cleaner's own noise.
    """
    ctx = make_cutsky_mc_context(
        cleaner=nilc_cleaner(clean_e=True), estimator="wiener", **_ctx_kwargs(6))
    w = jnp.asarray(W_INV)
    nilc = mc_cutsky_cov_traced(w, ctx, nilc_cleaner(clean_e=True))
    cmilc = mc_cutsky_cov_traced(
        w, ctx, cmilc_cleaner(FREQS, moments=("f_dust",), clean_e=True), fg_residual=True)
    assert np.all(np.isfinite(np.asarray(cmilc.covariance)))
    np.testing.assert_allclose(
        np.asarray(cmilc.transfer), np.asarray(nilc.transfer), rtol=3e-9)


def test_wiener_transfer_follows_a_delensing_residual():
    """A uniform A_L rescale of the sims' lensing B leaves the Wiener transfer unchanged.

    At r_in=0 a residual ``A_L * C_lens`` scales every sim's CMB B by ``sqrt(A_L)``. The ILC
    has unit CMB response and the Wiener filter is linear, so ``rec_b`` scales by ``A_L`` and
    the transfer, calibrated against the rescaled truth, must not move. Measured 5.3e-6 at
    A_L=0.1 (pixel-quadrature E/B mixing: the CMB E is not rescaled); gate 5e-5. At A_L=1 the
    result equals the no-delensing forward exactly.
    """
    cleaner = nilc_cleaner(clean_e=True)
    kw = _ctx_kwargs(6)
    ctx = make_cutsky_mc_context(
        cleaner=cleaner, estimator="wiener", split_lensing=True, **kw)
    ells = jnp.arange(kw["lmax"] + 1, dtype=float)
    lens = jnp.asarray(CMBSpectra().cl_lensing(ells))
    w = jnp.asarray(W_INV)
    ref = mc_cutsky_cov_traced(w, ctx, cleaner)

    full = mc_cutsky_cov_traced(w, ctx, cleaner, cl_bb_res=lens, cl_bb_res_ells=ells)
    assert np.array_equal(np.asarray(full.covariance), np.asarray(ref.covariance))

    delensed = mc_cutsky_cov_traced(
        w, ctx, cleaner, cl_bb_res=0.1 * lens, cl_bb_res_ells=ells)
    np.testing.assert_allclose(
        np.asarray(delensed.transfer), np.asarray(ref.transfer), rtol=5e-5)


def test_wiener_fg_residual_leaves_the_data_untouched():
    """fg_residual=True changes no other output, and is exactly 0 without a foreground."""
    cleaner = nilc_cleaner(clean_e=True)
    ctx = make_cutsky_mc_context(cleaner=cleaner, estimator="wiener", **_ctx_kwargs(6))
    off = mc_cutsky_cov_traced(jnp.asarray(W_INV), ctx, cleaner)
    on = mc_cutsky_cov_traced(jnp.asarray(W_INV), ctx, cleaner, fg_residual=True)
    assert off.fg_residual_bandpower is None
    for name in ("covariance", "debiased_bandpowers", "transfer", "leakage"):
        assert np.array_equal(np.asarray(getattr(off, name)), np.asarray(getattr(on, name)))
    np.testing.assert_array_equal(np.asarray(on.fg_residual_bandpower), 0.0)


def test_wiener_fg_residual_twins_land_on_the_debias_pieces():
    """A foreground equal to the sim's own CMB reproduces the debias legs.

    * **B twin** (foreground = CMB B, E = 0): its cleaned map is the transfer leg, so the
      residual is ``mean(rec_b) / F_b = true_bb_binned``. Measured 2.4e-6 relative
      (pixel-quadrature E/B mixing); gate 2e-5. Dropping ``/ F_b`` is off by 96%.
    * **E twin** (foreground = CMB E, B = 0): the residual is the leakage leg on the debiased
      scale, ``leakage / F_b``, so the E projection is included and the leakage template is
      not subtracted (either mistake is off by ~100%). Measured 3.9e-3 relative, from the
      quadrature E->B leak of the cleaner's B projection adding coherently; gate 1e-2.
    """
    cleaner = nilc_cleaner(clean_e=True)
    ctx = make_cutsky_mc_context(cleaner=cleaner, estimator="wiener", **_ctx_kwargs(6))
    hs = ctx.harmonic_skies
    zero = jnp.zeros_like(hs.cmb_b_alm)
    w = jnp.asarray(W_INV)

    b = mc_cutsky_cov_traced(
        w, _with_fg(ctx, _twin_fg(zero, hs.cmb_b_alm)), cleaner, fg_residual=True)
    np.testing.assert_allclose(
        np.asarray(b.fg_residual_bandpower), np.asarray(ctx.true_bb_binned), rtol=2e-5)

    e = mc_cutsky_cov_traced(
        w, _with_fg(ctx, _twin_fg(hs.cmb_e_alm, zero)), cleaner, fg_residual=True)
    np.testing.assert_allclose(
        np.asarray(e.fg_residual_bandpower),
        np.asarray(e.leakage / e.transfer),
        rtol=1e-2,
    )


def _component_run(comps, n_sims, *, var_pix_ref=None):
    """Wiener forward with ``fg_residual=True`` on a per-sim component stack."""
    cleaner = nilc_cleaner(clean_e=True)
    ctx = make_cutsky_mc_context(
        cleaner=cleaner, estimator="wiener", var_pix_ref=var_pix_ref,
        fg_comp_eb_alm=comps, **_ctx_kwargs(n_sims))
    return ctx, mc_cutsky_cov_traced(jnp.asarray(W_INV), ctx, cleaner, fg_residual=True)


def test_fg_components_leave_every_existing_output_unchanged():
    """A component stack equals the summed foreground plus extra per-component legs.

    Against the same sims carrying the sum as a plain foreground (same var_pix_ref), every
    shared output is bit-identical. The component means match the per-sim legs' mean to
    2e-16 (summation order); gate 1e-13.
    """
    n = 6
    lmax = _ctx_kwargs(n)["lmax"]
    dust = _isotropic_fg(n + 1, lmax, slope=1.5)
    sync = _isotropic_fg(n + 1, lmax, slope=-3.0, seed0=77_000)
    comps = jnp.stack([dust, sync], axis=1)
    ctx, comp = _component_run(comps, n)

    cleaner = nilc_cleaner(clean_e=True)
    plain = make_cutsky_mc_context(
        cleaner=cleaner, estimator="wiener", var_pix_ref=ctx.var_pix_ref, **_ctx_kwargs(n))
    ref = mc_cutsky_cov_traced(
        jnp.asarray(W_INV), _with_fg(plain, comps[:n].sum(axis=1)), cleaner, fg_residual=True)
    for name in ("covariance", "debiased_bandpowers", "transfer", "leakage",
                 "fg_residual_bandpower", "fg_residual_per_sim"):
        assert np.array_equal(np.asarray(getattr(comp, name)), np.asarray(getattr(ref, name))), name
    assert ref.fg_residual_components is None
    assert comp.fg_residual_components.shape == (2, comp.transfer.shape[0])
    np.testing.assert_allclose(
        np.asarray(comp.fg_residual_components),
        np.asarray(comp.fg_residual_components_per_sim).mean(axis=0), rtol=1e-13)


def test_fg_component_legs_are_linear_in_the_foreground():
    """Exact limits of the component split.

    * One component zero: the other's leg is the total leg and the zero leg is 0 (bitwise).
    * Two identical components g: the total is the leg of 2g, 4x the leg of g for a linear
      filter, so the cross (total - a - b)/2 equals the auto. Measured exact / 2e-16; gate
      1e-12.

    A component leg wired to the total or to the other component breaks the first; dropping
    the E projection from one side breaks the second.
    """
    n = 6
    lmax = _ctx_kwargs(n)["lmax"]
    g = _isotropic_fg(n + 1, lmax, slope=1.5)

    _, z = _component_run(jnp.stack([g, jnp.zeros_like(g)], axis=1), n)
    tot = np.asarray(z.fg_residual_per_sim)
    legs = np.asarray(z.fg_residual_components_per_sim)
    assert np.array_equal(tot, legs[:, 0])
    np.testing.assert_array_equal(legs[:, 1], 0.0)

    _, same = _component_run(jnp.stack([g, g], axis=1), n)
    tot = np.asarray(same.fg_residual_per_sim)
    legs = np.asarray(same.fg_residual_components_per_sim)
    np.testing.assert_allclose(tot, 4.0 * legs[:, 0], rtol=1e-12)
    np.testing.assert_allclose(0.5 * (tot - legs[:, 0] - legs[:, 1]), legs[:, 0], rtol=1e-12)


@pytest.mark.slow
def test_fg_component_cross_of_independent_components_is_consistent_with_zero():
    """Independent isotropic components have zero expected cross residual.

    Per-bin t-statistic of the per-sim cross (total - a - b)/2 at 12 sims: measured
    -1.8 / -0.7 / -0.2; gate |t| < 4.
    """
    n = 12
    lmax = _ctx_kwargs(n)["lmax"]
    dust = _isotropic_fg(n + 1, lmax, slope=1.5)
    sync = _isotropic_fg(n + 1, lmax, slope=-3.0, seed0=77_000)
    _, r = _component_run(jnp.stack([dust, sync], axis=1), n)
    legs = np.asarray(r.fg_residual_components_per_sim)
    cross = 0.5 * (np.asarray(r.fg_residual_per_sim) - legs[:, 0] - legs[:, 1])
    t = cross.mean(axis=0) / (cross.std(axis=0, ddof=1) / np.sqrt(n))
    assert np.all(np.abs(t) < 4.0), t


def test_fg_seed_offset_reaches_the_foreground_draw(monkeypatch):
    """Generated foregrounds are drawn at seed + offset, the setup sim included.

    The CMB reseeds numpy with seed, seed+1, seed+2, which are the first stochastic
    component's seeds at offset 0, so the offset decorrelates a stochastic foreground from
    its sim's CMB. Recorded at the call, without PySM.
    """
    import augr.spectrum_stages as ss

    seen = []
    real = ss.harmonic_sky

    def spy(*args, **kw):
        seen.append((kw["cmb_seed"], kw["fg_seed"]))
        return real(*args, **{**kw, "fg_model": None})

    monkeypatch.setattr(ss, "harmonic_sky", spy)
    monkeypatch.setattr(ss, "fg_model_is_static", lambda m: False)
    kw = {**_ctx_kwargs(4), "base_seed": 100, "fg_model": "d11s6"}
    ss.make_cutsky_mc_context(
        cleaner=nilc_cleaner(clean_e=True), estimator="wiener", fg_seed_offset=10_000_000, **kw)
    assert seen == [(s, s + 10_000_000) for s in range(100, 105)]

    seen.clear()
    ss.make_cutsky_mc_context(cleaner=nilc_cleaner(clean_e=True), estimator="wiener", **kw)
    assert seen == [(s, None) for s in range(100, 105)]


def test_fg_component_context_shapes_and_guards():
    """Shared and per-sim stacks land on the right ranks; misuse raises."""
    n = 6
    kw = _ctx_kwargs(n)
    lmax = kw["lmax"]
    cleaner = nilc_cleaner(clean_e=True)
    g = _isotropic_fg(n + 1, lmax)

    shared = jnp.stack([g[0], 2.0 * g[0]], axis=0)  # (n_comp, n_band, 2, n_alm)
    ctx = make_cutsky_mc_context(
        cleaner=cleaner, estimator="wiener", fg_comp_eb_alm=shared, **kw)
    assert ctx.harmonic_skies.fg_comp_eb_alm.ndim == 4
    assert ctx.harmonic_skies.fg_eb_alm.ndim == 3
    np.testing.assert_array_equal(
        np.asarray(ctx.harmonic_skies.fg_eb_alm), np.asarray(shared.sum(axis=0)))

    # A per-sim stack that does not vary collapses to the shared form.
    const = jnp.broadcast_to(shared, (n + 1, *shared.shape))
    ctx_c = make_cutsky_mc_context(
        cleaner=cleaner, estimator="wiener", var_pix_ref=ctx.var_pix_ref,
        fg_comp_eb_alm=const, **kw)
    assert ctx_c.harmonic_skies.fg_comp_eb_alm.ndim == 4

    with pytest.raises(ValueError, match="fg_comp_eb_alm has shape"):
        make_cutsky_mc_context(
            cleaner=cleaner, estimator="wiener", fg_comp_eb_alm=const[:n], **kw)
    with pytest.raises(ValueError, match="exclusive"):
        make_cutsky_mc_context(
            cleaner=cleaner, estimator="wiener", fg_comp_eb_alm=shared,
            fg_eb_alm=shared[0], **kw)

    master = make_cutsky_mc_context(
        cleaner=cleaner, estimator="master", fg_comp_eb_alm=shared, **kw)
    with pytest.raises(NotImplementedError, match="masked-Wiener"):
        mc_cutsky_cov_traced(jnp.asarray(W_INV), master, cleaner, fg_residual=True)
    out = mc_cutsky_cov_traced(jnp.asarray(W_INV), master, cleaner)
    assert np.all(np.isfinite(np.asarray(out.covariance)))


@pytest.mark.slow
def test_wiener_and_master_fg_residual_agree_on_an_isotropic_foreground():
    """On an isotropic foreground both legs measure the full-sky residual power.

    The reference is estimator-free: per sim, the cleaner's own B projection of the
    foreground maps on the full sky (``alm2cl / B_c^2``, binned). Measured at 30 sims:
    Wiener within 1.2%, MASTER within 3.8%; gates 4% and 10%. The realizations are shared, so
    these offsets are extra cut-sky variance.
    """
    from augr.compsep_sims import assemble_band_maps, beam_harmonic_sky
    from augr.sht import alm2cl

    n_sims = 30
    kw = _ctx_kwargs(n_sims)
    lmax = kw["lmax"]
    fg = _isotropic_fg(n_sims, lmax)
    cleaner = nilc_cleaner(clean_e=True)
    w = jnp.asarray(W_INV)
    res = {}
    for estimator in ("wiener", "master"):
        ctx = _with_fg(
            make_cutsky_mc_context(cleaner=cleaner, estimator=estimator, **kw), fg)
        res[estimator] = np.asarray(
            mc_cutsky_cov_traced(w, ctx, cleaner, fg_residual=True).fg_residual_bandpower
        )

    bf = ctx.beam_fwhm_arcmin
    bl2 = beam_bl(jnp.arange(lmax + 1, dtype=float), min(bf)) ** 2
    ref = []
    for s in range(n_sims):
        sky = beam_harmonic_sky(
            jax.tree.map(lambda a, s=s: a[s], ctx.harmonic_skies), bf, None,
            beam_fwhm_ref=bf)
        total = assemble_band_maps(
            sky, w, ctx.hit_map, noise_key=ctx.noise_keys[s],
            knee_ell=ctx.knee_ell, alpha_knee=ctx.alpha_knee)
        result = cleaner(total, bf, None, lmax=lmax, nside=ctx.nside)
        cl = alm2cl(result.project(sky.fg_qu), lmax) / bl2
        ref.append(np.asarray(mk.bin_spectrum(cl, ctx.bin_matrix, ctx.ell_min)))
    ref = np.mean(ref, axis=0)

    np.testing.assert_allclose(res["wiener"], ref, rtol=0.04)
    np.testing.assert_allclose(res["master"], ref, rtol=0.10)


@pytest.mark.slow
def test_wiener_fg_residual_gradient_matches_finite_differences():
    """d(sum fg_residual)/d(log w_inv) through the Wiener CG matches central FD.

    The residual depends on the noise through the cleaner's weights. Measured 1.1e-7 at
    h=1e-3, shrinking as h^2 from 1.1e-5 at h=1e-2; gate 1e-6.
    """
    n_sims = 6
    kw = _ctx_kwargs(n_sims)
    cleaner = nilc_cleaner(clean_e=True)
    ctx = _with_fg(
        make_cutsky_mc_context(cleaner=cleaner, estimator="wiener", **kw),
        _isotropic_fg(n_sims, kw["lmax"]),
    )

    def f(log_w):
        out = mc_cutsky_cov_traced(jnp.exp(log_w), ctx, cleaner, fg_residual=True)
        return jnp.sum(out.fg_residual_bandpower) * 1e6

    x0 = jnp.log(jnp.asarray(W_INV))
    grad = np.asarray(jax.grad(f)(x0))
    h = 1e-3
    fd = np.asarray([
        float((f(x0 + h * jnp.eye(len(W_INV))[i]) - f(x0 - h * jnp.eye(len(W_INV))[i]))
              / (2 * h))
        for i in range(len(W_INV))
    ])
    assert np.all(fd != 0.0)
    np.testing.assert_allclose(grad, fd, rtol=1e-6)


# ---------------------------------------------------------------------------
# Gradient checkpointing and batching on the per-sim scan (_sim_map)
# ---------------------------------------------------------------------------
#
# The fast tests check the knobs on the trace; the tests that execute the scan for
# values, gradients and memory are slow.

_SETUPS = {"master": _master_setup, "wiener": _traced_setup}


def _top_level_scan_lengths(jaxpr) -> list[int]:
    """Lengths of the scans at the top of the trace.

    These are the per-sim map and the MASTER coupling build over ell. Nested scans, which
    ``sim_batch`` puts inside a step, are not collected.
    """
    return [e.params["length"] for e in jaxpr.jaxpr.eqns if e.primitive.name == "scan"]


def _sq_cov(w, ctx, cleaner, **kw):
    """Sum of the squared covariance: a scalar to differentiate."""
    return jnp.sum(mc_cutsky_cov_traced(w, ctx, cleaner, **kw).covariance ** 2)


def _grad_temp_bytes(ctx, cleaner, **kw) -> int:
    """Compiled reverse-mode scratch in bytes, deterministic for a given HLO.

    ``peak_memory_in_bytes`` reads ~0 on such a tape (see ``TestRematMemory`` in
    ``test_delensing.py``).
    """
    g = jax.jit(jax.grad(lambda w: _sq_cov(w, ctx, cleaner, **kw)))
    return g.lower(W_INV).compile().memory_analysis().temp_size_in_bytes


def test_remat_and_sim_batch_are_live_in_the_trace() -> None:
    """Both knobs are checked on the trace, because neither changes the values.

    ``sim_batch`` gives ``ceil(n_sims / sim_batch)`` sequential steps; 4 does not divide 6, so
    the loop also covers padding.
    """
    ctx, cleaner = _master_setup(6)
    on = str(jax.make_jaxpr(lambda w: _sq_cov(w, ctx, cleaner, remat=True))(W_INV))
    off = str(jax.make_jaxpr(lambda w: _sq_cov(w, ctx, cleaner, remat=False))(W_INV))

    # The MASTER coupling build always checkpoints its own per-l2 map, so count:
    # turning this knob off must reduce the checkpoints without removing that one.
    n_on, n_off = on.count("remat2["), off.count("remat2[")
    assert n_off >= 1, "the coupling build's own remat vanished from the trace"
    assert n_on > n_off, (
        f"remat=True added no checkpoint to the sim scan ({n_on} vs {n_off})"
    )

    for sim_batch, expected in ((1, 6), (2, 3), (3, 2), (4, 2)):
        lengths = _top_level_scan_lengths(
            jax.make_jaxpr(
                lambda w, b=sim_batch: _sq_cov(w, ctx, cleaner, remat=True, sim_batch=b)
            )(W_INV)
        )
        assert expected in lengths, (
            f"sim_batch={sim_batch}: no top-level scan of length {expected} "
            f"in {lengths}"
        )


def test_rejects_bad_knob_values() -> None:
    """``sim_batch`` must be a positive int; ``remat``, read at trace time, a Python bool."""
    ctx, cleaner = _master_setup(6)
    for bad in (0, -1, 1.0, True, "4", None):
        with pytest.raises(ValueError, match="sim_batch"):
            mc_cutsky_cov_traced(W_INV, ctx, cleaner, sim_batch=bad)
    with pytest.raises(ValueError, match="remat"):
        mc_cutsky_cov_traced(W_INV, ctx, cleaner, remat=jnp.array(True))


@pytest.mark.slow
@pytest.mark.parametrize("estimator", ["master", "wiener"])
def test_remat_leaves_values_bit_identical(estimator) -> None:
    """``jax.checkpoint`` rewrites the reverse-mode tape, not the forward jaxpr."""
    ctx, cleaner = _SETUPS[estimator](6)
    on = mc_cutsky_cov_traced(W_INV, ctx, cleaner, remat=True)
    off = mc_cutsky_cov_traced(W_INV, ctx, cleaner, remat=False)
    np.testing.assert_array_equal(np.asarray(on.covariance), np.asarray(off.covariance))
    np.testing.assert_array_equal(
        np.asarray(on.debiased_bandpowers), np.asarray(off.debiased_bandpowers)
    )


@pytest.mark.slow
@pytest.mark.parametrize("estimator", ["master", "wiener"])
def test_remat_gradient_agrees_to_a_few_ulp(estimator) -> None:
    """Measured max relative difference 1.9e-16 (master) / 1.2e-15 (wiener); gate 1e-13.

    The difference is XLA re-fusing the recomputed forward.
    """
    ctx, cleaner = _SETUPS[estimator](6)
    g_on = jax.grad(lambda w: _sq_cov(w, ctx, cleaner, remat=True))(W_INV)
    g_off = jax.grad(lambda w: _sq_cov(w, ctx, cleaner, remat=False))(W_INV)
    assert np.all(np.isfinite(np.asarray(g_on)))
    np.testing.assert_allclose(np.asarray(g_on), np.asarray(g_off), rtol=1e-13, atol=0.0)


@pytest.mark.slow
@pytest.mark.parametrize("estimator", ["master", "wiener"])
def test_remat_makes_the_tape_flat_in_n_sims(estimator) -> None:
    """With remat the reverse-mode tape does not grow with ``n_sims``.

    Flatness is gated (5% from 6 to 12 sims) because the on/off ratio depends on the
    fixture's ``n_sims``. Measured: remat 6.11 MB (master) and 11.41 MB (wiener) at both,
    against 14.31 -> 22.94 MB and 33.73 -> 55.34 MB without.
    """
    setup = _SETUPS[estimator]
    lo_ctx, lo_cleaner = setup(6)
    hi_ctx, hi_cleaner = setup(12)

    on_lo = _grad_temp_bytes(lo_ctx, lo_cleaner, remat=True)
    on_hi = _grad_temp_bytes(hi_ctx, hi_cleaner, remat=True)
    off_lo = _grad_temp_bytes(lo_ctx, lo_cleaner, remat=False)
    off_hi = _grad_temp_bytes(hi_ctx, hi_cleaner, remat=False)

    assert on_hi == pytest.approx(on_lo, rel=0.05), (
        f"remat'd tape grew with n_sims: {on_lo} -> {on_hi} bytes. The per-sim "
        "residuals are being retained after all."
    )
    # Control: without remat the tape must grow, or the check above proves nothing.
    assert off_hi > 1.3 * off_lo, (
        f"control arm did not grow with n_sims ({off_lo} -> {off_hi} bytes), so "
        "the flatness check above proves nothing."
    )
    assert on_hi < off_hi


@pytest.mark.slow
def test_sim_batch_agrees_with_the_unbatched_scan() -> None:
    """sim_batch 2 / 3 / 4 agrees with the sequential scan; vmap reassociates reductions.

    Measured max relative difference 3.3e-14 on values, 2.4e-15 on the gradient; gate 1e-11.
    """
    ctx, cleaner = _master_setup(6)
    ref = mc_cutsky_cov_traced(W_INV, ctx, cleaner, remat=True).covariance
    g_ref = jax.grad(lambda w: _sq_cov(w, ctx, cleaner, remat=True))(W_INV)
    for b in (2, 3, 4):
        got = mc_cutsky_cov_traced(
            W_INV, ctx, cleaner, remat=True, sim_batch=b
        ).covariance
        g = jax.grad(
            lambda w, bb=b: _sq_cov(w, ctx, cleaner, remat=True, sim_batch=bb)
        )(W_INV)
        np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-11)
        np.testing.assert_allclose(np.asarray(g), np.asarray(g_ref), rtol=1e-11)


# --- sim-axis device sharding ------------------------------------------------
#
# JAX fixes the device count at import, so every multi-device arm runs in a child
# process with JAX_NUM_CPU_DEVICES set. n_sims=6 over 4 devices pads to 8
# (sim_batch 1) and 12 (sim_batch 3), so both arms cover the padding path.

_SHARD_CHILD = r'''
import os, sys
import numpy as np, jax, jax.numpy as jnp
sys.path.insert(0, sys.argv[2])
import test_spectrum_stages as T
from augr import sht
from augr.spectrum_stages import _sim_shard_devices, mc_cutsky_cov_traced

n_dev = int(os.environ["JAX_NUM_CPU_DEVICES"])
assert jax.device_count() == n_dev, (jax.device_count(), n_dev)
expect = 1 if os.environ.get("AUGR_SIM_NO_SHARD") else n_dev
assert _sim_shard_devices() == expect, (_sim_shard_devices(), expect)
sht.set_sht_backend(os.environ["AUGR_TEST_BACKEND"])
mode = os.environ["AUGR_TEST_MODE"]

w = jnp.asarray(T.W_INV)
out = {}
if os.environ.get("AUGR_TEST_DENSE_SHARD"):
    import augr.spectrum_stages as ss
    ss._DENSE_SHARD_CPU = True
if mode == "dense":
    dctx, dcleaner, _kw = T._dense_setup(6)
    for b in (1, 3):
        def f(ww, bb=b):
            return T._sq_cov(ww, dctx, dcleaner, remat=True, sim_batch=bb)
        out[f"sharded{b}"] = np.array(int("shard_map" in str(jax.make_jaxpr(f)(w))))
        res = mc_cutsky_cov_traced(w, dctx, dcleaner, remat=True, sim_batch=b, fg_residual=True)
        out[f"cov{b}"] = np.asarray(res.covariance)
        out[f"fgc{b}"] = np.asarray(res.fg_residual_components)
        out[f"grad{b}"] = np.asarray(jax.grad(f)(w))
    np.savez(sys.argv[1], **out)
    sys.exit(0)
ctx, cleaner = T._master_setup(6)
if mode == "tables":
    tabs = sht.build_legendre_tables(16, 24)
    for b in (1, 3):
        def g(ww, t, bb=b):
            with sht.legendre_tables(t):
                return T._sq_cov(ww, ctx, cleaner, remat=True, sim_batch=bb, residual="unmodelled")
        out[f"sharded{b}"] = np.array(int("shard_map" in str(jax.make_jaxpr(g)(w, tabs))))
        def gc(ww, t, bb=b):
            with sht.legendre_tables(t):
                return mc_cutsky_cov_traced(
                    ww, ctx, cleaner, remat=True, sim_batch=bb, residual="unmodelled").covariance
        out[f"cov{b}"] = np.asarray(jax.jit(gc)(w, tabs))
        out[f"grad{b}"] = np.asarray(jax.jit(jax.grad(g))(w, tabs))
    np.savez(sys.argv[1], **out)
    sys.exit(0)
for b in (1, 3):
    def f(ww, bb=b):
        return T._sq_cov(ww, ctx, cleaner, remat=True, sim_batch=bb)
    out[f"sharded{b}"] = np.array(int("shard_map" in str(jax.make_jaxpr(f)(w))))
    if mode == "run":
        out[f"cov{b}"] = np.asarray(
            mc_cutsky_cov_traced(w, ctx, cleaner, remat=True, sim_batch=b).covariance)
        out[f"grad{b}"] = np.asarray(jax.grad(f)(w))
if mode == "trace":
    wctx, wcleaner = T._traced_setup(6)
    txt = str(jax.make_jaxpr(lambda ww: T._sq_cov(ww, wctx, wcleaner))(w))
    out["wiener_sharded"] = np.array(int("shard_map" in txt))
    dctx, dcleaner, _kw = T._dense_setup(6)
    import augr.spectrum_stages as ss
    for key, forced in (("dense_sharded", False), ("dense_sharded_forced", True)):
        ss._DENSE_SHARD_CPU = forced
        txt = str(jax.make_jaxpr(lambda ww: T._sq_cov(ww, dctx, dcleaner))(w))
        out[key] = np.array(int("shard_map" in txt))
np.savez(sys.argv[1], **out)
'''


def _shard_child(tmp_path, tag, *, devices, backend="ducc", mode="run", opt_out=False,
                 dense_shard=False):
    """Run ``_SHARD_CHILD`` under ``devices`` CPU devices; return its npz.

    ``dense_shard`` forces the dense Wiener branch to shard on CPU, under
    ``OMP_NUM_THREADS=1`` (see ``spectrum_stages._DENSE_SHARD_CPU``).
    """
    import subprocess
    import sys

    script = tmp_path / "shard_child.py"
    script.write_text(_SHARD_CHILD)
    npz = tmp_path / f"{tag}.npz"
    env = {k: v for k, v in os.environ.items()
           if k not in ("AUGR_SIM_NO_SHARD", "AUGR_TEST_DENSE_SHARD")}
    env.update(JAX_NUM_CPU_DEVICES=str(devices), AUGR_TEST_BACKEND=backend,
               AUGR_TEST_MODE=mode)
    if opt_out:
        env["AUGR_SIM_NO_SHARD"] = "1"
    if dense_shard:
        env.update(AUGR_TEST_DENSE_SHARD="1", OMP_NUM_THREADS="1")
    proc = subprocess.run(
        [sys.executable, str(script), str(npz), os.path.dirname(os.path.abspath(__file__))],
        capture_output=True, text=True, timeout=900, env=env,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    return np.load(npz)


def test_master_is_sharded_and_wiener_is_not_on_cpu(tmp_path) -> None:
    """Trace-only, 4 CPU devices: MASTER has a ``shard_map``; the Wiener branches do not.

    The CG branch is never sharded (its ``while_loop`` makes a batch cost its slowest
    member). The dense branch is not sharded on CPU (concurrent LAPACK under OpenMP
    OpenBLAS, ``_DENSE_SHARD_CPU``) unless forced.
    """
    out = _shard_child(tmp_path, "trace", devices=4, mode="trace")
    assert out["sharded1"] == 1 and out["sharded3"] == 1, "MASTER sim map not sharded"
    assert out["wiener_sharded"] == 0, "CG masked-Wiener sim map picked up a shard_map"
    assert out["dense_sharded"] == 0, "dense masked-Wiener sharded over CPU devices"
    assert out["dense_sharded_forced"] == 1, "forced dense masked-Wiener sim map not sharded"


@pytest.mark.slow
def test_dense_wiener_sharded_matches_one_device(tmp_path) -> None:
    """Dense branch forced onto 4 CPU devices (``OMP_NUM_THREADS=1``): values, FG components and
    gradient, at ``sim_batch`` 1 and 3.

    Against one device in the same child environment (``AUGR_SIM_NO_SHARD=1``): exact on
    values, 2.3e-16 on the gradient. Against this process (default OpenBLAS threading, which
    reorders the solve's sums): <= 8.4e-15. Both gated at 1e-12.
    """
    ctx, cleaner, _kw = _dense_setup(6)
    w = jnp.asarray(W_INV)
    sharded = _shard_child(tmp_path, "dense", devices=4, mode="dense", dense_shard=True)
    optout = _shard_child(tmp_path, "dense_optout", devices=4, mode="dense", opt_out=True,
                          dense_shard=True)
    for b in (1, 3):
        res = mc_cutsky_cov_traced(w, ctx, cleaner, remat=True, sim_batch=b, fg_residual=True)
        grad = np.asarray(jax.grad(
            lambda ww, bb=b: _sq_cov(ww, ctx, cleaner, remat=True, sim_batch=bb))(w))
        assert sharded[f"sharded{b}"] == 1 and optout[f"sharded{b}"] == 0, b
        for key, ref in ((f"cov{b}", res.covariance), (f"fgc{b}", res.fg_residual_components),
                         (f"grad{b}", grad)):
            np.testing.assert_allclose(sharded[key], optout[key], rtol=1e-12, atol=0.0)
            np.testing.assert_allclose(optout[key], np.asarray(ref), rtol=1e-12, atol=0.0)


@pytest.mark.slow
@pytest.mark.parametrize("backend", ["ducc", "jht"])
def test_sharded_sim_axis_matches_one_device(tmp_path, backend) -> None:
    """Sharded value and gradient against the same ``sim_batch`` on one device.

    Measured max relative difference 6.5e-16 on the covariance and 2.6e-15 on the gradient;
    gate 1e-12. ``AUGR_SIM_NO_SHARD=1`` is the one-device path: exact.
    """
    from augr import sht

    w = jnp.asarray(W_INV)
    ref = {}
    with sht.sht_backend(backend):
        ctx, cleaner = _master_setup(6)
        for b in (1, 3):
            ref[f"cov{b}"] = np.asarray(
                mc_cutsky_cov_traced(w, ctx, cleaner, remat=True, sim_batch=b).covariance
            )
            ref[f"grad{b}"] = np.asarray(
                jax.grad(lambda ww, bb=b: _sq_cov(ww, ctx, cleaner, remat=True, sim_batch=bb))(w)
            )
    assert np.all(np.isfinite(ref["grad1"])) and np.any(ref["grad1"] != 0.0)

    sharded = _shard_child(tmp_path, "sharded", devices=4, backend=backend)
    optout = _shard_child(tmp_path, "optout", devices=4, backend=backend, opt_out=True)
    for b in (1, 3):
        assert sharded[f"sharded{b}"] == 1, f"sim_batch={b}: no shard_map in the trace"
        assert optout[f"sharded{b}"] == 0, f"sim_batch={b}: opt-out still sharded"
        np.testing.assert_array_equal(optout[f"cov{b}"], ref[f"cov{b}"])
        np.testing.assert_array_equal(optout[f"grad{b}"], ref[f"grad{b}"])
        np.testing.assert_allclose(sharded[f"cov{b}"], ref[f"cov{b}"], rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(sharded[f"grad{b}"], ref[f"grad{b}"], rtol=1e-12, atol=0.0)


def _skies_with_constant_fg(n_sims, n_band, lmax, *, vary=False):
    """A batched sky with a synthetic per-band foreground, built without PySM.

    ``vary=True`` makes the foreground differ per sim, as a stochastic preset does.
    """
    from augr.compsep_sims import HarmonicSky
    from augr.sht import alm_size

    n_alm = alm_size(lmax)
    rng = np.random.default_rng(0)
    one = (rng.normal(size=(n_band, 2, n_alm))
           + 1j * rng.normal(size=(n_band, 2, n_alm)))
    fg = np.broadcast_to(one, (n_sims, n_band, 2, n_alm)).copy()
    if vary:
        fg[1] += 1.0
    cmb = (rng.normal(size=(n_sims, n_alm)) + 1j * rng.normal(size=(n_sims, n_alm)))
    return HarmonicSky(
        freqs_ghz=FREQS[:n_band], nside=16, lmax=lmax, r_in=0.0,
        cmb_b_alm=jnp.asarray(cmb), fg_eb_alm=jnp.asarray(fg),
        cmb_e_alm=jnp.asarray(cmb),
    )


def test_share_constant_fg_collapses_only_a_constant_ensemble():
    """A constant ensemble collapses to rank 3; a varying one raises."""
    keep = _skies_with_constant_fg(4, 3, 24)
    shared = share_constant_fg(keep)
    assert shared.fg_eb_alm.ndim == 3
    assert np.array_equal(np.asarray(shared.fg_eb_alm),
                          np.asarray(keep.fg_eb_alm)[0])
    assert shared.fg_eb_alm.nbytes * 4 == keep.fg_eb_alm.nbytes

    # Idempotent, and a no-op on a CMB-only sky.
    assert share_constant_fg(shared) is shared
    assert share_constant_fg(dataclasses.replace(keep, fg_eb_alm=None)).fg_eb_alm is None

    with pytest.raises(ValueError, match="varies across sims"):
        share_constant_fg(_skies_with_constant_fg(4, 3, 24, vary=True))


def test_shared_fg_is_bit_identical_and_survives_the_scan_knobs():
    """Sharing changes storage, not arithmetic: the covariance is byte-identical.

    The ``sim_batch`` leg matters because ``jax.vmap`` maps every positional argument by
    default, so a shared constant passed through it would be mapped along the sim axis.
    """
    n_sims, lmax = 6, 24  # > n_bins + 2, or the Hartlap guard fires first
    per_sim = _skies_with_constant_fg(n_sims, 3, lmax)
    shared = share_constant_fg(per_sim)
    kw = _ctx_kwargs(n_sims, lmax=lmax, ell_max=lmax)
    cleaner = nilc_cleaner(clean_e=True)
    keys = jnp.stack([jax.random.PRNGKey(s) for s in range(n_sims)], axis=0)

    ctxs = {
        name: make_cutsky_mc_context(
            cleaner=cleaner, estimator="master", harmonic_skies=skies,
            noise_keys=keys, share_fg=False, **kw,
        )
        for name, skies in (("per_sim", per_sim), ("shared", shared))
    }
    assert ctxs["per_sim"].harmonic_skies.fg_eb_alm.ndim == 4
    assert ctxs["shared"].harmonic_skies.fg_eb_alm.ndim == 3

    def cov(name, **extra):
        ctx = ctxs[name]
        return np.asarray(
            mc_cutsky_cov_traced(jnp.asarray(W_INV), ctx, cleaner, **extra).covariance
        )

    # Compare at fixed knobs: sim_batch reassociates on its own (2.7e-15 here).
    for knobs in (dict(sim_batch=1), dict(sim_batch=3), dict(sim_batch=1, remat=False)):
        assert np.array_equal(cov("per_sim", **knobs), cov("shared", **knobs)), (
            f"sharing moved the covariance at {knobs}"
        )


def test_share_fg_defaults_on_and_keeps_a_varying_ensemble():
    """The default shares a constant ensemble and leaves a varying one unchanged.

    Stochastic presets (d10s6 / s6) need a per-sim ensemble, so the builder must not raise
    on one or collapse it. ``share_fg=False`` turns sharing off.
    """
    n_sims, lmax = 6, 24
    kw = _ctx_kwargs(n_sims, lmax=lmax, ell_max=lmax)
    cleaner = nilc_cleaner(clean_e=True)
    keys = jnp.stack([jax.random.PRNGKey(s) for s in range(n_sims)], axis=0)

    def built(skies, **extra):
        return make_cutsky_mc_context(
            cleaner=cleaner, estimator="master", harmonic_skies=skies,
            noise_keys=keys, **kw, **extra,
        ).harmonic_skies.fg_eb_alm

    constant = _skies_with_constant_fg(n_sims, 3, lmax)
    varying = _skies_with_constant_fg(n_sims, 3, lmax, vary=True)

    assert built(constant).ndim == 3, "the default did not share a constant ensemble"
    assert built(varying).ndim == 4, "a varying ensemble was collapsed"
    assert np.array_equal(
        np.asarray(built(varying)), np.asarray(varying.fg_eb_alm)
    ), "a varying ensemble was modified"
    assert built(constant, share_fg=False).ndim == 4, "share_fg=False was ignored"


def _has_jht_tables() -> bool:
    try:
        import jht
    except ImportError:
        return False
    return hasattr(jht, "legendre_tables")


def _tables_cov(ctx, cleaner, sim_batch):
    """``(w_inv, tabs) -> covariance`` with ``tabs`` scoped (``None``: the recursion)."""
    from augr import sht

    def cov(ww, t):
        with sht.legendre_tables(t):
            return mc_cutsky_cov_traced(
                ww, ctx, cleaner, remat=True, sim_batch=sim_batch, residual="unmodelled"
            ).covariance

    return cov


def _tables_cov_grad(ctx, cleaner, tabs, sim_batch):
    """Jitted covariance and its gradient, ``tabs`` passed as an argument and scoped."""
    cov = _tables_cov(ctx, cleaner, sim_batch)
    w = jnp.asarray(W_INV)
    c = jax.jit(cov)(w, tabs)
    g = jax.jit(jax.grad(lambda ww, t: jnp.sum(cov(ww, t) ** 2)))(w, tabs)
    return np.asarray(c), np.asarray(g)


@pytest.mark.skipif(not _has_jht_tables(), reason="jht without legendre_tables")
def test_stored_jht_tables_leave_the_mc_forward_unchanged(jht_jax_kernels) -> None:
    """MASTER covariance with scoped stored Legendre tables equals the recursion path.

    On jht's JAX kernels (``jht_jax_kernels``), the only ones that read stored tables.
    Measured bitwise; gate 1e-12, since another backend may fuse differently. Scaling the
    tables by 1.01 moves the covariance by ~3.5e-2 (gate > 1e-3), so they are in use.
    Gradients: ``test_sht_tables.py`` and ``test_stored_jht_tables_sharded_sim_axis``.
    """
    import dataclasses

    from augr import sht

    with sht.sht_backend("jht"):
        ctx, cleaner = _master_setup(6)
        tabs = sht.build_legendre_tables(16, 24)
        cov = jax.jit(_tables_cov(ctx, cleaner, 3))
        w = jnp.asarray(W_INV)
        ref_c = np.asarray(cov(w, None))
        np.testing.assert_allclose(np.asarray(cov(w, tabs)), ref_c, rtol=1e-12, atol=0.0)
        bad = tuple(dataclasses.replace(t, lam=tuple(1.01 * a for a in t.lam)) for t in tabs)
        cb = np.asarray(cov(w, bad))
        assert np.max(np.abs(cb - ref_c)) / np.max(np.abs(ref_c)) > 1e-3


@pytest.mark.slow
@pytest.mark.skipif(not _has_jht_tables(), reason="jht without legendre_tables")
def test_stored_jht_tables_sharded_sim_axis(tmp_path) -> None:
    """Scoped tables reach a ``shard_map``-ed sim body as a const (4 CPU devices).

    Against the one-device recursion path at the sharded-vs-one-device gate (1e-12).
    """
    from augr import sht

    ref = {}
    with sht.sht_backend("jht"):
        ctx, cleaner = _master_setup(6)
        for b in (1, 3):
            ref[f"cov{b}"], ref[f"grad{b}"] = _tables_cov_grad(ctx, cleaner, None, b)
    out = _shard_child(tmp_path, "tables", devices=4, backend="jht", mode="tables")
    for b in (1, 3):
        assert out[f"sharded{b}"] == 1, f"sim_batch={b}: no shard_map in the trace"
        np.testing.assert_allclose(out[f"cov{b}"], ref[f"cov{b}"], rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(out[f"grad{b}"], ref[f"grad{b}"], rtol=1e-12, atol=0.0)


def _recording_cleaner(base):
    """Wraps a cleaner and records whether each call carried a cov_weight."""
    seen = []

    def rec(*a, **k):
        seen.append("cov_weight" in k)
        return base(*a, **k)

    return rec, seen


def test_cleaner_cov_mask_reaches_the_cleaner_and_moves_the_bandpowers():
    """MASTER: cleaner_cov="mask" hands the mask to every per-sim clean, "full" none; the
    bandpowers differ, and the "mask" forward has a finite gradient in w_inv under jit.
    """
    kw = _ctx_kwargs(6)
    rec, seen = _recording_cleaner(nilc_cleaner())
    ctx_full = make_cutsky_mc_context(cleaner=rec, estimator="master", **kw)
    ctx_mask = make_cutsky_mc_context(cleaner=rec, estimator="master", cleaner_cov="mask",
                                      **kw)
    assert ctx_full.cleaner_cov == "full" and ctx_mask.cleaner_cov == "mask"
    w = jnp.asarray(W_INV)
    seen.clear()
    full = mc_cutsky_cov_traced(w, ctx_full, rec)
    assert seen and not any(seen)
    seen.clear()
    masked = mc_cutsky_cov_traced(w, ctx_mask, rec)
    assert seen and all(seen)
    a, b = np.asarray(full.mean_bandpower), np.asarray(masked.mean_bandpower)
    assert np.all(np.isfinite(b)) and not np.array_equal(a, b)

    g = jax.jit(jax.grad(
        lambda w_: jnp.sum(mc_cutsky_cov_traced(w_, ctx_mask, rec).mean_bandpower)))(w)
    assert np.all(np.isfinite(np.asarray(g))) and np.any(np.asarray(g) != 0)


def test_cleaner_cov_mask_reaches_the_wiener_setup_clean():
    """Wiener: the var_pix_ref setup clean gets the mask under cleaner_cov="mask" only."""
    kw = _ctx_kwargs(2)
    rec, seen = _recording_cleaner(nilc_cleaner(clean_e=True))
    make_cutsky_mc_context(cleaner=rec, estimator="wiener", cleaner_cov="mask", **kw)
    assert seen == [True]
    seen.clear()
    make_cutsky_mc_context(cleaner=rec, estimator="wiener", **kw)
    assert seen == [False]


def test_cleaner_cov_rejects_bad_input():
    kw = _ctx_kwargs(2)
    with pytest.raises(ValueError, match="cleaner_cov must be"):
        make_cutsky_mc_context(cleaner=nilc_cleaner(), cleaner_cov="plane", **kw)
    with pytest.raises(ValueError, match="needs a mask"):
        make_cutsky_mc_context(cleaner=nilc_cleaner(), cleaner_cov="mask",
                               **dict(kw, mask=None))


def test_a_nan_residual_counts_as_unconverged() -> None:
    """A solve whose residual is NaN stops early, and must not pass as converged."""
    import augr.spectrum_stages as ss

    n_iter, rel = jnp.array([5, 5, 10, 10]), jnp.array([1e-9, jnp.nan, 1e-3, 1e-9])
    got = ss._wiener_unconverged(n_iter, rel, 10, 1e-8)
    np.testing.assert_array_equal(np.asarray(got), [False, True, True, False])
