"""Tests for delensing.py — QE lensing reconstruction and residual BB."""

import os
from pathlib import Path
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from augr.config import pico_like, simple_probe
from augr.delensing import (
    LensingSpectra,
    _gl_nodes,
    _interp_at,
    _qe_domain,
    _triangle_geometry,
    compute_n0_eb,
    compute_n0_ee,
    compute_n0_mv,
    compute_n0_tb,
    compute_n0_te,
    compute_n0_tt,
    delens_residual_bb,
    iterate_delensing,
    lensing_kernel,
    load_lensing_spectra,
    residual_cl_bb,
)
from augr.instrument import combined_noise_nl

# -----------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------

@pytest.fixture(scope="module")
def spectra():
    return load_lensing_spectra()


@pytest.fixture(scope="module")
def instrument():
    return simple_probe()


@pytest.fixture(scope="module")
def noise(spectra, instrument):
    """Combined noise on the full ell grid."""
    ells = spectra.ells
    return {
        "tt": combined_noise_nl(instrument, ells, "TT"),
        "ee": combined_noise_nl(instrument, ells, "BB"),  # EE = BB for pol
        "bb": combined_noise_nl(instrument, ells, "BB"),
    }


# -----------------------------------------------------------------------
# LensingSpectra and data loading
# -----------------------------------------------------------------------

class TestLensingSpectra:
    def test_load(self, spectra):
        assert spectra.ell_max == 5000
        assert spectra.ells.shape == (5001,)

    def test_ell_zero_one_vanish(self, spectra):
        for cl in [spectra.cl_tt_unl, spectra.cl_ee_unl, spectra.cl_bb_len]:
            assert cl[0] == 0.0
            assert cl[1] == 0.0

    def test_unlensed_bb_zero(self, spectra):
        """Unlensed scalar BB should be zero (no tensors)."""
        assert jnp.allclose(spectra.cl_bb_unl, 0.0)

    def test_tt_positive(self, spectra):
        """TT should be positive for ell >= 2."""
        assert jnp.all(spectra.cl_tt_unl[2:100] > 0)
        assert jnp.all(spectra.cl_tt_len[2:100] > 0)

    def test_lensed_bb_positive(self, spectra):
        """Lensed BB should be positive for ell >= 2."""
        assert jnp.all(spectra.cl_bb_len[2:300] > 0)

    def test_clpp_positive(self, spectra):
        assert jnp.all(spectra.cl_pp[2:2000] > 0)


# -----------------------------------------------------------------------
# Quadrature and geometry helpers
# -----------------------------------------------------------------------

class TestHelpers:
    def test_gl_nodes_sum(self):
        """GL weights should sum to 2π."""
        _phi, w = _gl_nodes(64)
        assert abs(float(jnp.sum(w)) - 2.0 * np.pi) < 1e-10

    def test_gl_nodes_range(self):
        """GL nodes should be in [0, 2π]."""
        phi, _w = _gl_nodes(128)
        assert float(phi.min()) >= 0.0
        assert float(phi.max()) <= 2.0 * np.pi

    def test_triangle_l2_collinear(self):
        """When φ=0 (l₁ parallel to L), l₂ = |L - l₁|."""
        L = jnp.array([100.0, 200.0])
        phi = jnp.array([0.0])
        l2, _cos2, _sin2 = _triangle_geometry(L, 50.0, phi)
        np.testing.assert_allclose(l2[:, 0], [50.0, 150.0], atol=1e-10)

    def test_interp_out_of_range(self):
        """Interpolation should return 0 outside range."""
        cl = jnp.array([0.0, 0.0, 1.0, 2.0, 3.0])
        assert float(_interp_at(cl, jnp.array([-1.0]))[0]) == 0.0
        assert float(_interp_at(cl, jnp.array([10.0]))[0]) == 0.0


# -----------------------------------------------------------------------
# N_0 limit tests
# -----------------------------------------------------------------------

class TestN0Limits:
    """Test N_0 in physically interpretable limits."""

    def test_eb_high_noise(self, spectra):
        """Infinite noise → N_0 >> C_pp (no reconstruction)."""
        Ls = jnp.array([100.0, 500.0])
        huge = jnp.ones(spectra.ell_max + 1) * 1e10
        n0 = compute_n0_eb(Ls, spectra, huge, huge, l_max=2000, n_phi=64)
        assert jnp.all(n0 > spectra.cl_pp[100] * 1e10)

    def test_eb_low_noise(self, spectra):
        """Very low noise → N_0 finite and much smaller than high-noise case."""
        Ls = jnp.array([100.0])
        huge = jnp.ones(spectra.ell_max + 1) * 1e10
        tiny = jnp.ones(spectra.ell_max + 1) * 1e-20
        n0_high = compute_n0_eb(Ls, spectra, huge, huge, l_max=2000, n_phi=64)
        n0_low = compute_n0_eb(Ls, spectra, tiny, tiny, l_max=2000, n_phi=64)
        assert float(n0_low[0]) < float(n0_high[0]) * 1e-10

    def test_tt_high_noise(self, spectra):
        """TT N_0 also diverges with infinite noise."""
        Ls = jnp.array([100.0])
        huge = jnp.ones(spectra.ell_max + 1) * 1e10
        n0 = compute_n0_tt(Ls, spectra, huge, l_max=2000, n_phi=64)
        assert float(n0[0]) > spectra.cl_pp[100] * 1e10

    def test_mv_better_than_individual(self, spectra, noise):
        """MV N_0 should be smaller than any individual estimator."""
        Ls = jnp.array([100.0, 300.0])
        n0_mv = compute_n0_mv(Ls, spectra, noise["tt"], noise["ee"],
                              noise["bb"], l_max=2000, n_phi=64)
        n0_eb = compute_n0_eb(Ls, spectra, noise["ee"], noise["bb"],
                              l_max=2000, n_phi=64)
        n0_tt = compute_n0_tt(Ls, spectra, noise["tt"], l_max=2000, n_phi=64)
        assert jnp.all(n0_mv < n0_eb)
        assert jnp.all(n0_mv < n0_tt)


# -----------------------------------------------------------------------
# Lensing kernel
# -----------------------------------------------------------------------

class TestLensingKernel:
    def test_kernel_reproduces_camb_bb(self, spectra):
        """K @ C_pp should match CAMB lensed BB within ~5% (flat-sky)."""
        ls = jnp.arange(5, 200, dtype=float)
        Ls = jnp.arange(2, 2001, dtype=float)
        K = lensing_kernel(ls, Ls, spectra, l_max=2000, n_phi=96)

        cl_pp = _interp_at(spectra.cl_pp, Ls)
        cl_bb_kernel = K @ cl_pp
        cl_bb_camb = _interp_at(spectra.cl_bb_len, ls)

        ratio = cl_bb_kernel / cl_bb_camb
        # Flat-sky should be within ~5% of CAMB at ell > 5
        np.testing.assert_allclose(ratio, 1.0, atol=0.05)

    def test_kernel_non_negative(self, spectra):
        """Kernel entries should be non-negative."""
        ls = jnp.arange(10, 50, dtype=float)
        Ls = jnp.arange(10, 500, dtype=float)
        K = lensing_kernel(ls, Ls, spectra, l_max=1000, n_phi=64)
        assert jnp.all(K >= -1e-30)  # allow tiny numerical noise


# -----------------------------------------------------------------------
# Residual BB limits
# -----------------------------------------------------------------------

class TestResidualLimits:
    @pytest.mark.parametrize("backend", ["flat", "fullsky_jax"])
    @pytest.mark.parametrize("with_wee", [False, True])
    def test_no_reconstruction_is_camb_lensed_bb(self, spectra, backend, with_wee):
        """N_0 → ∞: the residual is exactly CAMB's lensed BB, whatever the kernel range.

        The kernel spans only l_E <= l_max and L <= max(Ls); lensing B power
        sourced above that is unremovable, not absent. A residual built as
        ``K @ C_pp`` minus the template fell 11-12% short of CAMB at l_max=1000.
        Measured 2026-11-05: exact (0.0) on both backends, with and without W_EE.
        """
        from augr.delensing_fullsky_jax import residual_cl_bb_fullsky_jax
        ls = jnp.arange(5, 100, dtype=float)
        Ls = jnp.arange(2, 1001, dtype=float)
        n0_huge = jnp.full(Ls.shape, 1e30)
        nl_ee = jnp.full_like(spectra.cl_ee_unl, 5e-5) if with_wee else None
        if backend == "flat":
            res = residual_cl_bb(ls, Ls, spectra, n0_huge, l_max=1000, n_phi=64, nl_ee=nl_ee)
        else:
            res = residual_cl_bb_fullsky_jax(ls, Ls, spectra, n0_huge, 2, 1000, nl_ee=nl_ee)
        np.testing.assert_allclose(np.asarray(res), np.asarray(_interp_at(spectra.cl_bb_len, ls)),
                                   rtol=1e-12)

    @pytest.mark.parametrize("backend", ["flat", "fullsky_jax"])
    def test_only_the_unremovable_tail_differs_from_kernel_eq12(self, spectra, backend):
        """The residual equals the kernel-only Smith+ 2012 Eq. 12,
        ``K @ [C_pp (1 - W_pp)] + (K - K_WEE) @ [C_pp W_pp]``, plus the
        noise-independent tail ``C_BB^len - K @ C_pp``. Measured 1.4e-14.
        """
        from augr.delensing_fullsky_jax import (
            lensing_kernel_fullsky_jax,
            residual_cl_bb_fullsky_jax,
        )
        ls = jnp.arange(5, 100, dtype=float)
        Ls = jnp.arange(2, 1001, dtype=float)
        cpp = _interp_at(spectra.cl_pp, Ls)
        n0 = cpp * 0.5
        w_pp = cpp / (cpp + n0)
        nl_ee = jnp.full_like(spectra.cl_ee_unl, 5e-5)
        w_ee = spectra.cl_ee_unl / (spectra.cl_ee_unl + nl_ee)
        if backend == "flat":
            kern = lambda **k: lensing_kernel(ls, Ls, spectra, 2, 1000, 64, **k)  # noqa: E731
            res = residual_cl_bb(ls, Ls, spectra, n0, l_max=1000, n_phi=64, nl_ee=nl_ee)
        else:
            kern = lambda **k: lensing_kernel_fullsky_jax(ls, Ls, spectra, 2, 1000, **k)  # noqa: E731
            res = residual_cl_bb_fullsky_jax(ls, Ls, spectra, n0, 2, 1000, nl_ee=nl_ee)
        K, K_wee = kern(), kern(w_ee=w_ee)
        kernel_eq12 = K @ (cpp * (1.0 - w_pp)) + (K - K_wee) @ (cpp * w_pp)
        tail = _interp_at(spectra.cl_bb_len, ls) - K @ cpp
        np.testing.assert_allclose(np.asarray(res - kernel_eq12), np.asarray(tail), rtol=1e-12)
        assert float(jnp.min(tail)) > 0.0  # the truncated kernel under-counts lensing

    def test_perfect_reconstruction_leaves_only_the_unremovable_tail(self, spectra):
        """N_0 → 0 (W_EE = 1) removes everything the kernel spans, leaving exactly
        the lensing sourced above its range: ``C_BB^len - K @ C_pp``. At kernel range
        1000 that is ~11% of the lensed BB. Measured 1.5e-11 at N_0 = 1e-30."""
        ls = jnp.arange(5, 100, dtype=float)
        Ls = jnp.arange(2, 1001, dtype=float)
        n0_zero = jnp.ones_like(Ls) * 1e-30
        res = residual_cl_bb(ls, Ls, spectra, n0_zero, l_max=1000, n_phi=64)
        K = lensing_kernel(ls, Ls, spectra, 2, 1000, 64)
        tail = _interp_at(spectra.cl_bb_len, ls) - K @ _interp_at(spectra.cl_pp, Ls)
        np.testing.assert_allclose(np.asarray(res), np.asarray(tail), rtol=1e-9)

    def test_w_ee_1_matches_exact_at_signal_dominated_noise(self, spectra):
        """W_EE=1 (nl_ee=None) should match the exact W_EE formula to high
        precision when the E map is signal-dominated across the kernel's
        ℓ range, since W_EE → 1."""
        ls = jnp.arange(5, 100, dtype=float)
        Ls = jnp.arange(2, 1001, dtype=float)
        # Modest N_0: some delensing, not trivial residual
        cl_pp = _interp_at(spectra.cl_pp, Ls)
        n0 = cl_pp * 0.5

        # Tiny EE noise: C_EE/N_EE ~ 10^4, W_EE ~ 1
        nl_ee_tiny = jnp.full_like(spectra.cl_ee_unl, 1e-10)
        res_approx = residual_cl_bb(ls, Ls, spectra, n0, l_max=1000, n_phi=64)
        res_exact = residual_cl_bb(ls, Ls, spectra, n0, l_max=1000, n_phi=64,
                                   nl_ee=nl_ee_tiny)
        np.testing.assert_allclose(
            np.asarray(res_exact), np.asarray(res_approx), rtol=1e-3,
            err_msg="W_EE=1 approx must match exact when E is signal-dominated")

    def test_w_ee_correction_is_positive_at_ground_depths(self, spectra):
        """At ground-experiment noise levels where C_EE/N_EE drops toward 1,
        the exact W_EE-filtered residual is LARGER than the W_EE=1 approx
        (the delensing credit is reduced because E reconstruction is itself
        noisy).  This is the regime where the simple approximation becomes
        optimistic."""
        ls = jnp.arange(5, 100, dtype=float)
        Ls = jnp.arange(2, 1001, dtype=float)
        cl_pp = _interp_at(spectra.cl_pp, Ls)
        n0 = cl_pp * 0.5

        # Heavy EE noise representative of a 10 uK-arcmin, 30' beam ground
        # experiment (SPT-3G-ish pessimistic scale): N_EE large enough that
        # W_EE drops well below 1 at the lensing peak.
        # 10 uK-arcmin × (pi/10800)^2 in uK^2-sr ~ 8.5e-6
        nl_ee_ground = jnp.full_like(spectra.cl_ee_unl, 5e-5)

        res_approx = residual_cl_bb(ls, Ls, spectra, n0, l_max=1000, n_phi=64)
        res_exact = residual_cl_bb(ls, Ls, spectra, n0, l_max=1000, n_phi=64,
                                   nl_ee=nl_ee_ground)
        # Exact residual should be strictly larger at every ℓ.
        assert np.all(np.asarray(res_exact) > np.asarray(res_approx)), \
            "W_EE<1 correction must make residual larger, not smaller"


# -----------------------------------------------------------------------
# Iterative delensing
# -----------------------------------------------------------------------

class TestIterativeDelensing:
    @pytest.mark.slow
    def test_convergence(self, spectra, noise):
        """Iteration should converge (A_lens_eff stable by iteration 3).

        Slow: flat-sky iterate_delensing at l_max_qe=1000, n_iter=5 is ~25s locally
        and >90s on the 2-core CI runner (its fullsky sibling is already marked slow).
        The lighter test_result_shape below stays in the gate as the iterate smoke.
        """
        result = iterate_delensing(
            spectra, noise["tt"], noise["ee"], noise["bb"],
            L_max=1000, l_max_qe=1000, n_phi=64, n_iter=5,
        )
        assert 0.0 < result.A_lens_eff < 1.0

    def test_result_shape(self, spectra, noise):
        ls = jnp.arange(2, 201, dtype=float)
        result = iterate_delensing(
            spectra, noise["tt"], noise["ee"], noise["bb"],
            ls=ls, L_max=500, l_max_qe=500, n_phi=32, n_iter=2,
        )
        assert result.cl_bb_res.shape == ls.shape
        assert result.n0_mv.shape == result.Ls.shape


class TestFilterRange:
    """The iteration delenses the BB in its filters at every multipole they use."""

    LS = jnp.array([2.0, 20.0, 80.0, 200.0])

    @staticmethod
    def _noise(spectra):
        """PICO-like noise, low enough that lensing B dominates the EB filter."""
        inst = pico_like()
        pol = combined_noise_nl(inst, spectra.ells, "BB")
        return combined_noise_nl(inst, spectra.ells, "TT"), pol, pol

    @staticmethod
    def _dense_reference(spectra, nls, ls, l_max, l_max_b, n_iter, **kw):
        """The same iteration with the residual solved at every integer l <= l_max_b."""
        nl_tt, nl_ee, nl_bb = nls
        Ls = np.arange(2, l_max + 1, dtype=float)
        all_ls = np.arange(2, l_max_b + 1, dtype=float)
        bb = spectra.cl_bb_len
        for _ in range(n_iter):
            n0 = compute_n0_mv(Ls, spectra, nl_tt, nl_ee, bb - spectra.cl_bb_len + nl_bb,
                               2, l_max, **kw)
            res = residual_cl_bb(all_ls, Ls, spectra, n0, 2, l_max, nl_ee=nl_ee, **kw)
            bb = spectra.cl_bb_len.at[2:l_max_b + 1].set(res)
        return np.asarray(res)[np.asarray(ls, dtype=int) - 2], np.asarray(n0)

    @pytest.mark.parametrize("fullsky", [False, True])
    def test_matches_dense_iteration(self, spectra, fullsky):
        """Full sky: only the E/T leg is cut at l_max_qe, so B reaches l_max_qe + L_max."""
        nls = self._noise(spectra)
        l_max = 250 if fullsky else 500
        kw = dict(fullsky=True, backend="jax") if fullsky else dict(n_phi=32)
        ls = self.LS[:3] if fullsky else self.LS
        ref, ref_n0 = self._dense_reference(spectra, nls, ls, l_max,
                                            2 * l_max if fullsky else l_max, 3, **kw)
        got = iterate_delensing(spectra, *nls, ls=ls, L_max=l_max, l_max_qe=l_max,
                                n_iter=3, **kw)
        np.testing.assert_allclose(np.asarray(got.cl_bb_res), ref, rtol=1e-3)
        # N_0 is what the filters set directly; full sky at this l_max shows it only here.
        np.testing.assert_allclose(np.asarray(got.n0_mv), ref_n0, rtol=5e-3)

    def test_independent_of_requested_ls(self, spectra):
        """The residual at a multipole does not depend on which others are requested."""
        nls = self._noise(spectra)
        kw = dict(L_max=500, l_max_qe=500, n_phi=32, n_iter=3)
        few = iterate_delensing(spectra, *nls, ls=self.LS, **kw)
        many = iterate_delensing(spectra, *nls, ls=jnp.arange(2, 301, dtype=float), **kw)
        at = np.asarray(self.LS, dtype=int) - 2
        np.testing.assert_allclose(np.asarray(few.cl_bb_res),
                                   np.asarray(many.cl_bb_res)[at], rtol=1e-12)
        np.testing.assert_allclose(np.asarray(few.n0_mv), np.asarray(many.n0_mv), rtol=1e-12)


# Light delensing config (mirrors test_result_shape) so the differentiable
# tests below stay in the fast gate.
# fullsky=False pins these tests to the flat-sky Gauss-Legendre path they
# characterize (the design forward defaults to full-sky sampled since
# 2026-09-06; iterate_delensing's own default is still flat-sky, and
# test_matches_iterate compares the two entry points bit-for-bit).
_DIFF_KW = dict(ls=jnp.arange(2, 201, dtype=float),
                L_max=300, l_max_qe=300, n_phi=32, n_iter=2, fullsky=False)


class TestDifferentiableDelensing:
    """delens_residual_bb (flat-sky) is jit- and grad-clean (issue #45)."""

    def test_matches_iterate(self, spectra, noise):
        """delens_residual_bb equals iterate_delensing.cl_bb_res bit-for-bit."""
        cl = delens_residual_bb(
            spectra, noise["tt"], noise["ee"], noise["bb"], **_DIFF_KW)
        res = iterate_delensing(
            spectra, noise["tt"], noise["ee"], noise["bb"], **_DIFF_KW)
        np.testing.assert_array_equal(np.asarray(cl),
                                      np.asarray(res.cl_bb_res))

    def test_jit_matches_eager(self, spectra, noise):
        """jit (spectra + knobs closed over) reproduces the eager result."""
        eager = delens_residual_bb(
            spectra, noise["tt"], noise["ee"], noise["bb"], **_DIFF_KW)
        jit_fn = jax.jit(
            lambda a, b, c: delens_residual_bb(spectra, a, b, c, **_DIFF_KW))
        jitted = jit_fn(noise["tt"], noise["ee"], noise["bb"])
        # The whole flat-sky trace is lax.scan + jnp, so jit reorders only
        # fusion, not math; 1e-12 is far below any physical tolerance.
        np.testing.assert_allclose(np.asarray(jitted), np.asarray(eager),
                                   rtol=1e-12, atol=0.0)

    def test_grad_finite_and_fd_consistent(self, spectra, noise):
        """jax.grad wrt each noise spectrum is finite and matches central FD.

        FD is taken along the scale-consistent direction v = nl_bb
        (multiplicative perturbation), which stays in the smooth
        positive-noise interior instead of pushing low-ell noise negative.
        """
        def scalar_of(a, b, c):
            return jnp.sum(
                delens_residual_bb(spectra, a, b, c, **_DIFF_KW))

        nl_tt, nl_ee, nl_bb = noise["tt"], noise["ee"], noise["bb"]
        g_tt, g_ee, g_bb = jax.grad(scalar_of, argnums=(0, 1, 2))(
            nl_tt, nl_ee, nl_bb)
        for g in (g_tt, g_ee, g_bb):
            assert jnp.all(jnp.isfinite(g))

        h = 1e-4
        f_plus = scalar_of(nl_tt, nl_ee, nl_bb * (1 + h))
        f_minus = scalar_of(nl_tt, nl_ee, nl_bb * (1 - h))
        fd = float((f_plus - f_minus) / (2 * h))
        ad = float(jnp.dot(g_bb, nl_bb))
        np.testing.assert_allclose(fd, ad, rtol=1e-4)


# -----------------------------------------------------------------------
# QE domain cut (l_min <= l2 <= l_max)
# -----------------------------------------------------------------------

class TestQEDomainCut:
    """The QE reconstruction cut is geometric, not a property of the noise.

    ``l2 = L - l1`` runs over ``[|L - l1|, L + l1]``, so it leaves
    ``[l_min, l_max]``. Below ``l_min`` the CAMB templates are exactly
    zero while the *total* retains the noise floor, so the historical
    ``denom > 0`` test let those cells through with a denominator ~1e10
    too small. Measured on TT that made flat-sky N_0 400-2000x too
    small versus the plancklens-validated full-sky path.
    """

    _KW: ClassVar = {"ls": jnp.arange(2, 101, dtype=float), "L_max": 200,
                     "l_min_qe": 2, "l_max_qe": 200, "n_iter": 1}

    def test_qe_domain_excludes_out_of_range_l2(self):
        """Cells with l2 outside [l_min, l_max] are masked out even when
        the denominator is comfortably positive."""
        l2 = jnp.array([0.5, 1.0, 2.0, 100.0, 200.0, 200.5, 300.0])
        denom = jnp.ones_like(l2)          # positive everywhere
        ok = np.asarray(_qe_domain(l2, denom, 2, 200))
        assert list(ok) == [False, False, True, True, True, False, False]

    def test_positive_denominator_alone_is_not_enough(self):
        """Regression on the specific failure: at l=0,1 the templates are
        zero but the total is the (positive) noise floor, so `denom > 0`
        passes and the geometric cut is what rejects the cell."""
        l2 = jnp.array([1.0])
        denom = jnp.array([1.7e-7])        # noise-floor-sized, but > 0
        assert bool(denom[0] > 0)
        assert not bool(_qe_domain(l2, denom, 2, 200)[0])

    def test_residual_converges_under_phi_refinement(self, spectra, noise):
        """C_res must settle as n_phi grows; it used to wobble at ~1e-3.

        Measured in THIS config (simple_probe, l_max_qe=200, n_iter=1):
        max relative change over 128 -> 256 is 3.0e-6. The pre-fix code
        gives ~1e-3 and non-monotone, so the 1e-4 gate separates them by
        ~30x on both sides.
        """
        a = np.asarray(delens_residual_bb(spectra, noise["tt"], noise["bb"],
                                          noise["bb"], n_phi=128, **self._KW))
        b = np.asarray(delens_residual_bb(spectra, noise["tt"], noise["bb"],
                                          noise["bb"], n_phi=256, **self._KW))
        assert np.max(np.abs(b / a - 1.0)) < 1e-4

    @pytest.mark.parametrize("fwhm_arcmin", [30.0, 12.0])
    def test_grad_matches_fd_along_ell_reweighting_direction(
            self, spectra, noise, fwhm_arcmin):
        """AD vs FD along a direction that reweights ell, on two designs.

        The other gradient gates in this file and in test_optimize.py all
        step along a *uniform rescale* of nl_bb (or of n_det, which
        `_combined_white_nl_bb` turns into one). That direction averages
        the per-multipole quadrature error away and cannot move the
        domain boundary, so it passed even against the pre-fix gradient.
        A beam change is the honest design direction:
        d(nl)/d(fwhm) ~ nl * l(l+1) * fwhm / (4 ln 2).

        Measured here: rel = 1.4e-9 (30') and 3.8e-9 (12'); the pre-fix
        code gives 3e-4 at the same step and its AD is wrong in
        magnitude by ~31x, not merely noisy.
        """
        arcmin = np.pi / 180.0 / 60.0
        ells = np.asarray(spectra.ells)
        f = fwhm_arcmin * arcmin
        nl = noise["bb"]
        v = nl * jnp.array(ells * (ells + 1) * (f * arcmin) / (4 * np.log(2)))

        def scalar(n):
            return jnp.sum(delens_residual_bb(spectra, noise["tt"], n, n,
                                              n_phi=128, **self._KW))

        ad = float(jnp.dot(jax.grad(scalar)(nl), v))
        h = 1e-4
        fd = float((scalar(nl + h * v) - scalar(nl - h * v)) / (2 * h))
        assert abs(fd / ad - 1.0) < 1e-6

    @pytest.mark.slow
    def test_flat_sky_agrees_with_fullsky_after_geometric_factor(
            self, spectra, noise):
        """Flat-sky N_0^TT must track the plancklens-validated full-sky
        path up to the known (L+1)^2/L^2 flat-vs-full geometric factor
        (quantified in scripts/n0_validation/controlled_input_test.py).

        Measured: 0.993 / 1.003 / 1.005 / 1.005 at L = 10/30/80/150.
        Pre-fix the same ratio was 5e-4 to 7e-3 -- i.e. flat-sky N_0 was
        400-2000x too small. Gate at 5%.
        """
        Ls = jnp.array([10.0, 30.0, 80.0, 150.0])
        flat = np.asarray(compute_n0_tt(Ls, spectra, noise["tt"], 2, 300,
                                        n_phi=512))
        full = np.asarray(compute_n0_tt(Ls, spectra, noise["tt"], 2, 300,
                                        fullsky=True))
        Lv = np.asarray(Ls)
        ratio = (flat / full) / ((Lv + 1) ** 2 / Lv ** 2)
        assert np.all(np.abs(ratio - 1.0) < 0.05)


# -----------------------------------------------------------------------
# TE filter (HO02 Eq. 13)
# -----------------------------------------------------------------------

class TestTEFilter:
    """The TE filter is HO02 Eq. 13, not a diagonal approximation.

    Unlike the other four estimators TE has C^{xx'} != 0, so neither
    Eq. 14 (x = x') nor Eq. 15 (C~^{xx'} = 0) applies. The historical
    'ho02_diag_approx' denominator C_TT(l1)C_EE(l2) + C_TE(l1)C_TE(l2)
    is not sign-definite (the arguments differ -- it is not a square),
    which puts a negative contribution into an inverse variance.
    """

    _LS: ClassVar = jnp.array([2.0, 50.0, 200.0, 350.0])
    _KW: ClassVar = {"l_min": 2, "l_max": 500}

    def test_cauchy_schwarz_holds_on_total_spectra(self, spectra, noise):
        """Eq. 13's denominator is non-negative because C_TE^2 <= C_TT*C_EE.

        Checked on the actual *total* (lensed + noise) spectra the filter
        uses, not just in principle -- the guarantee is what makes the
        exact filter's integrand sign-definite.
        """
        tt = np.asarray(spectra.cl_tt_len + noise["tt"])
        ee = np.asarray(spectra.cl_ee_len + noise["ee"])
        te = np.asarray(spectra.cl_te_len)
        assert np.all(te**2 <= tt * ee)

    def test_exact_filter_is_finite_where_diag_approx_diverges(
            self, spectra, noise):
        """The historical filter returns inf / flips sign; Eq. 13 does not.

        n_phi=256 at L=200 is the measured failure point:  goes
        negative there under 'ho02_diag_approx' and trips the total>0
        guard. Eq. 13 is finite at every n_phi.
        """
        for n_phi in (128, 256, 512):
            exact = compute_n0_te(self._LS, spectra, noise["tt"], noise["ee"],
                                  n_phi=n_phi, te_filter="ho02_exact",
                                  **self._KW)
            assert np.all(np.isfinite(np.asarray(exact)))
            assert np.all(np.asarray(exact) > 0)

    def test_exact_filter_converges_under_phi_refinement(
            self, spectra, noise):
        """Refining n_phi must shrink the change; the old filter wobbles.

        Tolerance measured in this configuration (simple_probe noise,
        l_max=500): the 256->512 step moves N_0^TE by <1e-3 at every L
        tested, against O(1) swings (and an inf) for 'ho02_diag_approx'.
        """
        a = np.asarray(compute_n0_te(self._LS, spectra, noise["tt"],
                                     noise["ee"], n_phi=256,
                                     te_filter="ho02_exact", **self._KW))
        b = np.asarray(compute_n0_te(self._LS, spectra, noise["tt"],
                                     noise["ee"], n_phi=512,
                                     te_filter="ho02_exact", **self._KW))
        assert np.all(np.abs(b / a - 1.0) < 1e-3)

    def test_te_filter_is_honoured_on_the_flat_sky_path(
            self, spectra, noise):
        """te_filter used to be silently ignored unless fullsky=True."""
        vals = [
            np.asarray(compute_n0_te(self._LS, spectra, noise["tt"],
                                     noise["ee"], n_phi=128, te_filter=f,
                                     **self._KW))
            for f in ("ho02_exact", "ho02_diag_approx", "strict_diagonal")
        ]
        # Compare RELATIVE differences: every value here is below
        # np.allclose's default atol=1e-8, so allclose would call them
        # equal no matter how far apart they are.
        assert np.max(np.abs(vals[1] / vals[0] - 1.0)) > 1e-3
        assert np.max(np.abs(vals[2] / vals[0] - 1.0)) > 1e-3

    def test_unknown_te_filter_raises(self, spectra, noise):
        with pytest.raises(ValueError, match="te_filter must be one of"):
            compute_n0_te(self._LS, spectra, noise["tt"], noise["ee"],
                          te_filter="not_a_filter")


# -----------------------------------------------------------------------
# Wigner 3j
# -----------------------------------------------------------------------

class TestWigner3j:
    def test_000_closed_form(self):
        """(l1 l2 L; 0 0 0) closed form matches pywigxjpf."""
        import pywigxjpf

        from augr.wigner import wigner3j_000
        pywigxjpf.wig_table_init(2 * 3000, 9)
        pywigxjpf.wig_temp_init(2 * 3000)

        for l1, l2, L in [(10, 8, 6), (100, 98, 50), (1000, 998, 200)]:
            ours = wigner3j_000(l1, l2, L)
            ref = pywigxjpf.wig3jj(2*l1, 2*l2, 2*L, 0, 0, 0)
            np.testing.assert_allclose(ours, ref, rtol=1e-10)

        # Parity selection: zero when l1+l2+L is odd
        assert wigner3j_000(10, 8, 5) == 0.0

        pywigxjpf.wig_temp_free()
        pywigxjpf.wig_table_free()

    def test_scalar_recursion(self):
        """Backward SG recursion matches pywigxjpf for (j1,j2,j;2,-2,0)."""
        import pywigxjpf

        from augr.wigner import wigner3j_recurse
        pywigxjpf.wig_table_init(2 * 3000, 9)
        pywigxjpf.wig_temp_init(2 * 3000)

        for j1, j2 in [(100, 50), (500, 300), (1000, 500)]:
            j_vals, w = wigner3j_recurse(j1, j2, 2, -2)
            for i in range(0, len(j_vals), max(1, len(j_vals) // 5)):
                j = int(j_vals[i])
                ref = pywigxjpf.wig3jj(2*j1, 2*j2, 2*j, 4, -4, 0)
                if abs(ref) > 1e-15:
                    np.testing.assert_allclose(w[i], ref, rtol=1e-10)

        pywigxjpf.wig_temp_free()
        pywigxjpf.wig_table_free()

    def test_vectorized_matches_scalar(self):
        """Vectorized recursion matches scalar for all l1 values."""
        from augr.wigner import wigner3j_recurse, wigner3j_vectorized

        L = 50
        l1_arr = np.array([80., 100., 120.])
        l2_grid, w_vec = wigner3j_vectorized(L, l1_arr, m1=2, m2=-2)

        for idx, l1 in enumerate([80, 100, 120]):
            j_vals, w_scalar = wigner3j_recurse(int(l1), L, 2, -2)
            for j_idx, j_val in enumerate(j_vals):
                l2_idx = int(j_val) - int(l2_grid[0])
                if 0 <= l2_idx < len(l2_grid):
                    np.testing.assert_allclose(
                        w_vec[idx, l2_idx], w_scalar[j_idx], atol=1e-15)

    def test_physical_coupling(self):
        """Physical coupling (l1,l2,L;2,0,-2) = (-1)^s × (l1,L,l2;2,-2,0)."""
        import pywigxjpf

        from augr.wigner import wigner3j_vectorized
        pywigxjpf.wig_table_init(2 * 3000, 9)
        pywigxjpf.wig_temp_init(2 * 3000)

        L = 200
        l1_arr = np.arange(100, 501, dtype=float)
        l2_grid, w3j = wigner3j_vectorized(L, l1_arr, m1=2, m2=-2)
        parity = (-1.0) ** (l1_arr[:, None] + l2_grid[None, :] + L)
        w_phys = parity * w3j

        max_err = 0
        for i_l1 in range(0, len(l1_arr), 50):
            l1 = int(l1_arr[i_l1])
            for i_l2 in range(0, len(l2_grid), 20):
                l2 = int(l2_grid[i_l2])
                if abs(l1 - L) <= l2 <= l1 + L and l2 >= 2:
                    ref = pywigxjpf.wig3jj(2*l1, 2*l2, 2*L, 4, 0, -4)
                    if abs(ref) > 1e-15:
                        err = abs(w_phys[i_l1, i_l2] - ref) / abs(ref)
                        max_err = max(max_err, err)

        assert max_err < 1e-10, f"Physical coupling error: {max_err:.2e}"

        pywigxjpf.wig_temp_free()
        pywigxjpf.wig_table_free()

    @pytest.mark.parametrize("m1,m2,m3,L,l1_lo,l1_hi,l2_min", [
        (-2, 0, 2, 1500, 1000, 3000, 2),   # delensing config on its own grid
        (2, -2, 0, 2000, 500, 2600, 0),    # MASTER config on its own grid
    ])
    def test_closed_form_spin2_large_l(self, m1, m2, m3, L, l1_lo, l1_hi, l2_min):
        """Closed-form spin-2 table (issue #48) vs pywigxjpf at production multipoles.

        Both J parities, sampled every 50 in l2 along rows l1 = l1_lo, +250, ...
        Measured worst 8.5e-14 relative (the SG table it replaces measured
        6.2e-13 on the same cells); gate 1e-11 on cells with |ref| > 1e-3 of the
        row's largest symbol, exact zeros on the |m| <= j rows.
        """
        pywigxjpf = pytest.importorskip("pywigxjpf")
        from augr.wigner_jax import spin2_body
        pywigxjpf.wig_table_init(2 * 8000, 3)
        pywigxjpf.wig_temp_init(2 * 8000)
        try:
            l1 = jnp.arange(l1_lo, l1_hi + 1, 250, dtype=float)
            l2_max = l1_hi + L
            w = np.asarray(spin2_body(float(L), l1, m1, m2, m3, l2_min, l2_max))
            checked = 0
            for i, a in enumerate(l1.astype(int)):
                a = int(a)
                scale = np.abs(w[i]).max()
                for l2 in range(max(abs(a - L), l2_min), min(a + L, l2_max) + 1, 50):
                    ref = pywigxjpf.wig3jj(2 * a, 2 * L, 2 * l2, 2 * m1, 2 * m2, 2 * m3)
                    got = w[i, l2 - l2_min]
                    if abs(ref) > 1e-3 * scale:
                        assert abs(got - ref) / abs(ref) < 1e-11, (a, L, l2, got, ref)
                        checked += 1
                    else:
                        assert abs(got - ref) < 1e-11 * scale, (a, L, l2, got, ref)
            assert checked > 200
        finally:
            pywigxjpf.wig_temp_free()
            pywigxjpf.wig_table_free()

    def test_closed_form_000_large_l(self):
        """Closed-form (l1 l2 L; 0 0 0) table vs pywigxjpf at production multipoles.

        Measured worst 4e-16 relative with the exact g table (a gammaln-built
        table sat at 1e-11); gate 1e-12.
        """
        pywigxjpf = pytest.importorskip("pywigxjpf")
        from augr.wigner_jax import spin0_body
        pywigxjpf.wig_table_init(2 * 8000, 3)
        pywigxjpf.wig_temp_init(2 * 8000)
        try:
            L = 1200
            l1 = jnp.arange(500, 3001, 250, dtype=float)
            w = np.asarray(spin0_body(float(L), l1, 2, 3000))
            checked = 0
            for i, a in enumerate(l1.astype(int)):
                a = int(a)
                for l2 in range(max(abs(a - L), 2), min(a + L, 3000) + 1, 37):
                    ref = pywigxjpf.wig3jj(2 * a, 2 * l2, 2 * L, 0, 0, 0)
                    got = w[i, l2 - 2]
                    if ref == 0.0:
                        assert got == 0.0
                    else:
                        assert abs(got - ref) / abs(ref) < 1e-12, (a, l2, L, got, ref)
                        checked += 1
            assert checked > 100
        finally:
            pywigxjpf.wig_temp_free()
            pywigxjpf.wig_table_free()


# -----------------------------------------------------------------------
# Full-sky tests
# -----------------------------------------------------------------------

class TestFullSkyKernel:
    @pytest.mark.slow
    def test_matches_camb_low_ell(self, spectra):
        """Full-sky kernel reproduces CAMB BB at l=5,10,20 within 1%.

        Uses Smith et al. (2012) Eq. 6-7 coupling via cyclic 3j identity.
        Residual ~0.8% error is from the first-order gradient approximation
        (CAMB uses the full resummed lensing calculation).
        """
        ls = jnp.array([5., 10., 20.])
        Ls = jnp.arange(2, 2001, dtype=float)
        K = lensing_kernel(ls, Ls, spectra, l_max=2000, fullsky=True)
        cl_pp = jnp.array([float(spectra.cl_pp[int(L)]) for L in Ls])
        cl_bb_full = K @ cl_pp
        cl_bb_camb = jnp.array([float(spectra.cl_bb_len[int(ell)]) for ell in ls])
        ratio = cl_bb_full / cl_bb_camb
        np.testing.assert_allclose(ratio, 1.0, atol=0.015)


class TestFullSkyN0:
    def test_eb_finite(self, spectra, noise):
        """Full-sky EB N_0 should be finite and positive."""
        Ls = jnp.array([50., 100., 500.])
        n0 = compute_n0_eb(Ls, spectra, noise["ee"], noise["bb"],
                           l_max=1000, fullsky=True)
        assert jnp.all(n0 > 0)
        assert jnp.all(jnp.isfinite(n0))

    def test_eb_decreasing(self, spectra, noise):
        """N_0 should decrease with L (better reconstruction at high L)."""
        Ls = jnp.array([50., 200., 500., 1000.])
        n0 = compute_n0_eb(Ls, spectra, noise["ee"], noise["bb"],
                           l_max=1000, fullsky=True)
        assert float(n0[0]) > float(n0[1]) > float(n0[2]) > float(n0[3])


@pytest.mark.slow
class TestFullSkyIteration:
    def test_convergence(self, spectra, noise):
        """Full-sky iteration should converge with 0 < A_lens_eff < 1."""
        result = iterate_delensing(
            spectra, noise["tt"], noise["ee"], noise["bb"],
            L_max=500, l_max_qe=500, n_iter=3, fullsky=True,
        )
        assert 0.0 < result.A_lens_eff < 1.0

    def test_better_than_no_delensing(self, spectra, noise):
        """Residual BB should be less than lensed BB at low ell."""
        result = iterate_delensing(
            spectra, noise["tt"], noise["ee"], noise["bb"],
            L_max=500, l_max_qe=500, n_iter=2, fullsky=True,
        )
        cl_bb_lens = _interp_at(spectra.cl_bb_len, result.ls)
        # At least some delensing should happen
        assert float(jnp.sum(result.cl_bb_res)) < float(jnp.sum(cl_bb_lens))


# -----------------------------------------------------------------------
# Signal model integration
# -----------------------------------------------------------------------

class TestSignalModelIntegration:
    def test_delensed_mode_no_alens(self, spectra, noise):
        """In delensed mode, A_lens is not a parameter."""
        from augr.foregrounds import GaussianForegroundModel
        from augr.signal import SignalModel
        from augr.spectra import CMBSpectra

        result = iterate_delensing(
            spectra, noise["tt"], noise["ee"], noise["bb"],
            L_max=500, l_max_qe=500, n_phi=32, n_iter=2,
        )

        inst = simple_probe()
        cmb = CMBSpectra()
        fg = GaussianForegroundModel()
        signal = SignalModel(inst, fg, cmb,
                             delensed_bb=result.cl_bb_res,
                             delensed_bb_ells=result.ls)

        assert "A_lens" not in signal.parameter_names
        assert "r" in signal.parameter_names
        assert signal.n_params == 1 + len(fg.parameter_names)

    def test_delensed_data_vector_shape(self, spectra, noise):
        """Data vector and Jacobian have correct shapes in delensed mode."""
        from augr.config import FIDUCIAL_BK15
        from augr.foregrounds import GaussianForegroundModel
        from augr.signal import SignalModel, flatten_params
        from augr.spectra import CMBSpectra

        result = iterate_delensing(
            spectra, noise["tt"], noise["ee"], noise["bb"],
            L_max=500, l_max_qe=500, n_phi=32, n_iter=2,
        )

        inst = simple_probe()
        cmb = CMBSpectra()
        fg = GaussianForegroundModel()
        signal = SignalModel(inst, fg, cmb,
                             delensed_bb=result.cl_bb_res,
                             delensed_bb_ells=result.ls)

        fid = {k: v for k, v in FIDUCIAL_BK15.items() if k != "A_lens"}
        params = flatten_params(fid, signal.parameter_names)

        dv = signal.data_vector(params)
        J = signal.jacobian(params)

        assert dv.shape == (signal.n_data,)
        assert J.shape == (signal.n_data, signal.n_params)
        # Jacobian should have no A_lens column
        assert J.shape[1] == signal.n_params


# -----------------------------------------------------------------------
# Cross-validation against plancklens (LiteBIRD-PTEP fiducial)
#
# Reference NPZ from scripts/n0_validation/run_plancklens.py; regen recipe in
# scripts/n0_validation/README.md. Compares augr's compute_n0_* on the *same*
# nl_*/cl_* arrays against the saved reference. Shared conventions: response =
# unlensed C_l, filter = lensed + noise, MV = diagonal 1/Sum 1/N_0_alpha.
# -----------------------------------------------------------------------

# Measured agreement on the LiteBIRD-PTEP fiducial is ~1e-6 in the bulk and
# ~1e-4 at L > 2000, where both codes feel the l1+l2 boundary truncation; 1e-3
# is headroom that catches regressions without being noisy.
#
# Only TT is compared: plancklens 'p_p' / 'p' include inter-estimator
# cross-correlations (joint GMV) where augr's MV is diagonal (HO02 Eq. 22).
# That difference is real physics and varies with estimator weights, so it is
# not something to lock into a tolerance test.
N0_REF_PATH = Path(__file__).resolve().parents[1] / "data" / "n0_reference_litebird.npz"
TOL_FULLSKY_TT_BULK = 1e-3   # bulk-L window
TOL_FULLSKY_TT_TAIL = 1e-3   # high-L (l > 2000) where both feel boundary trunc

# TE is weighted differently in augr and plancklens, so it agrees less closely than the
# other four estimators; see TestN0TEAgainstPlancklens. The band stops at L=1800 to avoid the C_TE
# zero-crossings near l~1850.
TOL_FULLSKY_TE_BULK = 3e-2   # measured 2.35e-2 (te_filter='ho02_exact')
L_BULK_TE = (10, 1800)

L_BULK = (10, 2000)
L_HIGH = (2001, 3000)


def _load_reference():
    """Load the in-tree plancklens reference NPZ, or skip if absent."""
    if not N0_REF_PATH.exists():
        pytest.skip(
            f"plancklens reference not found at {N0_REF_PATH.relative_to(Path.cwd())}; "
            "run scripts/n0_validation/run_plancklens.py and copy the output to "
            "data/n0_reference_litebird.npz to enable this test."
        )
    npz = np.load(N0_REF_PATH, allow_pickle=True)
    return {k: npz[k] for k in npz.files}


def _make_spectra(ref):
    return LensingSpectra(
        ells=jnp.asarray(ref["ells"]),
        cl_tt_unl=jnp.asarray(ref["cl_tt_unl"]),
        cl_ee_unl=jnp.asarray(ref["cl_ee_unl"]),
        cl_bb_unl=jnp.asarray(ref["cl_bb_unl"]),
        cl_te_unl=jnp.asarray(ref["cl_te_unl"]),
        cl_tt_len=jnp.asarray(ref["cl_tt_len"]),
        cl_ee_len=jnp.asarray(ref["cl_ee_len"]),
        cl_bb_len=jnp.asarray(ref["cl_bb_len"]),
        cl_te_len=jnp.asarray(ref["cl_te_len"]),
        cl_pp=jnp.asarray(ref["cl_pp"]),
    )


def _max_rel_err_in_window(augr_n0, ref_n0, Ls, lo, hi):
    """|augr - ref| / |ref| max over Ls in [lo, hi]."""
    augr_n0 = np.asarray(augr_n0)
    ref_n0 = np.asarray(ref_n0)
    mask = (Ls >= lo) & (Ls <= hi) & np.isfinite(augr_n0) & np.isfinite(ref_n0) & (ref_n0 != 0)
    if not mask.any():
        return 0.0
    rel = np.abs(augr_n0[mask] - ref_n0[mask]) / np.abs(ref_n0[mask])
    return float(rel.max())


@pytest.mark.slow
class TestN0AgainstPlancklens:
    """Augr full-sky TT N_0 must match plancklens at LiteBIRD-PTEP.

    Full-sky augr is the apples-to-apples comparison against plancklens
    (which is full-sky natively). The flat-sky augr path is validated
    separately by the closed-form ``controlled_input_test.py`` and
    cannot match a full-sky reference at low L (geometric factor).

    PP and MV combinations are NOT tested: augr uses the diagonal
    HO02 Eq.22 ``1/Sum 1/N_alpha`` while plancklens 'p_p' / 'p' include
    inter-estimator cross-correlations (joint GMV). The diagonal
    answer is strictly larger than the joint GMV; the size of the gap
    is real physics, not a bug to test against.

    Slow because full-sky N_0 takes ~10 minutes for ~140 Ls.
    """

    def test_tt_max_rel_err_in_bulk(self):
        ref = _load_reference()
        spectra = _make_spectra(ref)
        Ls = jnp.asarray(ref["Ls"], dtype=float)
        nl_tt = jnp.asarray(ref["nl_tt"])

        augr_n0 = compute_n0_tt(Ls, spectra, nl_tt, fullsky=True)
        ref_n0 = ref["n0_tt"]
        Ls_np = np.asarray(Ls)

        err_bulk = _max_rel_err_in_window(augr_n0, ref_n0, Ls_np, *L_BULK)
        assert err_bulk <= TOL_FULLSKY_TT_BULK, (
            f"full-sky N_0^TT: bulk-L max-rel-err = "
            f"{err_bulk:.4e} > {TOL_FULLSKY_TT_BULK:.4e}"
        )

    def test_tt_max_rel_err_at_high_L(self):
        ref = _load_reference()
        spectra = _make_spectra(ref)
        Ls = jnp.asarray(ref["Ls"], dtype=float)
        nl_tt = jnp.asarray(ref["nl_tt"])

        augr_n0 = compute_n0_tt(Ls, spectra, nl_tt, fullsky=True)
        ref_n0 = ref["n0_tt"]
        Ls_np = np.asarray(Ls)

        err_high = _max_rel_err_in_window(augr_n0, ref_n0, Ls_np, *L_HIGH)
        assert err_high <= TOL_FULLSKY_TT_TAIL, (
            f"full-sky N_0^TT: high-L max-rel-err = "
            f"{err_high:.4e} > {TOL_FULLSKY_TT_TAIL:.4e}"
        )


@pytest.mark.slow
class TestN0EEAgainstPlancklens:
    """Augr full-sky EE N_0 must match plancklens 'pee' to <1e-3 in bulk-L.

    Locks in the resolution of the previously documented "5-20x"
    EE / EB residual: it was a sign error in the m_3 term of
    augr.wigner._sg_b (Schulten-Gordon recursion coefficient), not
    a missing spin-lowering branch. The earlier `derivation.md`
    diagnosis ("two-branch fix needed") is superseded; once
    ``_sg_b`` honors SG 1975 Eq. 5 sign convention, the existing
    Hu-Okamoto Eq. 14 single-bracket implementation matches
    plancklens to <1e-7 in the realistic bulk.
    """

    def test_ee_max_rel_err_in_bulk(self):
        ref = _load_reference()
        spectra = _make_spectra(ref)
        Ls = jnp.asarray(ref["Ls"], dtype=float)
        nl_ee = jnp.asarray(ref["nl_ee"])

        augr_n0 = compute_n0_ee(Ls, spectra, nl_ee, fullsky=True)
        ref_n0 = ref["n0_ee"]
        Ls_np = np.asarray(Ls)

        err_bulk = _max_rel_err_in_window(augr_n0, ref_n0, Ls_np, *L_BULK)
        assert err_bulk <= TOL_FULLSKY_TT_BULK, (
            f"full-sky N_0^EE: bulk-L max-rel-err = "
            f"{err_bulk:.4e} > {TOL_FULLSKY_TT_BULK:.4e}"
        )


@pytest.mark.slow
class TestN0EBAgainstPlancklens:
    """Augr full-sky EB N_0 must match plancklens 'p_eb' (symmetrized).

    augr's ``compute_n0_eb`` weights both the EE and BB legs
    symmetrically (Smith+ 2012 Eq. 6-7 with parity-odd coupling),
    so the apples-to-apples plancklens reference is the symmetrized
    'p_eb' = (peb + pbe)/2 variant exposed by ``run_plancklens.py``.
    """

    def test_eb_max_rel_err_in_bulk(self):
        ref = _load_reference()
        spectra = _make_spectra(ref)
        Ls = jnp.asarray(ref["Ls"], dtype=float)
        nl_ee = jnp.asarray(ref["nl_ee"])
        nl_bb = jnp.asarray(ref["nl_bb"])

        augr_n0 = compute_n0_eb(Ls, spectra, nl_ee, nl_bb, fullsky=True)
        ref_n0 = ref["n0_eb"]
        Ls_np = np.asarray(Ls)

        err_bulk = _max_rel_err_in_window(augr_n0, ref_n0, Ls_np, *L_BULK)
        assert err_bulk <= TOL_FULLSKY_TT_BULK, (
            f"full-sky N_0^EB: bulk-L max-rel-err = "
            f"{err_bulk:.4e} > {TOL_FULLSKY_TT_BULK:.4e}"
        )


@pytest.mark.slow
class TestN0TEAgainstPlancklens:
    """Augr full-sky TE N_0, at its default filter, vs plancklens 'p_te' (symmetrized).

    Looser than the <1e-3 lock-in for TT / EE / EB / TB because the two estimators weight
    the multipoles differently:

    * augr's default ``te_filter='ho02_exact'`` is the minimum-variance TE filter. The
      plancklens reference sets ``fal['te']=0``, so its weights leave out C_TE. augr's N_0
      must therefore not exceed it, and measures 0-2.35% below it in ``L_BULK_TE``.
    * ``te_filter='strict_diagonal'`` also leaves C_TE out, but is not the closer match
      (5.4%, both signs): plancklens ``p_te`` is ``g_pte + g_pet``, whose
      ``2 Cov(pte, pet)`` term augr's single-projection response does not reproduce.
    * The band stops at L=1800 because the C_TE zero-crossings near L~1850 inflate the
      relative error where the response amplitude vanishes.

    TE contributes ~1-2% to ``N_0^MV`` at space-experiment noise levels, so this
    propagates as <0.1% on N_0^MV and <1% on A_L.
    """

    def test_te_max_rel_err_in_bulk(self):
        ref = _load_reference()
        spectra = _make_spectra(ref)
        Ls = np.asarray(ref["Ls"], dtype=float)

        augr_n0 = compute_n0_te(
            jnp.asarray(Ls), spectra, jnp.asarray(ref["nl_tt"]), jnp.asarray(ref["nl_ee"]),
            fullsky=True,
        )
        err_bulk = _max_rel_err_in_window(augr_n0, ref["n0_te"], Ls, *L_BULK_TE)
        assert err_bulk <= TOL_FULLSKY_TE_BULK, (
            f"full-sky N_0^TE: bulk-L max-rel-err = "
            f"{err_bulk:.4e} > {TOL_FULLSKY_TE_BULK:.4e}"
        )
        bulk = (Ls >= L_BULK_TE[0]) & (Ls <= L_BULK_TE[1])
        excess = np.max((np.asarray(augr_n0) / np.asarray(ref["n0_te"]) - 1.0)[bulk])
        assert excess < 1e-3, f"minimum-variance N_0^TE exceeds plancklens by {excess:.2e}"


@pytest.mark.slow
class TestN0TBAgainstPlancklens:
    """Augr full-sky TB N_0 must match plancklens 'p_tb' (symmetrized)."""

    def test_tb_max_rel_err_in_bulk(self):
        ref = _load_reference()
        spectra = _make_spectra(ref)
        Ls = jnp.asarray(ref["Ls"], dtype=float)
        nl_tt = jnp.asarray(ref["nl_tt"])
        nl_bb = jnp.asarray(ref["nl_bb"])

        augr_n0 = compute_n0_tb(Ls, spectra, nl_tt, nl_bb, fullsky=True)
        ref_n0 = ref["n0_tb"]
        Ls_np = np.asarray(Ls)

        err_bulk = _max_rel_err_in_window(augr_n0, ref_n0, Ls_np, *L_BULK)
        assert err_bulk <= TOL_FULLSKY_TT_BULK, (
            f"full-sky N_0^TB: bulk-L max-rel-err = "
            f"{err_bulk:.4e} > {TOL_FULLSKY_TT_BULK:.4e}"
        )


# -----------------------------------------------------------------------
# Differentiable full-sky backend (issue #45 Stage 3)
# -----------------------------------------------------------------------

class TestFullSkyJaxBackend:
    """Pure-jnp full-sky drivers reproduce the numpy full-sky path and are
    jax.grad-traceable. Slow: the numpy reference runs the Wigner drivers."""

    @pytest.mark.slow
    def test_drivers_match_numpy(self, spectra, noise):
        from augr.delensing import (
            _compute_n0_eb_fullsky,
            _compute_n0_ee_fullsky,
            _compute_n0_tb_fullsky,
            _compute_n0_te_fullsky,
            _compute_n0_tt_fullsky,
            _lensing_kernel_fullsky,
        )
        from augr.delensing_fullsky_jax import (
            compute_n0_eb_fullsky_jax,
            compute_n0_ee_fullsky_jax,
            compute_n0_tb_fullsky_jax,
            compute_n0_te_fullsky_jax,
            compute_n0_tt_fullsky_jax,
            lensing_kernel_fullsky_jax,
        )
        nt, ne, nb = noise["tt"], noise["ee"], noise["bb"]
        Ls = jnp.arange(2, 151, dtype=float)
        lmin, lmax = 2, 250

        def rel(a, b):
            a, b = np.asarray(a), np.asarray(b)
            fin = np.isfinite(a) & np.isfinite(b)
            return np.max(np.abs(a[fin] - b[fin]) / (np.abs(b[fin]) + 1e-300))

        assert rel(compute_n0_eb_fullsky_jax(Ls, spectra, ne, nb, lmin, lmax),
                   _compute_n0_eb_fullsky(Ls, spectra, ne, nb, lmin, lmax)) < 1e-6
        assert rel(compute_n0_tb_fullsky_jax(Ls, spectra, nt, nb, lmin, lmax),
                   _compute_n0_tb_fullsky(Ls, spectra, nt, nb, lmin, lmax)) < 1e-6
        assert rel(compute_n0_tt_fullsky_jax(Ls, spectra, nt, lmin, lmax),
                   _compute_n0_tt_fullsky(Ls, spectra, nt, lmin, lmax)) < 1e-6
        assert rel(compute_n0_ee_fullsky_jax(Ls, spectra, ne, lmin, lmax),
                   _compute_n0_ee_fullsky(Ls, spectra, ne, lmin, lmax)) < 1e-6
        assert rel(compute_n0_te_fullsky_jax(Ls, spectra, nt, ne, lmin, lmax),
                   _compute_n0_te_fullsky(Ls, spectra, nt, ne, lmin, lmax)) < 1e-5
        ls = jnp.arange(2, 101, dtype=float)
        assert rel(lensing_kernel_fullsky_jax(ls, Ls, spectra, lmin, lmax),
                   _lensing_kernel_fullsky(ls, Ls, spectra, lmin, lmax)) < 1e-6

    @pytest.mark.slow
    def test_iterate_fullsky_jax_matches_numpy(self, spectra, noise):
        kw = dict(ls=jnp.arange(2, 151, dtype=float), L_max=200,
                  l_max_qe=200, n_iter=2, fullsky=True)
        rn = iterate_delensing(spectra, noise["tt"], noise["ee"], noise["bb"],
                               backend="numpy", **kw)
        rj = iterate_delensing(spectra, noise["tt"], noise["ee"], noise["bb"],
                               backend="jax", **kw)
        np.testing.assert_allclose(np.asarray(rj.cl_bb_res),
                                   np.asarray(rn.cl_bb_res), rtol=1e-6, atol=1e-30)
        np.testing.assert_allclose(rj.A_lens_eff, rn.A_lens_eff, rtol=1e-6)

    @pytest.mark.slow
    def test_fullsky_jax_grad_finite(self, spectra, noise):
        from augr.delensing import _delens_core
        nt, ne = noise["tt"], noise["ee"]
        ls = jnp.arange(2, 151, dtype=float)
        Ls = jnp.arange(2, 201, dtype=float)

        def f(nl_bb):
            cl, _n0, _a, _h = _delens_core(
                spectra, nt, ne, nl_bb, ls, Ls, n_iter=2, l_min_qe=2,
                l_max_qe=200, n_phi=128, fullsky=True, backend="jax")
            return jnp.sum(cl)

        g = jax.grad(f)(noise["bb"])
        assert jnp.all(jnp.isfinite(g))
        assert float(jnp.linalg.norm(g)) > 0


# -----------------------------------------------------------------------
# Gradient checkpointing of the QE scans (remat)
# -----------------------------------------------------------------------

#: Small enough to stay inside the fast gate's --timeout=180.
# Flat-sky explicitly: these tests measure the l1-scan tape's L^2 growth and
# its remat cure; the full-sky path's remat'd per-L map has its own gates.
_REMAT_KW = dict(ls=jnp.arange(2, 30, dtype=float), n_phi=32, n_iter=2, fullsky=False)


def _grad_temp_bytes(spectra, nl, l_max_qe, remat):
    """XLA's own temp-buffer size for a jitted grad through the QE solve."""
    def f(n):
        return jnp.sum(delens_residual_bb(
            spectra, n / 2.0, n, n, L_max=l_max_qe, l_max_qe=l_max_qe,
            remat=remat, **_REMAT_KW))
    return (jax.jit(jax.grad(f)).lower(nl).compile()
            .memory_analysis().temp_size_in_bytes)


class TestRematMemory:
    """``remat=True`` is what stands between the design gradient and an OOM.

    ``optimize._delens_from_combined_bb`` ties ``L_max`` to ``l_max_qe``, so the
    reverse-mode tape over the five N_0 scans grows as ``l_max_qe**2 * n_phi`` --
    measured 91.5 GB peak RSS at ``l_max_qe=1000`` against a 124 GB node.

    Gated on ``memory_analysis().temp_size_in_bytes`` (XLA buffer assignment,
    deterministic for a given HLO), not sampled RSS, which depends on the allocator
    and the machine and is meaningless under a parallel gate. NOT
    ``peak_memory_in_bytes``: it read 0.00 MB on a case whose temp was 655 MB.
    Ratios, not absolute byte counts -- absolutes are not portable across XLA
    versions or backends.
    """

    def test_remat_collapses_the_tape(self, spectra, noise):
        """Measured 200.7x at l_max_qe=200 (560.6 MB -> 2.79 MB). Gate at 20x,
        leaving an order of magnitude of margin."""
        plain = _grad_temp_bytes(spectra, noise["bb"], 200, False)
        remat = _grad_temp_bytes(spectra, noise["bb"], 200, True)
        assert remat < plain / 20.0, f"{plain / remat:.1f}x, expected >20x"

    def test_remat_makes_memory_subquadratic_in_l_max_qe(self, spectra, noise):
        """The whole point. Plain fits L^1.994 (measured 560.6 -> 2233.5 MB
        over 200 -> 400); remat fits L^0.62 (2.79 -> 4.30 MB). Doubling
        l_max_qe must at most double the remat tape."""
        lo = _grad_temp_bytes(spectra, noise["bb"], 200, True)
        hi = _grad_temp_bytes(spectra, noise["bb"], 400, True)
        assert hi / lo < 2.5, f"remat tape grew {hi / lo:.2f}x for a 2x in L"

        plain_lo = _grad_temp_bytes(spectra, noise["bb"], 200, False)
        plain_hi = _grad_temp_bytes(spectra, noise["bb"], 400, False)
        # Sanity: the thing we are fixing really is ~quadratic here, so a
        # future refactor that removes the quadratic growth for some other
        # reason does not leave this test silently vacuous.
        assert plain_hi / plain_lo > 3.0


class TestRematIsNumericallyTransparent:
    """``jax.checkpoint`` rewrites the reverse-mode tape, not the forward jaxpr.

    So values must be bit-identical and gradients must agree to a couple of ulp
    (measured 3.4e-16 relative; the residual difference is XLA re-fusing the
    recomputed forward). If any of these move, the premise is wrong and the
    memory win is not free.
    """

    _KW: ClassVar[dict] = dict(l_min=2, l_max=200, n_phi=32)

    def test_delens_residual_bb_value_bit_identical(self, spectra, noise):
        a = delens_residual_bb(spectra, noise["tt"], noise["ee"], noise["bb"],
                               L_max=200, l_max_qe=200, remat=True, **_REMAT_KW)
        b = delens_residual_bb(spectra, noise["tt"], noise["ee"], noise["bb"],
                               L_max=200, l_max_qe=200, remat=False, **_REMAT_KW)
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    def test_iterate_delensing_value_bit_identical(self, spectra, noise):
        """The other public wrapper -- both must honour the flag, or the
        bit-exact ``test_matches_iterate`` would pass for the wrong reason."""
        a = iterate_delensing(spectra, noise["tt"], noise["ee"], noise["bb"],
                              L_max=200, l_max_qe=200, remat=True, **_REMAT_KW)
        b = iterate_delensing(spectra, noise["tt"], noise["ee"], noise["bb"],
                              L_max=200, l_max_qe=200, remat=False, **_REMAT_KW)
        np.testing.assert_array_equal(np.asarray(a.cl_bb_res),
                                      np.asarray(b.cl_bb_res))

    def test_grad_agrees_to_a_few_ulp(self, spectra, noise):
        """Measured max relative difference 3.4e-16. 1e-13 leaves ~300x."""
        def scalar(n, remat):
            return jnp.sum(delens_residual_bb(
                spectra, n / 2.0, n, n, L_max=200, l_max_qe=200,
                remat=remat, **_REMAT_KW))
        g1 = np.asarray(jax.grad(scalar)(noise["bb"], True))
        g0 = np.asarray(jax.grad(scalar)(noise["bb"], False))
        assert np.all(np.isfinite(g1))
        np.testing.assert_allclose(g1, g0, rtol=1e-13, atol=0.0)

    def test_n0_estimators_bit_identical(self, spectra, noise):
        Ls = jnp.arange(2, 40, dtype=float)
        pairs = [
            (compute_n0_tt, (Ls, spectra, noise["tt"])),
            (compute_n0_ee, (Ls, spectra, noise["ee"])),
            (compute_n0_eb, (Ls, spectra, noise["ee"], noise["bb"])),
            (compute_n0_tb, (Ls, spectra, noise["tt"], noise["bb"])),
            (compute_n0_te, (Ls, spectra, noise["tt"], noise["ee"])),
        ]
        for fn, args in pairs:
            a = fn(*args, remat=True, **self._KW)
            b = fn(*args, remat=False, **self._KW)
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    def test_mv_and_kernel_bit_identical(self, spectra, noise):
        """The kernel scan is only linear in l_max_qe, but it is remat'd too --
        the linear term reaches GB scale at the l_max_qe the saturation wants."""
        Ls = jnp.arange(2, 40, dtype=float)
        ls = jnp.arange(2, 30, dtype=float)
        mv_a = compute_n0_mv(Ls, spectra, noise["tt"], noise["ee"], noise["bb"],
                             remat=True, **self._KW)
        mv_b = compute_n0_mv(Ls, spectra, noise["tt"], noise["ee"], noise["bb"],
                             remat=False, **self._KW)
        np.testing.assert_array_equal(np.asarray(mv_a), np.asarray(mv_b))

        k_a = lensing_kernel(ls, Ls, spectra, remat=True, **self._KW)
        k_b = lensing_kernel(ls, Ls, spectra, remat=False, **self._KW)
        np.testing.assert_array_equal(np.asarray(k_a), np.asarray(k_b))

        r_a = residual_cl_bb(ls, Ls, spectra, mv_a, nl_ee=noise["ee"],
                             remat=True, **self._KW)
        r_b = residual_cl_bb(ls, Ls, spectra, mv_b, nl_ee=noise["ee"],
                             remat=False, **self._KW)
        np.testing.assert_array_equal(np.asarray(r_a), np.asarray(r_b))


# -----------------------------------------------------------------------
# Full-sky N_0 L-sample grid (issue #48 follow-up: sparse-L sampling knob)
# -----------------------------------------------------------------------

class TestFullSkyLSamples:
    """``_fullsky_L_samples`` -- the exact (None) grid and the sampled grid."""

    def test_none_is_the_dense_union_grid(self):
        """``n_L_sample=None`` reproduces the pre-#48 grid: every requested L is in it."""
        from augr.delensing import _fullsky_L_samples
        Ls = np.arange(2, 1501)
        grid = _fullsky_L_samples(Ls)
        assert grid.shape == Ls.shape and np.array_equal(grid, Ls)
        # sparse request: internal log grid fills in, requested points kept
        Ls = np.array([2, 7, 50, 400, 1500])
        grid = _fullsky_L_samples(Ls, None)
        assert set(Ls).issubset(set(grid.tolist()))
        assert len(grid) >= 50 and grid[0] == 2 and grid[-1] == 1500
        assert np.all(np.diff(grid) > 0)

    @pytest.mark.parametrize("n", [25, 75, 200])
    def test_sampled_grid_shape(self, n):
        """Every L < 20, plus n log-spaced samples, plus both ends; requested Ls not unioned."""
        from augr.delensing import _fullsky_L_samples
        Ls = np.arange(2, 1501)
        grid = _fullsky_L_samples(Ls, n)
        assert grid[0] == 2 and grid[-1] == 1500
        assert np.all(np.diff(grid) > 0)
        assert np.array_equal(grid[grid < 20], np.arange(2, 20))
        # n log-spaced points from 20 to 1500, minus collisions after rounding
        # (dense at the low end: n=200 loses 12 of them)
        assert 18 + n // 2 <= len(grid) <= 18 + n
        assert len(grid) < len(Ls) // 5

    def test_sampled_grid_rejects_degenerate_n(self):
        from augr.delensing import _fullsky_L_samples
        with pytest.raises(ValueError):
            _fullsky_L_samples(np.arange(2, 100), 1)
        with pytest.raises(ValueError):
            _fullsky_L_samples(np.arange(2, 100), "dense")

    def test_auto_default_resolves_to_default_n_L_sample(self):
        """``"auto"`` = ``default_n_L_sample(L_max)``; the rule is 25/e-fold above a floor of 100.

        Values pinned from the convergence study (see the docstring): 100 at
        L_max=1000, 108 at 1500, 125 at 3000, 132 at 4000.
        """
        from augr.delensing import AUTO_N_L_SAMPLE, _fullsky_L_samples, default_n_L_sample
        assert [default_n_L_sample(L) for L in (300, 1000, 1500, 3000, 4000)] == [100, 100, 108, 125, 132]
        Ls = np.arange(2, 1501)
        np.testing.assert_array_equal(_fullsky_L_samples(Ls, AUTO_N_L_SAMPLE),
                                      _fullsky_L_samples(Ls, default_n_L_sample(1500)))
        assert len(_fullsky_L_samples(Ls, "auto")) == 125  # 18 + 108 - 1 rounding collision

    def test_sampled_n0_matches_dense_small_lmax(self):
        """Sampled-grid N_0^MV (jax) vs the dense grid at l_max=250.

        Interp error of ``N_0^{-1}`` in log-L; measured at n=50 on this
        configuration: 1.95e-3 max (at L=32), 5.8e-4 median over L=2..150
        (n=25: 5.3e-3 / 2.6e-3; n=100: 6.8e-4 / 0). Gate 5e-3 max.
        The production default is set by the convergence study in
        ``scripts/n0_validation/l_sampling_convergence.py``, not by this test.
        """
        from augr.delensing import compute_n0_mv, load_lensing_spectra
        spectra = load_lensing_spectra()
        n = len(spectra.cl_ee_len)
        nt, ne, nb = (jnp.full(n, 1e-6), jnp.full(n, 2e-6), jnp.full(n, 2e-6))
        Ls = jnp.arange(2, 151, dtype=float)
        dense = np.asarray(compute_n0_mv(Ls, spectra, nt, ne, nb, 2, 250,
                                         fullsky=True, backend="jax"))
        sampled = np.asarray(compute_n0_mv(Ls, spectra, nt, ne, nb, 2, 250,
                                           fullsky=True, backend="jax",
                                           n_L_sample=50))
        rel = np.abs(sampled / dense - 1.0)
        assert np.all(np.isfinite(rel))
        assert rel.max() < 5e-3, rel.max()
        # below L=20 the sampled grid is dense: exact by construction
        np.testing.assert_allclose(sampled[:18], dense[:18], rtol=1e-12)


class TestMapBatching:
    """``_map``'s ``l_batch`` knob: exact on elementwise bodies, and demonstrably live.

    Exactness is asserted rather than measured here because these toy bodies are
    elementwise in the mapped axis -- ``vmap`` cannot reassociate anything. The
    real estimators do carry a trailing reduction, and their agreement is gated
    on a measured tolerance in ``TestFullSkyBatchAgreement``.
    """

    @staticmethod
    def _bodies():
        """(name, body, per-element output shape) -- scalar, vector, matrix."""
        return [
            ("scalar", lambda x: jnp.sin(x) * x + 1.0, ()),
            ("vector", lambda x: x * jnp.arange(4.0) + jnp.cos(x), (4,)),
            ("matrix", lambda x: jnp.arange(6.0).reshape(2, 3) * x, (2, 3)),
        ]

    @pytest.mark.parametrize("remat", [False, True])
    def test_batched_equals_unbatched(self, remat):
        """Every (n, l_batch) reproduces the sequential map bit-for-bit.

        n and l_batch are looped rather than parametrized: 5 x 5 x 2 ids for one
        elementwise identity is noise in a 1200-test suite.
        """
        from augr.delensing_fullsky_jax import _map
        for n in (1, 5, 7, 16, 17):
            xs = jnp.arange(2.0, 2.0 + n)
            for name, body, shape in self._bodies():
                ref = _map(body, xs, remat=remat)
                for l_batch in (1, 2, 4, 16, 32):
                    out = _map(body, xs, remat=remat, l_batch=l_batch)
                    tag = f"{name} n={n} B={l_batch}"
                    assert out.shape == (n, *shape), tag
                    np.testing.assert_array_equal(np.asarray(out), np.asarray(ref),
                                                  err_msg=tag)

    def test_remat_is_transparent_to_batching(self):
        """remat changes the tape, never the value -- at l_batch > 1 too."""
        from augr.delensing_fullsky_jax import _map
        xs = jnp.arange(2.0, 13.0)
        body = self._bodies()[0][1]
        for l_batch in (1, 4):
            a = _map(body, xs, remat=False, l_batch=l_batch)
            b = _map(body, xs, remat=True, l_batch=l_batch)
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    def test_gradient_matches_unbatched(self):
        """Reverse mode through the batched map agrees with the sequential one."""
        from augr.delensing_fullsky_jax import _map
        xs = jnp.arange(2.0, 13.0)

        def total(scale, l_batch):
            out = _map(lambda x: jnp.sin(x * scale) ** 2, xs,
                       remat=True, l_batch=l_batch)
            return jnp.sum(out)

        g1 = jax.grad(lambda s: total(s, 1))(0.7)
        g4 = jax.grad(lambda s: total(s, 4))(0.7)
        np.testing.assert_allclose(float(g4), float(g1), rtol=1e-13, atol=0.0)

    @pytest.mark.parametrize("bad", [0, -1, 1.0, True, "4", None])
    def test_rejects_bad_l_batch(self, bad):
        from augr.delensing_fullsky_jax import _map
        with pytest.raises(ValueError):
            _map(lambda x: x, jnp.arange(4.0), remat=False, l_batch=bad)

    @staticmethod
    def _scan_lengths(jaxpr):
        """Lengths of every ``scan`` eqn in a jaxpr, innermost calls included."""
        lengths = []

        def walk(jx):
            for eqn in jx.eqns:
                if eqn.primitive.name == "scan":
                    lengths.append(eqn.params["length"])
                for v in eqn.params.values():
                    for sub in (v if isinstance(v, (list, tuple)) else (v,)):
                        inner = getattr(sub, "jaxpr", None)
                        if inner is not None:
                            walk(getattr(inner, "jaxpr", inner))

        walk(jaxpr.jaxpr)
        return lengths

    @pytest.mark.parametrize("l_batch,expected", [(1, 17), (2, 9), (4, 5), (16, 2)])
    def test_knob_is_live_in_the_jaxpr(self, l_batch, expected):
        """The sequential axis actually shortens: scan length == ceil(n_pad / l_batch).

        A dead knob and a converged answer look identical, so the trace is
        checked directly rather than inferred from the values agreeing.
        """
        from augr.delensing_fullsky_jax import _map
        xs = jnp.arange(2.0, 19.0)          # n = 17
        jaxpr = jax.make_jaxpr(
            lambda x: _map(lambda v: jnp.sin(v) * v, x, remat=False, l_batch=l_batch)
        )(xs)
        assert expected in self._scan_lengths(jaxpr), (
            f"l_batch={l_batch}: scan lengths {self._scan_lengths(jaxpr)}")

    def test_remat_appears_inside_the_batched_scan(self):
        """``remat=True`` still checkpoints when the step is a vmapped batch."""
        from augr.delensing_fullsky_jax import _map
        xs = jnp.arange(2.0, 19.0)
        txt = str(jax.make_jaxpr(
            lambda x: _map(lambda v: jnp.sin(v) * v, x, remat=True, l_batch=4)
        )(xs))
        assert "remat" in txt or "checkpoint" in txt, txt[:400]

    def test_single_device_single_batch_is_the_old_jaxpr(self):
        """The (l_batch=1, one device) path is the pre-batching trace, unchanged."""
        from augr.delensing_fullsky_jax import _map
        xs = jnp.arange(2.0, 19.0)
        body = self._bodies()[0][1]
        from jax import lax
        new = str(jax.make_jaxpr(lambda x: _map(body, x, remat=True))(xs))
        old = str(jax.make_jaxpr(
            lambda x: lax.map(jax.checkpoint(body, prevent_cse=False), x))(xs))
        assert new == old

    def test_pad_rows_repeats_the_largest_L(self):
        from augr.delensing_fullsky_jax import _pad_rows
        xs = jnp.arange(2.0, 7.0)                      # n = 5
        assert _pad_rows(xs, 1).shape == (5,)
        assert np.asarray(_pad_rows(xs, 5)).tolist() == [2, 3, 4, 5, 6]
        padded = np.asarray(_pad_rows(xs, 4))
        assert padded.tolist() == [2, 3, 4, 5, 6, 6, 6, 6]

    def test_shard_devices_defaults_to_one_here(self, monkeypatch):
        """Single-device session: no sharding, and the opt-out is honoured."""
        from augr.delensing_fullsky_jax import _NO_SHARD_ENV, _shard_devices
        monkeypatch.delenv(_NO_SHARD_ENV, raising=False)
        assert _shard_devices() == jax.device_count()
        monkeypatch.setenv(_NO_SHARD_ENV, "1")
        assert _shard_devices() == 1
        monkeypatch.setenv(_NO_SHARD_ENV, "0")
        assert _shard_devices() == jax.device_count()


class TestFullSkyBatchAgreement:
    """``l_batch`` on the real estimators: values exact, gradients to a measured gate.

    Unlike the toy bodies in :class:`TestMapBatching`, these bodies end in a
    matvec and a sum, so ``vmap`` is *entitled* to reassociate. Measured on
    {tt,ee,te,eb,tb,mv,kernel,residual} x B in {2,4,16} x l_max in {150,250}
    x noise scaled 1x and 100x (scratch script, 2026-09-06): every value is
    bit-identical (XLA maps the row reduction rather than fusing across the
    batch) and the worst gradient departure is 3.9e-15 relative, in the
    cotangent accumulation over L. Values are therefore asserted equal --
    an XLA upgrade could legitimately break that, and the fix is to widen
    this to the gradient's gate, not to widen it silently -- and the
    gradient is gated at 4e-13, 100x the worst measurement.
    """

    L_MAX: ClassVar[int] = 150
    N_L_SAMPLE: ClassVar[int] = 50
    GRAD_RTOL: ClassVar[float] = 4e-13

    @pytest.mark.parametrize("l_batch", [4, 16])
    def test_estimators_and_kernel_are_exact(self, spectra, noise, l_batch):
        import augr.delensing_fullsky_jax as dj
        nt, ne, nb = noise["tt"], noise["ee"], noise["bb"]
        Ls = jnp.arange(2, 101, dtype=float)
        ls = jnp.arange(2, 61, dtype=float)
        lmin, lmax = 2, self.L_MAX
        kw = dict(n_L_sample=self.N_L_SAMPLE, remat=True)

        cases = {
            "tt": lambda B: dj.compute_n0_tt_fullsky_jax(Ls, spectra, nt, lmin, lmax, l_batch=B, **kw),
            "ee": lambda B: dj.compute_n0_ee_fullsky_jax(Ls, spectra, ne, lmin, lmax, l_batch=B, **kw),
            "te": lambda B: dj.compute_n0_te_fullsky_jax(Ls, spectra, nt, ne, lmin, lmax, l_batch=B, **kw),
            "eb": lambda B: dj.compute_n0_eb_fullsky_jax(Ls, spectra, ne, nb, lmin, lmax, l_batch=B, **kw),
            "tb": lambda B: dj.compute_n0_tb_fullsky_jax(Ls, spectra, nt, nb, lmin, lmax, l_batch=B, **kw),
            "mv": lambda B: dj.compute_n0_mv_fullsky_jax(Ls, spectra, nt, ne, nb, lmin, lmax, l_batch=B, **kw),
            "kernel": lambda B: dj.lensing_kernel_fullsky_jax(ls, Ls, spectra, lmin, lmax,
                                                             l_batch=B, remat=True),
        }
        for name, fn in cases.items():
            ref, out = np.asarray(fn(1)), np.asarray(fn(l_batch))
            assert np.all(np.isfinite(ref)), name
            np.testing.assert_array_equal(out, ref, err_msg=name)

    @pytest.mark.parametrize("l_batch", [4, 16])
    def test_residual_gradient_matches_unbatched(self, spectra, noise, l_batch):
        """d/d nl_bb of the residual BB sum -- the production reverse-mode shape."""
        import augr.delensing_fullsky_jax as dj
        nt, ne = noise["tt"], noise["ee"]
        Ls = jnp.arange(2, 101, dtype=float)
        ls = jnp.arange(2, 61, dtype=float)
        lmin, lmax = 2, self.L_MAX

        def total(nl_bb, B):
            n0 = dj.compute_n0_mv_fullsky_jax(Ls, spectra, nt, ne, nl_bb, lmin, lmax,
                                              n_L_sample=self.N_L_SAMPLE, l_batch=B,
                                              remat=True)
            res = dj.residual_cl_bb_fullsky_jax(ls, Ls, spectra, n0, lmin, lmax,
                                                nl_ee=ne, l_batch=B, remat=True)
            return jnp.sum(res)

        g1 = np.asarray(jax.grad(lambda x: total(x, 1))(noise["bb"]))
        gB = np.asarray(jax.grad(lambda x: total(x, l_batch))(noise["bb"]))
        assert np.all(np.isfinite(g1)) and np.any(g1 != 0.0)
        np.testing.assert_allclose(gB, g1, rtol=self.GRAD_RTOL, atol=0.0)

    def test_l_batch_reaches_every_kernel_call_in_the_residual(self, spectra, noise):
        """``residual_cl_bb_fullsky_jax`` forwards l_batch to its kernel call(s).

        The residual needs only the W_EE-weighted kernel; a knob not threaded
        to it would leave the expensive sweep sequential and still return the
        right answer.
        """
        from unittest import mock

        import augr.delensing_fullsky_jax as dj
        Ls = jnp.arange(2, 41, dtype=float)
        ls = jnp.arange(2, 31, dtype=float)
        n0 = jnp.full(Ls.shape, 1e-8)
        seen = []
        real = dj.lensing_kernel_fullsky_jax
        with mock.patch.object(dj, "lensing_kernel_fullsky_jax",
                               side_effect=lambda *a, **k: (seen.append(k.get("l_batch")),
                                                            real(*a, **k))[1]):
            dj.residual_cl_bb_fullsky_jax(ls, Ls, spectra, n0, 2, 60,
                                          nl_ee=noise["ee"], l_batch=4, remat=True)
        assert seen and all(b == 4 for b in seen), seen


class TestFullSkyDeviceSharding:
    """``_map`` splits the L grid over several CPU devices, in a child process.

    ``JAX_NUM_CPU_DEVICES`` is read once at backend init and refused after, so
    a multi-device trace cannot be produced in this process -- every arm runs
    in a child.

    The gradient is the arm that matters. The bodies consume ell-length vectors
    that are functions of the caller's noise spectra, and under an outer
    ``grad`` those arrive as tracers whose avals carry the mesh sharding; JAX
    forbids closing such a value over inside a later ``shard_map`` body, which
    is why ``_map`` hoists them through ``consts``. The delensing *iteration* is
    where that bites -- iteration 2 consumes iteration 1's residual -- and a
    single estimator call would pass either way. Sharded gradient compilation
    costs ~27 s at any shape (measured), so the iteration comparison is slow-
    tier and the fast tier keeps a forward-only smoke.
    """

    CHILD: ClassVar[str] = r'''
import os, sys
import numpy as np, jax, jax.numpy as jnp
n_dev = int(os.environ["JAX_NUM_CPU_DEVICES"])
assert jax.device_count() == n_dev, (jax.device_count(), n_dev)
import augr.delensing_fullsky_jax as dj
from augr.delensing import _delens_core, load_lensing_spectra
expect = 1 if os.environ.get("AUGR_DELENS_NO_SHARD") else n_dev
assert dj._shard_devices() == expect, (dj._shard_devices(), expect)
want_grad = os.environ["AUGR_TEST_GRAD"] == "1"

spectra = load_lensing_spectra()
n = len(spectra.cl_ee_len)
nt, ne = jnp.full(n, 1e-6), jnp.full(n, 2e-6)
ls = jnp.arange(2, 13, dtype=float)
Ls = jnp.arange(2, 25, dtype=float)

def f(nl_bb):
    cl, _n0, _a, _h = _delens_core(
        spectra, nt, ne, nl_bb, ls, Ls, n_iter=2, l_min_qe=2, l_max_qe=40,
        n_phi=32, fullsky=True, backend="jax", n_L_sample=6)
    return jnp.sum(cl)

nb = jnp.full(n, 2e-6)
txt = str(jax.make_jaxpr(f)(nb))
val = np.asarray(f(nb))
grad = np.asarray(jax.grad(f)(nb)) if want_grad else np.zeros(1)
np.savez(sys.argv[1], val=val, grad=grad,
         sharded=np.array(int("shard_map" in txt)))
'''

    @staticmethod
    def _reference():
        """This process's single-device value and gradient for the same solve."""
        from augr.delensing import _delens_core, load_lensing_spectra
        spectra = load_lensing_spectra()
        n = len(spectra.cl_ee_len)
        nt, ne = jnp.full(n, 1e-6), jnp.full(n, 2e-6)
        nb = jnp.full(n, 2e-6)
        ls = jnp.arange(2, 13, dtype=float)
        Ls = jnp.arange(2, 25, dtype=float)

        def f(nl_bb):
            cl, _n0, _a, _h = _delens_core(
                spectra, nt, ne, nl_bb, ls, Ls, n_iter=2, l_min_qe=2, l_max_qe=40,
                n_phi=32, fullsky=True, backend="jax", n_L_sample=6)
            return jnp.sum(cl)

        return f, nb

    def _child(self, tmp_path, tag, *, grad, opt_out=False, devices=2):
        import subprocess
        import sys

        script = tmp_path / "child.py"
        script.write_text(self.CHILD)
        npz = tmp_path / f"{tag}.npz"
        env = {k: v for k, v in os.environ.items() if k != "AUGR_DELENS_NO_SHARD"}
        env.update(JAX_NUM_CPU_DEVICES=str(devices),
                   AUGR_TEST_GRAD="1" if grad else "0")
        if opt_out:
            env["AUGR_DELENS_NO_SHARD"] = "1"
        proc = subprocess.run([sys.executable, str(script), str(npz)],
                              capture_output=True, text=True, timeout=600, env=env)
        assert proc.returncode == 0, proc.stderr[-3000:]
        return np.load(npz)

    def test_sharded_forward_matches_and_is_actually_sharded(self, tmp_path):
        """Fast smoke: 2 devices, forward only -- the value and a live shard_map."""
        f, nb = self._reference()
        out = self._child(tmp_path, "fwd", grad=False)
        assert out["sharded"] == 1, "shard_map missing from the sharded jaxpr"
        np.testing.assert_allclose(out["val"], np.asarray(f(nb)),
                                   rtol=4e-13, atol=0.0)

    @pytest.mark.slow
    def test_sharded_gradient_matches_and_opt_out_is_exact(self, tmp_path):
        """The reverse-mode arm, plus AUGR_DELENS_NO_SHARD as the single-device path.

        Two child processes; the sharded gradient's compile dominates (~27 s).
        """
        f, nb = self._reference()
        ref_val = np.asarray(f(nb))
        ref_grad = np.asarray(jax.grad(f)(nb))
        assert np.all(np.isfinite(ref_grad)) and np.any(ref_grad != 0.0)

        sharded = self._child(tmp_path, "sharded", grad=True)
        optout = self._child(tmp_path, "optout", grad=True, opt_out=True)

        assert sharded["sharded"] == 1
        assert optout["sharded"] == 0, "opt-out still produced a shard_map"
        # opt-out is literally the single-device path: exact.
        np.testing.assert_array_equal(optout["val"], ref_val)
        np.testing.assert_array_equal(optout["grad"], ref_grad)
        # sharded: the L axis is split, so reductions assemble in a different
        # order; measured 0 on this shape, gated at the l_batch tolerance.
        np.testing.assert_allclose(sharded["val"], ref_val, rtol=4e-13, atol=0.0)
        np.testing.assert_allclose(sharded["grad"], ref_grad, rtol=4e-13, atol=0.0)
