"""Tests for optimize.py: the differentiable sigma(r) for instrument optimization."""

import dataclasses
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from augr.config import FIDUCIAL_BK15, cleaned_map_instrument, simple_probe
from augr.covariance import (
    bandpower_covariance_blocks,
    bandpower_covariance_blocks_from_noise,
)
from augr.delensing import load_lensing_spectra
from augr.fisher import FisherForecast
from augr.foregrounds import GaussianForegroundModel, NullForegroundModel
from augr.instrument import (
    noise_nl,
    noise_nl_continuous,
    white_noise_power,
    white_noise_power_continuous,
)
from augr.optimize import (
    DelensCoupling,
    _combined_white_nl_bb,
    _delens_from_combined_bb,
    make_optimization_context,
    sigma_r_from_channels,
    sigma_r_from_design,
    sigma_r_from_external_cov,
)
from augr.signal import SignalModel, flatten_params
from augr.spectra import CMBSpectra
from augr.telescope import count_pixels, count_pixels_continuous

# Measured on the simple_probe fixture: the depth identity holds bit-for-bit.
DEPTH_IDENTITY_RTOL = 1e-12

# -----------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------

@pytest.fixture(scope="module")
def instrument():
    return simple_probe()


@pytest.fixture(scope="module")
def ctx(instrument):
    return make_optimization_context(
        instrument,
        GaussianForegroundModel(),
        CMBSpectra(),
        dict(FIDUCIAL_BK15),
        priors={"beta_dust": 0.11, "beta_sync": 0.3},
        fixed_params=["T_dust", "Delta_dust"],
        ell_min=2, ell_max=300, delta_ell=30, ell_per_bin_below=10,
    )


# -----------------------------------------------------------------------
# Functional noise consistency
# -----------------------------------------------------------------------

class TestNoiseConsistency:
    def test_white_noise_power_matches(self, instrument):
        """white_noise_power_continuous matches white_noise_power for each channel."""
        for ch in instrument.channels:
            expected = white_noise_power(
                ch, instrument.mission_duration_years, instrument.f_sky)
            got = white_noise_power_continuous(
                ch.net_per_detector, float(ch.n_detectors),
                ch.efficiency.total,
                instrument.mission_duration_years, instrument.f_sky)
            np.testing.assert_allclose(float(got), float(expected), rtol=1e-12)

    def test_noise_nl_matches(self, instrument):
        """noise_nl_continuous matches noise_nl for each channel."""
        ells = jnp.arange(2, 301, dtype=float)
        for ch in instrument.channels:
            expected = noise_nl(
                ch, ells, instrument.mission_duration_years, instrument.f_sky)
            got = noise_nl_continuous(
                ch.net_per_detector, float(ch.n_detectors),
                ch.beam_fwhm_arcmin, ch.efficiency.total,
                ells, instrument.mission_duration_years, instrument.f_sky,
                ch.knee_ell, ch.alpha_knee)
            np.testing.assert_allclose(np.array(got), np.array(expected),
                                       rtol=1e-12)


# -----------------------------------------------------------------------
# Covariance consistency
# -----------------------------------------------------------------------

class TestCovarianceConsistency:
    def test_blocks_from_noise_matches(self, instrument):
        """bandpower_covariance_blocks_from_noise matches the Instrument version."""
        fg = GaussianForegroundModel()
        cmb = CMBSpectra()
        sig = SignalModel(instrument, fg, cmb,
                          ell_min=2, ell_max=300, delta_ell=30,
                          ell_per_bin_below=10)
        params = flatten_params(dict(FIDUCIAL_BK15), sig.parameter_names)

        # Reference: from Instrument
        cov_ref = bandpower_covariance_blocks(sig, instrument, params)

        # New: from pre-computed noise arrays
        ells = sig.ells
        noise_nls = jnp.stack([
            noise_nl(ch, ells, instrument.mission_duration_years,
                     instrument.f_sky)
            for ch in instrument.channels
        ])
        cov_new = bandpower_covariance_blocks_from_noise(
            sig, noise_nls, instrument.f_sky, params)

        np.testing.assert_allclose(np.array(cov_new), np.array(cov_ref),
                                   rtol=1e-10)


# -----------------------------------------------------------------------
# count_pixels_continuous
# -----------------------------------------------------------------------

class TestCountPixelsContinuous:
    def test_matches_at_integers(self):
        """Continuous version matches discrete when result is an integer."""
        # 80 cells * packing 1.0 = exactly 80 pixels
        discrete = count_pixels(80e-4, 1e-4, 1.0)
        continuous = count_pixels_continuous(80e-4, 1e-4, 1.0)
        assert discrete == 80
        np.testing.assert_allclose(float(continuous), 80.0, rtol=1e-10)

    def test_continuous_is_smooth(self):
        """Continuous version returns non-integer values."""
        val = count_pixels_continuous(85e-4, 1e-4, 1.0)
        assert float(val) == pytest.approx(85.0, abs=0.01)

    def test_non_negative(self):
        """Returns 0 for negative area ratios."""
        val = count_pixels_continuous(-1.0, 1e-4, 1.0)
        assert float(val) == 0.0


# -----------------------------------------------------------------------
# End-to-end sigma(r) consistency
# -----------------------------------------------------------------------

class TestSigmaRConsistency:
    def test_matches_fisher_forecast(self, instrument, ctx):
        """sigma_r_from_channels matches FisherForecast.sigma('r') to 1e-6 (same Fisher primitive)."""
        ff = FisherForecast(
            ctx.signal_model, instrument, dict(FIDUCIAL_BK15),
            priors={"beta_dust": 0.11, "beta_sync": 0.3},
            fixed_params=["T_dust", "Delta_dust"],
        )
        sigma_ref = ff.sigma("r")

        sigma_opt = sigma_r_from_channels(
            ctx.n_det, ctx.net, ctx.beam, ctx.eta,
            ctx,
            mission_years=instrument.mission_duration_years,
            f_sky=instrument.f_sky,
        )

        np.testing.assert_allclose(float(sigma_opt), sigma_ref, rtol=1e-6)


class TestDepthFsky:
    """``depth_f_sky`` sets the map depth; ``f_sky`` only the Knox mode count."""

    def _sigma(self, ctx, **kw):
        return float(sigma_r_from_channels(ctx.n_det, ctx.net, ctx.beam, ctx.eta, ctx, **kw))

    def test_default_is_f_sky(self, ctx):
        a = self._sigma(ctx, mission_years=5.0, f_sky=0.6)
        b = self._sigma(ctx, mission_years=5.0, f_sky=0.6, depth_f_sky=0.6)
        assert a == b

    def test_depth_enters_only_the_noise(self, ctx):
        """Noise power ~ depth_f_sky / mission_years, so full-sky depth over 5 yr
        equals mask-tied depth over 5 * 0.6 = 3 yr at the same mode count."""
        full_depth = self._sigma(ctx, mission_years=5.0, f_sky=0.6, depth_f_sky=1.0)
        equiv = self._sigma(ctx, mission_years=3.0, f_sky=0.6)
        assert full_depth == pytest.approx(equiv, rel=DEPTH_IDENTITY_RTOL)
        # and full-sky depth is shallower than mask-tied depth
        assert full_depth > self._sigma(ctx, mission_years=5.0, f_sky=0.6)


# -----------------------------------------------------------------------
# Gradients
# -----------------------------------------------------------------------

class TestGradients:
    def test_gradient_exists(self, ctx, instrument):
        """jax.grad(sigma_r) w.r.t. n_det is finite and nonzero."""
        grad_fn = jax.grad(sigma_r_from_channels, argnums=0)
        grads = grad_fn(
            ctx.n_det, ctx.net, ctx.beam, ctx.eta,
            ctx,
            mission_years=instrument.mission_duration_years,
            f_sky=instrument.f_sky,
        )
        assert jnp.all(jnp.isfinite(grads)), f"Non-finite gradients: {grads}"
        assert jnp.any(grads != 0.0), "All gradients are zero"

    def test_gradient_sign_n_det(self, ctx, instrument):
        """More detectors should decrease sigma(r): d(sigma_r)/d(n_det) < 0."""
        grad_fn = jax.grad(sigma_r_from_channels, argnums=0)
        grads = grad_fn(
            ctx.n_det, ctx.net, ctx.beam, ctx.eta,
            ctx,
            mission_years=instrument.mission_duration_years,
            f_sky=instrument.f_sky,
        )
        assert jnp.all(grads < 0), (
            f"Expected all negative, got {np.array(grads)}")

    def test_gradient_vs_finite_differences(self, ctx, instrument):
        """The n_det gradient matches central finite differences to 2%.

        The step is 10% of n_det: gradients are ~1e-7, so a small absolute step is
        dominated by roundoff in the matrix inversion.
        """
        def loss(n_det):
            return sigma_r_from_channels(
                n_det, ctx.net, ctx.beam, ctx.eta,
                ctx,
                mission_years=instrument.mission_duration_years,
                f_sky=instrument.f_sky,
            )

        grad_analytical = jax.grad(loss)(ctx.n_det)

        grad_fd = jnp.zeros_like(ctx.n_det)
        for i in range(len(ctx.n_det)):
            h = 0.1 * float(ctx.n_det[i])
            n_det_plus = ctx.n_det.at[i].add(h)
            n_det_minus = ctx.n_det.at[i].add(-h)
            grad_fd = grad_fd.at[i].set(
                (float(loss(n_det_plus)) - float(loss(n_det_minus))) / (2 * h))

        np.testing.assert_allclose(
            np.array(grad_analytical), np.array(grad_fd), rtol=0.02,
            err_msg="Analytical gradient disagrees with finite differences")

    def test_gradient_net(self, ctx, instrument):
        """Gradient w.r.t. NET exists and is positive (higher NET = worse)."""
        grad_fn = jax.grad(sigma_r_from_channels, argnums=1)
        grads = grad_fn(
            ctx.n_det, ctx.net, ctx.beam, ctx.eta,
            ctx,
            mission_years=instrument.mission_duration_years,
            f_sky=instrument.f_sky,
        )
        assert jnp.all(jnp.isfinite(grads))
        assert jnp.all(grads > 0), (
            f"Expected all positive (higher NET = worse), got {np.array(grads)}")

    def test_gradient_beam(self, ctx, instrument):
        """Gradient w.r.t. beam FWHM exists and is finite."""
        grad_fn = jax.grad(sigma_r_from_channels, argnums=2)
        grads = grad_fn(
            ctx.n_det, ctx.net, ctx.beam, ctx.eta,
            ctx,
            mission_years=instrument.mission_duration_years,
            f_sky=instrument.f_sky,
        )
        assert jnp.all(jnp.isfinite(grads))


# -----------------------------------------------------------------------
# JIT compilation
# -----------------------------------------------------------------------

class TestJIT:
    def test_jit_compiles(self, ctx, instrument):
        """sigma_r_from_channels works under jax.jit."""
        from functools import partial

        jitted = jax.jit(
            partial(sigma_r_from_channels,
                    ctx=ctx,
                    mission_years=instrument.mission_duration_years,
                    f_sky=instrument.f_sky),
        )
        result = jitted(ctx.n_det, ctx.net, ctx.beam, ctx.eta)
        assert jnp.isfinite(result)
        assert float(result) > 0


# -----------------------------------------------------------------------
# Design-level optimization
# -----------------------------------------------------------------------

class TestDesignLevel:
    def test_sigma_r_from_design_runs(self, ctx, instrument):
        """sigma_r_from_design produces a finite result."""
        # Probe design: 3 dichroic groups
        freqs_per_group = ((30., 40.), (85., 150.), (220., 340.))
        area_fracs = jnp.array([1.0 / 3, 1.0 / 3, 1.0 / 3])

        result = sigma_r_from_design(
            aperture_m=1.5,
            f_number=2.0,
            fp_diameter_m=0.4,
            area_fractions=area_fracs,
            ctx=ctx,
            freqs_per_group=freqs_per_group,
            mission_years=instrument.mission_duration_years,
            f_sky=instrument.f_sky,
            net_override=ctx.net,  # use pre-computed NETs
            eta_total=ctx.eta,
        )
        assert jnp.isfinite(result)
        assert float(result) > 0

    def test_area_fraction_gradient(self, ctx, instrument):
        """Gradient w.r.t. area_fractions exists and is finite."""
        freqs_per_group = ((30., 40.), (85., 150.), (220., 340.))
        area_fracs = jnp.array([1.0 / 3, 1.0 / 3, 1.0 / 3])

        def loss(fracs):
            return sigma_r_from_design(
                aperture_m=1.5,
                f_number=2.0,
                fp_diameter_m=0.4,
                area_fractions=fracs,
                ctx=ctx,
                freqs_per_group=freqs_per_group,
                mission_years=instrument.mission_duration_years,
                f_sky=instrument.f_sky,
                net_override=ctx.net,
                eta_total=ctx.eta,
            )

        grads = jax.grad(loss)(area_fracs)
        assert jnp.all(jnp.isfinite(grads)), f"Non-finite gradients: {grads}"
        assert jnp.any(grads != 0.0), "All gradients are zero"


# -----------------------------------------------------------------------
# External-covariance sigma(r)
# -----------------------------------------------------------------------

class TestExternalCovSigmaR:
    """sigma_r_from_external_cov: sigma(r) from a dense external bandpower covariance."""

    @pytest.fixture(scope="class")
    def cleaned_ctx(self):
        inst = cleaned_map_instrument(f_sky=0.6)
        ctx = make_optimization_context(
            inst,
            NullForegroundModel(),
            CMBSpectra(),
            {"r": 0.0, "A_lens": 1.0},
            priors={},
            fixed_params=[],
            ell_min=2, ell_max=30, delta_ell=5, ell_per_bin_below=2,
        )
        return ctx, inst

    @staticmethod
    def _random_cov(n_data, seed=0):
        """A well-conditioned symmetric positive-definite (n_data, n_data) cov."""
        rng = np.random.default_rng(seed)
        A = rng.standard_normal((n_data, n_data))
        return jnp.asarray(A @ A.T + n_data * np.eye(n_data))

    def test_matches_fisher_forecast(self, cleaned_ctx):
        """Equals FisherForecast(external_covariance=...).sigma('r') to 1e-10; both use
        ``fisher._fisher_from_full``."""
        ctx, inst = cleaned_ctx
        n_data = len(ctx.signal_model.freq_pairs) * ctx.signal_model.n_bins
        cov = self._random_cov(n_data)

        ff = FisherForecast(
            ctx.signal_model, inst, {"r": 0.0, "A_lens": 1.0},
            priors={}, fixed_params=[], external_covariance=cov,
        )
        ff.compute()
        sigma_ref = ff.sigma("r")
        sigma_opt = float(sigma_r_from_external_cov(cov, ctx))
        np.testing.assert_allclose(sigma_opt, sigma_ref, rtol=1e-10)

    def test_gradient_finite_and_matches_fd(self, cleaned_ctx):
        """jax.grad with respect to a covariance scaling s matches central FD (1e-4) and the
        closed form (1e-6): with priors off, sigma(r)(s) = sigma0 * sqrt(s), so the
        derivative at s=1 is sigma0/2."""
        ctx, _ = cleaned_ctx
        n_data = len(ctx.signal_model.freq_pairs) * ctx.signal_model.n_bins
        cov0 = self._random_cov(n_data)

        def loss(s):
            return sigma_r_from_external_cov(s * cov0, ctx)

        sigma0 = float(loss(1.0))
        g = float(jax.grad(loss)(1.0))
        assert np.isfinite(g)

        h = 1e-4
        g_fd = (float(loss(1.0 + h)) - float(loss(1.0 - h))) / (2 * h)
        np.testing.assert_allclose(g, g_fd, rtol=1e-4)
        np.testing.assert_allclose(g, 0.5 * sigma0, rtol=1e-6)

    def test_jit(self, cleaned_ctx):
        """Runs under jax.jit."""
        from functools import partial

        ctx, _ = cleaned_ctx
        n_data = len(ctx.signal_model.freq_pairs) * ctx.signal_model.n_bins
        cov = self._random_cov(n_data)
        jitted = jax.jit(partial(sigma_r_from_external_cov, ctx=ctx))
        out = jitted(cov)
        assert jnp.isfinite(out)
        assert float(out) > 0


# -----------------------------------------------------------------------
# Self-consistent delensing in the design forward
# -----------------------------------------------------------------------

@pytest.fixture(scope="module")
def lensing():
    return load_lensing_spectra()


# Small forecast + delensing config (fast gate).
_S2_SIG_KW = dict(ell_min=2, ell_max=300, delta_ell=30, ell_per_bin_below=10)
_S2_DELENS_KW = dict(delens_l_max_qe=300, delens_n_iter=2)


class TestDelensedDesignForward:
    """Design-dependent delensing in the analytic forward."""

    def _common(self, instrument):
        return dict(
            instrument=instrument,
            foreground_model=GaussianForegroundModel(),
            cmb_spectra=CMBSpectra(),
            fiducial_params=dict(FIDUCIAL_BK15),
            fixed_params=["T_dust", "Delta_dust"],
        )

    @pytest.fixture(scope="class")
    def ctx_recompute(self, instrument, lensing):
        """One reference solve shared by the recompute-mode tests."""
        return make_optimization_context(
            **self._common(instrument), delens="recompute",
            lensing_spectra=lensing, **_S2_DELENS_KW, **_S2_SIG_KW)

    def _eval(self, ctx, instrument, n_det=None):
        return sigma_r_from_channels(
            ctx.n_det if n_det is None else n_det,
            ctx.net, ctx.beam, ctx.eta, ctx,
            mission_years=instrument.mission_duration_years,
            f_sky=instrument.f_sky,
        )

    def test_off_is_default_and_fields_none(self, instrument):
        """delens=None (default) leaves the delensing context empty."""
        ctx = make_optimization_context(**self._common(instrument), **_S2_SIG_KW)
        assert ctx.delens_mode is None
        assert ctx.delens_cl_bb_res0 is None
        assert ctx.delens_jac is None

    def test_bad_mode_raises(self, instrument, lensing):
        with pytest.raises(ValueError, match="delens must be"):
            make_optimization_context(
                **self._common(instrument), delens="nope",
                lensing_spectra=lensing, **_S2_SIG_KW)

    def test_recompute_reproduces_frozen_and_tightens(self, instrument, ctx_recompute):
        """recompute at the reference design equals the frozen-residual forecast to 1e-9,
        and delensing tightens sigma(r) relative to A_lens=1."""
        ctx_rec = ctx_recompute
        # A_lens drops from the parameter vector in delensed mode.
        assert "A_lens" not in ctx_rec.signal_model.parameter_names

        ctx_frozen = make_optimization_context(
            **self._common(instrument),
            delensed_bb=ctx_rec.delens_cl_bb_res0,
            delensed_bb_ells=ctx_rec.delens_ls, **_S2_SIG_KW)
        s_rec = float(self._eval(ctx_rec, instrument))
        s_frozen = float(self._eval(ctx_frozen, instrument))
        np.testing.assert_allclose(s_rec, s_frozen, rtol=1e-9)

        ctx_alens = make_optimization_context(
            **self._common(instrument), **_S2_SIG_KW)
        assert s_rec < float(self._eval(ctx_alens, instrument))

    def test_recompute_grad_finite_and_sign(self, instrument, ctx_recompute):
        """grad wrt n_det is finite and negative (more detectors -> lower sigma)."""
        ctx = ctx_recompute
        g = jax.grad(lambda nd: self._eval(ctx, instrument, n_det=nd))(ctx.n_det)
        assert jnp.all(jnp.isfinite(g))
        assert jnp.all(g < 0)

    def test_delens_chain_grad_matches_fd(self, instrument, lensing, ctx_recompute):
        """The design -> delensing gradient matches central FD to 1e-3.

        The scalar is sum(cl_bb_res) as a function of n_det, which leaves out the
        ill-conditioned Fisher inversion and its FD noise.
        """
        ctx = ctx_recompute
        my = instrument.mission_duration_years
        fsky = instrument.f_sky

        def f(n_det):
            nl_bb = _combined_white_nl_bb(
                n_det, ctx.net, ctx.beam, ctx.eta, ctx.delens_ells, my, fsky)
            return jnp.sum(_delens_from_combined_bb(
                lensing, nl_bb, ctx.delens_ls,
                ctx.delens_l_max_qe, ctx.delens_n_iter))

        g = jax.grad(f)(ctx.n_det)
        assert jnp.all(jnp.isfinite(g))
        ad = float(jnp.dot(g, ctx.n_det))         # directional along n_det
        # sum(cl_bb_res) is strongly curved and has a ~1e-7 roundoff floor from the
        # summed reductions, so central FD needs a step near 1e-5.
        h = 1e-5
        fd = float((f(ctx.n_det * (1 + h)) - f(ctx.n_det * (1 - h))) / (2 * h))
        np.testing.assert_allclose(fd, ad, rtol=1e-3)

    @pytest.mark.slow
    def test_depth_f_sky_reaches_the_delensing_reference(self, instrument, lensing):
        """With full-sky depth on a smaller mask, linearized equals recompute at the
        reference design (1e-9), so the linearization point is built at ``depth_f_sky``."""
        sig_kw = dict(ell_min=2, ell_max=60, delta_ell=10, ell_per_bin_below=10)
        dkw = dict(delens_l_max_qe=200, delens_n_iter=2,
                   delens_ls=jnp.arange(2, 61, dtype=float), depth_f_sky=1.0)
        ctxs = {mode: make_optimization_context(
                    **self._common(instrument), delens=mode,
                    lensing_spectra=lensing, **dkw, **sig_kw)
                for mode in ("recompute", "linearized")}
        s = {mode: float(sigma_r_from_channels(
                 c.n_det, c.net, c.beam, c.eta, c,
                 mission_years=instrument.mission_duration_years,
                 f_sky=instrument.f_sky, depth_f_sky=1.0))
             for mode, c in ctxs.items()}
        assert instrument.f_sky != 1.0
        np.testing.assert_allclose(s["linearized"], s["recompute"], rtol=1e-9)

    def test_linearized_matches_recompute_at_reference(self, instrument, lensing):
        """linearized equals recompute at the reference (nl_bb - nl_bb0 = 0) and its
        gradient is finite. The ell range is small because the jacrev precompute costs
        O(n_ls) delensing solves."""
        sig_kw = dict(ell_min=2, ell_max=30, delta_ell=10, ell_per_bin_below=10)
        dkw = dict(delens_l_max_qe=100, delens_n_iter=1,
                   delens_ls=jnp.arange(2, 31, dtype=float))
        ctx_rec = make_optimization_context(
            **self._common(instrument), delens="recompute",
            lensing_spectra=lensing, **dkw, **sig_kw)
        ctx_lin = make_optimization_context(
            **self._common(instrument), delens="linearized",
            lensing_spectra=lensing, **dkw, **sig_kw)
        s_rec = float(self._eval(ctx_rec, instrument))
        s_lin = float(self._eval(ctx_lin, instrument))
        np.testing.assert_allclose(s_lin, s_rec, rtol=1e-9)
        g = jax.grad(
            lambda nd: self._eval(ctx_lin, instrument, n_det=nd))(ctx_lin.n_det)
        assert jnp.all(jnp.isfinite(g))


# --- DelensCoupling: the design-keyed residual for the map-based forward ------


@pytest.fixture(scope="module")
def _coupling_design():
    """A 3-band reference design."""
    return dict(
        n_det=jnp.asarray((200.0, 400.0, 200.0)),
        net=jnp.asarray((60.0, 50.0, 80.0)),
        beam=jnp.asarray((40.0, 30.0, 20.0)),
        eta=jnp.asarray((0.5, 0.5, 0.5)),
        mission_years=4.0,
        f_sky=0.6,
    )


@pytest.mark.slow
def test_delens_coupling_reference_is_exact(_coupling_design):
    """residual() at the reference design reproduces cl_bb_res0 to the last bit."""
    d = _coupling_design
    c = DelensCoupling.build(
        lensing_spectra=load_lensing_spectra(), l_max_qe=500, n_iter=2,
        ls=jnp.arange(2, 30, dtype=float), **d,
    )
    got = c.residual(d["n_det"], d["net"], d["beam"], d["eta"],
                     d["mission_years"], d["f_sky"])
    np.testing.assert_array_equal(np.asarray(got), np.asarray(c.cl_bb_res0))


@pytest.mark.slow
def test_delens_coupling_deeper_design_delenses_better(_coupling_design):
    """Four times the detectors gives a smaller residual at every multipole.

    Guards against a coupling that ignores its arguments and returns the reference.
    """
    d = _coupling_design
    c = DelensCoupling.build(
        lensing_spectra=load_lensing_spectra(), l_max_qe=500, n_iter=2,
        ls=jnp.arange(2, 30, dtype=float), **d,
    )
    deeper = c.residual(4.0 * d["n_det"], d["net"], d["beam"], d["eta"],
                        d["mission_years"], d["f_sky"])
    ref = np.asarray(c.cl_bb_res0)
    assert np.all(np.asarray(deeper) < ref)
    # the change is well above rounding level
    assert np.median(np.asarray(deeper) / ref) < 0.97


@pytest.mark.slow
def test_delens_coupling_residual_is_below_full_lensing(_coupling_design):
    """The residual satisfies 0 < res < C_lens at every multipole."""
    d = _coupling_design
    spec = load_lensing_spectra()
    ls = jnp.arange(2, 30, dtype=float)
    c = DelensCoupling.build(lensing_spectra=spec, l_max_qe=500, n_iter=2, ls=ls, **d)
    res = np.asarray(c.cl_bb_res0)
    full = np.asarray(spec.cl_bb_len[2:30])
    assert np.all(res > 0.0)
    assert np.all(res < full)


@pytest.mark.slow
def test_delens_coupling_accepts_scalar_eta(_coupling_design):
    """A scalar eta gives bitwise the same residual as the same value per channel.

    ``physical_design_objective`` defaults ``eta_total`` to a scalar and forwards it
    unchanged to ``DelensCoupling.residual``.
    """
    d = dict(_coupling_design)
    eta_scalar = 0.5
    assert np.allclose(np.asarray(d["eta"]), eta_scalar), "fixture eta must be uniform"
    kw = dict(lensing_spectra=load_lensing_spectra(), l_max_qe=500, n_iter=2,
              ls=jnp.arange(2, 30, dtype=float))

    c_arr = DelensCoupling.build(**kw, **d)
    c_sca = DelensCoupling.build(**kw, **{**d, "eta": eta_scalar})
    np.testing.assert_allclose(np.asarray(c_sca.cl_bb_res0),
                               np.asarray(c_arr.cl_bb_res0), rtol=0, atol=0)

    # and through residual(), which is the per-design eval path
    got = c_sca.residual(d["n_det"], d["net"], d["beam"], eta_scalar,
                         d["mission_years"], d["f_sky"])
    np.testing.assert_allclose(np.asarray(got), np.asarray(c_arr.cl_bb_res0),
                               rtol=0, atol=0)


@pytest.mark.slow
def test_delens_coupling_remat_flag_is_transparent(_coupling_design):
    """``remat`` is recorded on the coupling and changes neither the build() reference nor
    residual(), bitwise."""
    d = _coupling_design
    kw = dict(lensing_spectra=load_lensing_spectra(), l_max_qe=300, n_iter=2,
              ls=jnp.arange(2, 30, dtype=float))
    c_on = DelensCoupling.build(**kw, **d, remat=True)
    c_off = DelensCoupling.build(**kw, **d, remat=False)

    assert c_on.remat is True and c_off.remat is False
    np.testing.assert_array_equal(np.asarray(c_on.cl_bb_res0),
                                  np.asarray(c_off.cl_bb_res0))

    args = (d["n_det"], d["net"], d["beam"], d["eta"],
            d["mission_years"], d["f_sky"])
    np.testing.assert_array_equal(np.asarray(c_on.residual(*args)),
                                  np.asarray(c_off.residual(*args)))


class TestCombinedWhiteNoiseOverflow:
    """``_combined_white_nl_bb`` accumulates ``b_l**2 / w_inv``, not ``1 / nl_i``.

    The second form overflows for a large beam at high ell, which leaves the value
    exact and makes the gradient NaN.
    """

    ELLS = jnp.arange(0.0, 5001.0)
    #: FWHM in arcmin of 20 GHz on a ~1.3 m aperture. The lowest band has the largest
    #: beam, so its b_l**2 underflows first.
    BIG_BEAM = 47.83
    ARGS: ClassVar[dict] = dict(mission_years=4.0, f_sky=0.6)

    @staticmethod
    def _naive(n_det, net, beam, eta, ells, mission_years, f_sky):
        """Accumulate ``1 / nl_i`` directly: the negative control."""
        inv = jnp.zeros_like(ells)
        for i in range(n_det.shape[0]):
            inv = inv + 1.0 / noise_nl_continuous(
                net[i], n_det[i], beam[i], eta[i], ells, mission_years, f_sky, 0.0, 1.0)
        return 1.0 / inv

    def _design(self, big_beam):
        return (jnp.array([22.4, 2.1e4]),          # n_det
                jnp.array([49.8, 61.2]),           # net
                jnp.array([big_beam, 1.56]),       # beam: one huge, one small
                jnp.array([0.5, 0.5]))             # eta

    def test_large_beam_gradient_is_finite(self):
        """A large-beam channel leaves the beam gradient finite."""
        n_det, net, beam, eta = self._design(self.BIG_BEAM)

        def f(b):
            return jnp.sum(_combined_white_nl_bb(
                n_det, net, b, eta, self.ELLS, **self.ARGS))

        val = f(beam)
        grad = jax.grad(f)(beam)
        assert jnp.isfinite(val), "forward was never the broken half"
        assert jnp.all(jnp.isfinite(grad)), f"non-finite beam gradient: {grad}"

    def test_naive_accumulation_is_the_negative_control(self):
        """Forming ``nl_i = w_inv / b_l**2`` overflows, and the backward pass then
        multiplies ``-1/nl**2 -> -0`` by ``dnl/dbeam -> inf``: finite value, NaN gradient.
        """
        n_det, net, beam, eta = self._design(self.BIG_BEAM)

        def f_naive(b):
            return jnp.sum(self._naive(n_det, net, b, eta, self.ELLS, **self.ARGS))

        assert jnp.isfinite(f_naive(beam)), "the naive form's *value* is fine"
        assert not jnp.all(jnp.isfinite(jax.grad(f_naive)(beam))), (
            "the naive accumulation no longer overflows -- if fp64 or the beam "
            "convention changed, re-derive BIG_BEAM/ELLS rather than deleting this"
        )

    def test_matches_naive_form_where_nothing_overflows(self):
        """Away from the overflow the two forms agree to 1e-14."""
        n_det, net, beam, eta = self._design(big_beam=8.0)
        ells = jnp.arange(0.0, 1001.0)
        got = _combined_white_nl_bb(n_det, net, beam, eta, ells, **self.ARGS)
        want = self._naive(n_det, net, beam, eta, ells, **self.ARGS)
        assert jnp.all(jnp.isfinite(want)), "control regime must not overflow"
        np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-14)


# --- DelensCoupling: full-sky Wigner-3j QE in the design forward ---


def test_design_forward_defaults_to_fullsky_sampled():
    """Full-sky sampled QE with ``l_batch=1`` is the default at every design-forward entry.

    Reads signature and dataclass defaults only.
    """
    import inspect

    from augr.delensing import delens_residual_bb
    from augr.optimize import OptimizationContext, _delens_from_combined_bb
    assert inspect.signature(delens_residual_bb).parameters["fullsky"].default is True
    assert inspect.signature(_delens_from_combined_bb).parameters["fullsky"].default is True
    assert inspect.signature(DelensCoupling.build).parameters["fullsky"].default is True
    assert inspect.signature(make_optimization_context).parameters["delens_fullsky"].default is True
    fields = {f.name: f.default for f in dataclasses.fields(DelensCoupling)}
    assert fields["fullsky"] is True and fields["n_L_sample"] == "auto"
    assert fields["l_batch"] == 1
    fields = {f.name: f.default for f in dataclasses.fields(OptimizationContext)}
    assert fields["delens_fullsky"] is True and fields["delens_n_L_sample"] == "auto"
    assert fields["delens_l_batch"] == 1
    assert inspect.signature(delens_residual_bb).parameters["l_batch"].default == 1
    assert inspect.signature(_delens_from_combined_bb).parameters["l_batch"].default == 1
    assert inspect.signature(DelensCoupling.build).parameters["l_batch"].default == 1
    assert inspect.signature(make_optimization_context).parameters["delens_l_batch"].default == 1


@pytest.mark.slow
def test_delens_coupling_fullsky_reference_is_exact(_coupling_design):
    """residual() reproduces cl_bb_res0 bitwise at the reference on the full-sky path."""
    d = _coupling_design
    c = DelensCoupling.build(
        lensing_spectra=load_lensing_spectra(), l_max_qe=300, n_iter=2,
        ls=jnp.arange(2, 30, dtype=float), fullsky=True, n_L_sample=50, **d,
    )
    assert c.fullsky is True and c.n_L_sample == 50
    got = c.residual(d["n_det"], d["net"], d["beam"], d["eta"],
                     d["mission_years"], d["f_sky"])
    np.testing.assert_array_equal(np.asarray(got), np.asarray(c.cl_bb_res0))


@pytest.mark.slow
def test_delens_coupling_fullsky_flags_reach_both_solves(_coupling_design):
    """``fullsky`` and ``n_L_sample`` are honoured by both build() and residual().

    residual() with the full-sky flags switched off must return the flat-sky
    reference, while remat and l_batch leave the full-sky values bit-identical.
    """
    d = _coupling_design
    kw = dict(lensing_spectra=load_lensing_spectra(), l_max_qe=300, n_iter=2,
              ls=jnp.arange(2, 30, dtype=float))
    args = (d["n_det"], d["net"], d["beam"], d["eta"], d["mission_years"], d["f_sky"])
    c_full = DelensCoupling.build(**kw, **d, fullsky=True, n_L_sample=50)
    c_flat = DelensCoupling.build(**kw, **d, fullsky=False)
    assert not np.array_equal(np.asarray(c_full.cl_bb_res0), np.asarray(c_flat.cl_bb_res0))
    c_full_as_flat = dataclasses.replace(c_full, fullsky=False, n_L_sample=None)
    np.testing.assert_array_equal(np.asarray(c_full_as_flat.residual(*args)),
                                  np.asarray(c_flat.cl_bb_res0))
    c_off = DelensCoupling.build(**kw, **d, fullsky=True, n_L_sample=50, remat=False)
    np.testing.assert_array_equal(np.asarray(c_full.cl_bb_res0), np.asarray(c_off.cl_bb_res0))
    np.testing.assert_array_equal(np.asarray(c_full.residual(*args)),
                                  np.asarray(c_off.residual(*args)))
    c_b = DelensCoupling.build(**kw, **d, fullsky=True, n_L_sample=50, l_batch=4)
    assert c_b.l_batch == 4
    np.testing.assert_array_equal(np.asarray(c_b.cl_bb_res0),
                                  np.asarray(c_full.cl_bb_res0))
    np.testing.assert_array_equal(np.asarray(c_b.residual(*args)),
                                  np.asarray(c_full.residual(*args)))


@pytest.mark.slow
def test_delens_coupling_fullsky_matches_flat_to_percent_level(_coupling_design):
    """Full-sky and flat-sky (``fullsky=False``) residuals agree to 2% on the same design,
    and the full-sky one is a positive fraction of the lensing BB.

    They differ geometrically, through the ``(L+1)^2/L^2`` factor in N_0 and the exact
    couplings: measured full/flat = 0.9950-0.9956 over l=2..29 at l_max_qe=500. The lower
    bound on the difference shows that the two arms are different calculations.
    """
    d = _coupling_design
    spec = load_lensing_spectra()
    ls = jnp.arange(2, 30, dtype=float)
    kw = dict(lensing_spectra=spec, l_max_qe=500, n_iter=2, ls=ls)
    full = np.asarray(DelensCoupling.build(**kw, **d, fullsky=True, n_L_sample=50).cl_bb_res0)
    flat = np.asarray(DelensCoupling.build(**kw, **d, fullsky=False).cl_bb_res0)
    ratio = full / flat
    assert np.all(np.abs(ratio - 1.0) < 0.02), ratio
    assert np.all(np.abs(ratio - 1.0) > 1e-4), ratio
    lens = np.asarray(spec.cl_bb_len[2:30])
    assert np.all((full > 0) & (full < lens))


@pytest.mark.slow
def test_delens_coupling_fullsky_gradient_matches_finite_difference(_coupling_design):
    """jax.grad through the full-sky QE matches central FD along a beam scale.

    Measured |AD/FD - 1| = 1.3e-8, gate 1e-6.
    """
    d = _coupling_design
    c = DelensCoupling.build(
        lensing_spectra=load_lensing_spectra(), l_max_qe=300, n_iter=2,
        ls=jnp.arange(2, 30, dtype=float), fullsky=True, n_L_sample=50, **d,
    )

    def total(s):
        return jnp.sum(c.residual(d["n_det"], d["net"], d["beam"] * jnp.exp(s),
                                  d["eta"], d["mission_years"], d["f_sky"]))

    ad = float(jax.grad(total)(0.0))
    h = 1e-3
    fd = (float(total(h)) - float(total(-h))) / (2 * h)
    assert np.isfinite(ad) and ad != 0.0
    assert abs(ad / fd - 1.0) < 1e-6, (ad, fd)


@pytest.mark.slow
def test_make_optimization_context_delens_fullsky(_coupling_design):
    """``delens_fullsky`` / ``delens_n_L_sample`` reach the context and the sigma path."""
    from augr.config import FIDUCIAL_BK15, simple_probe
    from augr.foregrounds import GaussianForegroundModel
    from augr.spectra import CMBSpectra
    inst = simple_probe()
    spec = load_lensing_spectra()
    common = dict(instrument=inst, foreground_model=GaussianForegroundModel(),
                  cmb_spectra=CMBSpectra(), fiducial_params=FIDUCIAL_BK15,
                  lensing_spectra=spec, delens_l_max_qe=300, delens_n_iter=2,
                  ell_max=30)
    ctx_full = make_optimization_context(**common, delens="recompute",
                                         delens_fullsky=True, delens_n_L_sample=50)
    ctx_flat = make_optimization_context(**common, delens="recompute",
                                         delens_fullsky=False)
    assert ctx_full.delens_fullsky is True and ctx_full.delens_n_L_sample == 50
    assert ctx_flat.delens_fullsky is False and ctx_flat.delens_n_L_sample == "auto"
    assert not np.array_equal(np.asarray(ctx_full.delens_cl_bb_res0),
                              np.asarray(ctx_flat.delens_cl_bb_res0))
    s_full = float(sigma_r_from_channels(ctx_full.n_det, ctx_full.net, ctx_full.beam,
                                         ctx_full.eta, ctx_full))
    s_flat = float(sigma_r_from_channels(ctx_flat.n_det, ctx_flat.net, ctx_flat.beam,
                                         ctx_flat.eta, ctx_flat))
    assert np.isfinite(s_full) and s_full > 0
    # the flat and full-sky geometries give the same order of magnitude
    assert 0.5 < s_full / s_flat < 2.0, (s_full, s_flat)


class TestDelensLBatchReachesEverySolve:
    """``l_batch`` reaches every ``_map`` call.

    The values do not depend on ``l_batch``, so these tests patch ``_map`` and record
    the argument each call receives.
    """

    QE: ClassVar[dict] = dict(l_max_qe=40, n_iter=1, n_L_sample=5)

    @staticmethod
    def _watch():
        """Patch ``_map`` with a wrapper recording every ``l_batch`` it is given."""
        from unittest import mock

        import augr.delensing_fullsky_jax as dj
        seen = []
        real = dj._map

        def spy(body, xs, *, remat, l_batch=1, consts=()):
            seen.append(l_batch)
            return real(body, xs, remat=remat, l_batch=l_batch, consts=consts)

        return seen, mock.patch.object(dj, "_map", spy)

    def test_build_and_residual_both_see_it(self, _coupling_design):
        d = _coupling_design
        args = (d["n_det"], d["net"], d["beam"], d["eta"],
                d["mission_years"], d["f_sky"])
        seen, patch = self._watch()
        with patch:
            c = DelensCoupling.build(
                lensing_spectra=load_lensing_spectra(),
                ls=jnp.arange(2, 12, dtype=float), fullsky=True,
                l_batch=4, **self.QE, **d)
            n_build = len(seen)
            c.residual(*args)
        assert n_build > 0 and len(seen) > n_build, seen
        assert set(seen) == {4}, seen
        assert c.l_batch == 4

        # residual() reads the value recorded on the dataclass
        seen2, patch2 = self._watch()
        with patch2:
            dataclasses.replace(c, l_batch=1).residual(*args)
        assert set(seen2) == {1}, seen2

    def test_context_forwards_to_the_design_forward(self, _coupling_design):
        """``make_optimization_context(delens_l_batch=)`` reaches sigma_r_from_channels."""
        inst = simple_probe()
        seen, patch = self._watch()
        with patch:
            ctx = make_optimization_context(
                instrument=inst,
                foreground_model=GaussianForegroundModel(),
                cmb_spectra=CMBSpectra(),
                fiducial_params=dict(FIDUCIAL_BK15),
                fixed_params=["T_dust", "Delta_dust"],
                delens="recompute", lensing_spectra=load_lensing_spectra(),
                delens_ls=jnp.arange(2, 31, dtype=float),
                delens_l_max_qe=self.QE["l_max_qe"],
                delens_n_iter=self.QE["n_iter"],
                delens_n_L_sample=self.QE["n_L_sample"],
                delens_l_batch=4, delens_fullsky=True,
                ell_min=2, ell_max=30, delta_ell=10)
            n_ctx = len(seen)
            sigma_r_from_channels(ctx.n_det, ctx.net, ctx.beam, ctx.eta, ctx,
                                  mission_years=inst.mission_duration_years,
                                  f_sky=inst.f_sky)
        assert ctx.delens_l_batch == 4
        assert n_ctx > 0 and len(seen) > n_ctx, seen
        assert set(seen) == {4}, seen
