"""Numerical stability of sigma(r) and its gradient at PICO-like conditioning.

  1. The per-bin covariance at ell=2 has an enormous condition number.
  2. sigma(r) agrees between jit and eager to 1e-4.
  3. ``jax.grad`` agrees between jit and eager, and with finite differences.
  4. ``optimize.sigma_r_from_channels`` and ``FisherForecast.sigma`` agree to 1e-6; both
     use ``fisher._fisher_from_M_blocks``.
  5. L-BFGS-B lowers sigma(r) under both functions.

The fixture has 21 channels, the moment foreground model and ell down to 2, because the
conditioning comes from the noise spread across the channels; a smaller instrument does
not show it.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest
import scipy.optimize

from augr.config import (
    DEFAULT_FIXED_MOMENT,
    DEFAULT_PRIORS_MOMENT,
    FIDUCIAL_MOMENT,
    pico_like,
)
from augr.covariance import bandpower_covariance_blocks_from_noise
from augr.fisher import FisherForecast
from augr.foregrounds import MomentExpansionModel
from augr.instrument import noise_nl_continuous
from augr.optimize import make_optimization_context, sigma_r_from_channels
from augr.signal import SignalModel
from augr.spectra import CMBSpectra

# The whole module is slow: full 21-channel Fisher evaluations, bound by BLAS, which do
# not fit in the parallel fast gate on a small CI runner.
pytestmark = pytest.mark.slow

# ---------------------------------------------------------------------------
# Shared module-scope fixtures
# ---------------------------------------------------------------------------

ELL_MIN, ELL_MAX, DELTA_ELL = 2, 300, 30


@pytest.fixture(scope="module")
def pico_instrument():
    return pico_like()


@pytest.fixture(scope="module")
def cmb_spectra():
    return CMBSpectra()


@pytest.fixture(scope="module")
def fg_model():
    return MomentExpansionModel()


@pytest.fixture(scope="module")
def signal_model(pico_instrument, fg_model, cmb_spectra):
    return SignalModel(
        pico_instrument, fg_model, cmb_spectra,
        ell_min=ELL_MIN, ell_max=ELL_MAX, delta_ell=DELTA_ELL,
    )


@pytest.fixture(scope="module")
def opt_ctx(pico_instrument, fg_model, cmb_spectra):
    return make_optimization_context(
        pico_instrument, fg_model, cmb_spectra,
        dict(FIDUCIAL_MOMENT),
        priors=DEFAULT_PRIORS_MOMENT,
        fixed_params=DEFAULT_FIXED_MOMENT,
        ell_min=ELL_MIN, ell_max=ELL_MAX, delta_ell=DELTA_ELL,
    )


@pytest.fixture(scope="module")
def fisher_pico(signal_model, pico_instrument):
    return FisherForecast(
        signal_model, pico_instrument,
        dict(FIDUCIAL_MOMENT),
        priors=DEFAULT_PRIORS_MOMENT,
        fixed_params=DEFAULT_FIXED_MOMENT,
    )


# ---------------------------------------------------------------------------
# Conditioning of the per-bin covariance
# ---------------------------------------------------------------------------

class TestEigenvalueConditioningDiagnostic:
    """The fixture stays in the ill-conditioned regime the other tests assume.

    Checks the covariance matrix itself with numpy; augr's Fisher solver is not called.
    """

    def test_cov_b_is_ill_conditioned_at_low_ell(
            self, opt_ctx, pico_instrument):
        """cov_b of the lowest bin has a condition number above 1e10."""
        ells = opt_ctx.ells
        n_chan = opt_ctx.n_det.shape[0]
        knee_arr = jnp.zeros(n_chan)
        alpha_arr = jnp.ones(n_chan)
        noise_nls = jnp.stack([
            noise_nl_continuous(
                opt_ctx.net[i], opt_ctx.n_det[i], opt_ctx.beam[i],
                opt_ctx.eta[i], ells, pico_instrument.mission_duration_years,
                pico_instrument.f_sky, knee_arr[i], alpha_arr[i],
            )
            for i in range(n_chan)
        ])
        cov_blocks = bandpower_covariance_blocks_from_noise(
            opt_ctx.signal_model, noise_nls, pico_instrument.f_sky,
            opt_ctx.fiducial_params)
        cov_b0 = np.asarray(cov_blocks[0])  # lowest-ell bin
        s = np.linalg.eigvalsh(cov_b0)
        cond = float(np.abs(s).max() / np.abs(s[s > 0]).min())
        print(f"\n[diag] PICO cov_b at ell=2 cond(|.|): {cond:.2e}")
        print(f"[diag] eigenvalue spread (max/min positive): "
              f"{s.max():.3e} / {s[s > 0].min():.3e}")
        print(f"[diag] {(s <= 0).sum()}/{len(s)} eigenvalues "
              f"come back numerically non-positive")
        assert cond > 1e10, (
            "cov_b conditioning is supposed to be enormous at PICO; "
            "if it suddenly dropped, the noise spread changed and the "
            "rest of this test file probably no longer exercises the "
            "regime it was written for.")

    def test_solve_handles_negative_eigvals_cleanly(
            self, opt_ctx, pico_instrument):
        """A plain fp64 LU solve of cov_b gives F_b[r, r] to 5% on the worst-conditioned bin.

        In fp64, ``eigvalsh`` returns many of cov_b's 231 eigenvalues as non-positive.
        The reference is a 40-digit mpmath solve of the same matrix.
        """
        ells = opt_ctx.ells
        n_chan = opt_ctx.n_det.shape[0]
        knee_arr = jnp.zeros(n_chan)
        alpha_arr = jnp.ones(n_chan)
        noise_nls = jnp.stack([
            noise_nl_continuous(
                opt_ctx.net[i], opt_ctx.n_det[i], opt_ctx.beam[i],
                opt_ctx.eta[i], ells, pico_instrument.mission_duration_years,
                pico_instrument.f_sky, knee_arr[i], alpha_arr[i],
            )
            for i in range(n_chan)
        ])
        cov_blocks = np.asarray(bandpower_covariance_blocks_from_noise(
            opt_ctx.signal_model, noise_nls, pico_instrument.f_sky,
            opt_ctx.fiducial_params))
        cov_b0 = cov_blocks[0]
        J_b0 = np.asarray(opt_ctx.J_blocks[0])
        F_b0 = J_b0.T @ np.linalg.solve(cov_b0, J_b0)
        assert np.all(np.isfinite(F_b0)), (
            "linalg.solve produced non-finite F_b on the worst-conditioned "
            "bin; cov_b conditioning may have grown beyond LU's capacity.")
        F_rr = float(F_b0[opt_ctx.r_idx, opt_ctx.r_idx])
        with mp.workdps(40):
            j_r = mp.matrix(J_b0[:, opt_ctx.r_idx].tolist())
            truth = float((j_r.T * mp.lu_solve(mp.matrix(cov_b0.tolist()), j_r))[0])
        print(f"\n[diag] bin 0 F_b[r,r] (fp64 solve) = {F_rr:.6e}; "
              f"mpmath truth = {truth:.6e}")
        # Measured 0.4%, gate 5%.
        assert abs(F_rr - truth) / truth < 0.05, (
            f"F_b[r,r] = {F_rr:.6e} is >5% from the mpmath truth {truth:.6e} "
            f"-- check the solve primitive.")


# ---------------------------------------------------------------------------
# JIT vs eager
# ---------------------------------------------------------------------------

def test_jit_eager_agreement(opt_ctx, pico_instrument):
    """sigma_r_from_channels under jit matches the eager call to 1e-4.

    They are not bit-identical: XLA reorders the sum over bins that accumulates F, which
    shifts sigma(r) by about 1e-5 at this conditioning.
    """
    n_det = opt_ctx.n_det
    net = opt_ctx.net
    beam = opt_ctx.beam
    eta = opt_ctx.eta

    def f(n_det, net, beam, eta):
        return sigma_r_from_channels(
            n_det, net, beam, eta, opt_ctx,
            mission_years=pico_instrument.mission_duration_years,
            f_sky=pico_instrument.f_sky,
        )

    sigma_eager = float(f(n_det, net, beam, eta))
    sigma_jit = float(jax.jit(f)(n_det, net, beam, eta))
    rel = abs(sigma_jit - sigma_eager) / sigma_eager
    print(f"\n[jit vs eager] eager={sigma_eager:.6e}, jit={sigma_jit:.6e}, "
          f"rel diff={rel:.2e}")
    np.testing.assert_allclose(sigma_jit, sigma_eager, rtol=1e-4)


# ---------------------------------------------------------------------------
# Gradient stability
# ---------------------------------------------------------------------------

class TestGradientStability:
    """The gradient of sigma(r) is not dominated by roundoff at PICO conditioning."""

    def _build_loss(self, opt_ctx, pico_instrument):
        """sigma(r) against softmax logits z of the detector share of 6 frequency groups.

        Returns ``(loss, z_pico as jnp, z_pico as np)``, with z_pico the PICO allocation.
        """
        freqs = np.asarray(opt_ctx.freqs)
        tier_idx = np.array([_tier_index_for_freq(float(f)) for f in freqs])
        tier_idx_j = jnp.asarray(tier_idx)
        n_det_pico = np.asarray(opt_ctx.n_det)
        n_total = float(n_det_pico.sum())

        in_tier_ratio = np.zeros_like(n_det_pico)
        for t in range(len(PICO_CHANNEL_TIERS)):
            m = tier_idx == t
            in_tier_ratio[m] = n_det_pico[m] / n_det_pico[m].sum()
        in_tier_ratio_j = jnp.asarray(in_tier_ratio)

        pico_tier_total = np.array([
            n_det_pico[tier_idx == t].sum()
            for t in range(len(PICO_CHANNEL_TIERS))])
        z_pico_np = np.log(pico_tier_total / pico_tier_total.sum())

        def loss(z):
            tier_total = n_total * jax.nn.softmax(z)
            n_det_z = tier_total[tier_idx_j] * in_tier_ratio_j
            return sigma_r_from_channels(
                n_det_z, opt_ctx.net, opt_ctx.beam, opt_ctx.eta, opt_ctx,
                mission_years=pico_instrument.mission_duration_years,
                f_sky=pico_instrument.f_sky)

        return loss, jnp.asarray(z_pico_np), z_pico_np

    def test_jax_grad_jit_eager_agreement(
            self, opt_ctx, pico_instrument):
        """jax.grad agrees between jit and eager in sign and to 2% on every axis.

        Measured ~1e-3 per axis.
        """
        loss, z_pico, _ = self._build_loss(opt_ctx, pico_instrument)
        grad_eager = np.asarray(jax.grad(loss)(z_pico))
        grad_jit = np.asarray(jax.jit(jax.grad(loss))(z_pico))
        per_axis = (np.abs(grad_jit - grad_eager) /
                    np.maximum(np.abs(grad_eager), 1e-300))
        print(f"\n[grad jit vs eager] per-axis rel diff: {per_axis}")
        assert np.all(np.sign(grad_eager) == np.sign(grad_jit)), (
            f"jax.grad signs differ between jit and eager: "
            f"eager={np.sign(grad_eager)} jit={np.sign(grad_jit)}")
        np.testing.assert_allclose(grad_jit, grad_eager, rtol=2e-2)

    def test_finite_difference_alignment(
            self, opt_ctx, pico_instrument):
        """The central-difference gradient at h=1e-2 has cosine > 0.97 with jax.grad.

        Measured >= 0.988 on arm64 and x86_64.
        """
        loss, z_pico, z_pico_np = self._build_loss(opt_ctx, pico_instrument)
        grad = np.asarray(jax.grad(loss)(z_pico))

        h = 1e-2
        fd = np.zeros(6)
        for i in range(6):
            zp = z_pico_np.copy()
            zp[i] += h
            zm = z_pico_np.copy()
            zm[i] -= h
            fd[i] = (float(loss(jnp.asarray(zp))) -
                     float(loss(jnp.asarray(zm)))) / (2 * h)
        cos = float(np.dot(fd, grad) /
                    (np.linalg.norm(fd) * np.linalg.norm(grad)))
        print(f"\n[fd vs jax.grad @ h=1e-2] cos(angle) = {cos:.6f}")
        assert cos > 0.97, (
            f"cos(angle) = {cos:.4f} between finite-diff and jax.grad "
            f"is below the 0.97 gate; gradient is not signal-dominated.")


# ---------------------------------------------------------------------------
# optimize.* matches FisherForecast.sigma
# ---------------------------------------------------------------------------

class TestOptimizeMatchesFisherForecast:
    """``sigma_r_from_channels`` equals ``FisherForecast.sigma`` to 1e-6, at the baseline
    detector allocation and at a perturbed one."""

    def test_baseline_allocation(self, opt_ctx, fisher_pico,
                                  pico_instrument):
        sigma_opt = float(sigma_r_from_channels(
            opt_ctx.n_det, opt_ctx.net, opt_ctx.beam, opt_ctx.eta, opt_ctx,
            mission_years=pico_instrument.mission_duration_years,
            f_sky=pico_instrument.f_sky,
        ))
        sigma_ff = fisher_pico.sigma("r")
        rel = abs(sigma_opt - sigma_ff) / sigma_ff
        print(f"\n[baseline] optimize sigma(r)={sigma_opt:.6e}, "
              f"FisherForecast sigma(r)={sigma_ff:.6e}, rel={rel:.2e}")
        np.testing.assert_allclose(sigma_opt, sigma_ff, rtol=1e-6)

    def test_perturbed_allocation(self, opt_ctx, signal_model,
                                  pico_instrument):
        """Agreement after moving detectors from a high-frequency to a CMB channel.

        A uniform rescaling would leave the spread of noise across channels unchanged.
        """
        n_det_new = np.array(opt_ctx.n_det, dtype=float).copy()
        # 20% of the 799 GHz (index 20) detectors go to 108 GHz (index 9).
        delta = 0.2 * n_det_new[20]
        n_det_new[20] -= delta
        n_det_new[9] += delta

        sigma_opt = float(sigma_r_from_channels(
            jnp.asarray(n_det_new),
            opt_ctx.net, opt_ctx.beam, opt_ctx.eta, opt_ctx,
            mission_years=5.0, f_sky=pico_instrument.f_sky,
        ))

        # The same reallocation as an Instrument.
        from dataclasses import replace
        new_channels = list(pico_instrument.channels)
        new_channels[20] = replace(new_channels[20],
                                    n_detectors=round(n_det_new[20]))
        new_channels[9] = replace(new_channels[9],
                                   n_detectors=round(n_det_new[9]))
        inst_new = replace(pico_instrument, channels=tuple(new_channels))
        sig_new = SignalModel(
            inst_new, signal_model.foreground_model, CMBSpectra(),
            ell_min=ELL_MIN, ell_max=ELL_MAX, delta_ell=DELTA_ELL,
        )
        ff_new = FisherForecast(
            sig_new, inst_new,
            dict(FIDUCIAL_MOMENT),
            priors=DEFAULT_PRIORS_MOMENT,
            fixed_params=DEFAULT_FIXED_MOMENT,
        )
        sigma_ff = ff_new.sigma("r")
        rel = abs(sigma_opt - sigma_ff) / sigma_ff
        print(f"\n[perturbed] optimize sigma(r)={sigma_opt:.6e}, "
              f"FisherForecast sigma(r)={sigma_ff:.6e}, rel={rel:.2e}")
        np.testing.assert_allclose(sigma_opt, sigma_ff, rtol=1e-6)


# ---------------------------------------------------------------------------
# L-BFGS-B
# ---------------------------------------------------------------------------

PICO_CHANNEL_TIERS = (
    (21.0, 25.0, 30.0),
    (36.0, 43.0, 52.0, 62.0),
    (75.0, 90.0, 108.0),
    (129.0, 155.0, 186.0),
    (223.0, 268.0, 321.0, 385.0, 462.0),
    (555.0, 666.0, 799.0),
)


def _tier_index_for_freq(nu_ghz, tiers=PICO_CHANNEL_TIERS):
    for t, group in enumerate(tiers):
        if any(abs(nu_ghz - g) < 1e-6 for g in group):
            return t
    raise ValueError(f"freq {nu_ghz} not in any PICO tier")


@pytest.mark.slow
def test_lbfgs_finds_real_minimum_on_pico(opt_ctx, pico_instrument):
    """L-BFGS-B over the detector share of 6 frequency groups converges and lowers sigma(r).

    The optimum must beat the PICO allocation under both ``sigma_r_from_channels`` and
    ``FisherForecast.sigma``, which rules out an optimizer that exploits numerical noise.
    The iteration count is not checked: one line search can reach gtol=1e-7.
    """
    freqs = np.asarray(opt_ctx.freqs)
    tier_idx = np.array([_tier_index_for_freq(float(f)) for f in freqs])
    tier_idx_j = jnp.asarray(tier_idx)

    n_det_pico = np.asarray(opt_ctx.n_det)
    n_total = float(n_det_pico.sum())

    # The split within each group stays at PICO's.
    in_tier_ratio = np.zeros_like(n_det_pico)
    for t in range(len(PICO_CHANNEL_TIERS)):
        mask = tier_idx == t
        in_tier_ratio[mask] = n_det_pico[mask] / n_det_pico[mask].sum()
    in_tier_ratio_j = jnp.asarray(in_tier_ratio)

    pico_tier_total = np.array([
        n_det_pico[tier_idx == t].sum() for t in range(len(PICO_CHANNEL_TIERS))
    ])
    z_pico = jnp.asarray(np.log(pico_tier_total / pico_tier_total.sum()))

    def tier_to_ndet(z):
        tier_total = n_total * jax.nn.softmax(z)
        return tier_total[tier_idx_j] * in_tier_ratio_j

    def loss(z):
        return sigma_r_from_channels(
            tier_to_ndet(z),
            opt_ctx.net, opt_ctx.beam, opt_ctx.eta, opt_ctx,
            mission_years=5.0, f_sky=pico_instrument.f_sky,
        )

    loss_and_grad = jax.jit(jax.value_and_grad(loss))

    sigma_pico = float(loss(z_pico))

    res = scipy.optimize.minimize(
        lambda z: tuple(map(np.asarray,
                            loss_and_grad(jnp.asarray(z)))),
        np.asarray(z_pico), jac=True, method="L-BFGS-B",
        options={"maxiter": 50, "gtol": 1e-7},
    )
    print(f"\n[lbfgs] success={res.success}, nit={res.nit}, "
          f"sigma_pico={sigma_pico:.6e}, sigma_opt={res.fun:.6e}")

    assert res.success, f"L-BFGS-B did not converge: {res.message}"
    assert res.fun < sigma_pico, (
        f"sigma_opt ({res.fun:.6e}) >= sigma_pico ({sigma_pico:.6e}) "
        f"under the optimize.* metric -- optimizer found nothing.")

    # The same comparison with FisherForecast.sigma.
    from dataclasses import replace
    n_opt = np.asarray(tier_to_ndet(jnp.asarray(res.x)))
    new_channels = tuple(
        replace(ch, n_detectors=round(n_opt[i]))
        for i, ch in enumerate(pico_instrument.channels)
    )
    inst_opt = replace(pico_instrument, channels=new_channels)
    sig_opt = SignalModel(
        inst_opt, opt_ctx.signal_model.foreground_model, CMBSpectra(),
        ell_min=ELL_MIN, ell_max=ELL_MAX, delta_ell=DELTA_ELL,
    )
    ff_opt = FisherForecast(
        sig_opt, inst_opt,
        dict(FIDUCIAL_MOMENT),
        priors=DEFAULT_PRIORS_MOMENT,
        fixed_params=DEFAULT_FIXED_MOMENT,
    )
    sigma_opt_ff = ff_opt.sigma("r")
    sig_pico_model = SignalModel(
        pico_instrument, opt_ctx.signal_model.foreground_model, CMBSpectra(),
        ell_min=ELL_MIN, ell_max=ELL_MAX, delta_ell=DELTA_ELL,
    )
    ff_pico = FisherForecast(
        sig_pico_model, pico_instrument,
        dict(FIDUCIAL_MOMENT),
        priors=DEFAULT_PRIORS_MOMENT,
        fixed_params=DEFAULT_FIXED_MOMENT,
    )
    sigma_pico_ff = ff_pico.sigma("r")
    print(f"[lbfgs cross-metric] sigma_pico_ff={sigma_pico_ff:.6e}, "
          f"sigma_opt_ff={sigma_opt_ff:.6e}")

    assert sigma_opt_ff < sigma_pico_ff, (
        f"Optimized allocation under FisherForecast.sigma "
        f"({sigma_opt_ff:.6e}) is not better than baseline "
        f"({sigma_pico_ff:.6e}) -- optimizer exploited gradient noise.")
