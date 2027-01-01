"""Tests of augr.likelihood built from a cut-sky MC ensemble.

The fast tests use a synthetic ``CutskyMC`` with the analytic Knox covariance, so
``from_external`` must reproduce ``from_forecast``; they also test ``bandpower_ks``, which
recommends the HL or the Gaussian likelihood. The slow test runs
``hl_forecast_from_cutsky_mc`` with NUTS and needs the ``[sampling]`` extra.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from augr.covariance import _build_M, bandpower_covariance_full
from augr.likelihood import (
    GaussianLikelihood,
    HLLikelihood,
    MCCalibratedLikelihood,
    bandpower_ks,
    build_cutsky_signal_model,
    build_likelihood,
    posterior_from_cutsky_mc,
)
from augr.likelihood.ordering import SpectrumLayout, matrices_to_spectra
from augr.likelihood.protocols import SignalSpectrumModel
from augr.signal import flatten_params

R_FID = 0.01


class _SyntheticMC:
    """Duck-typed ``CutskyMC``: analytic Knox covariance, analytic total S+N as
    ``mean_bandpower``, and a chi^2 ensemble."""

    def __init__(self, covariance, mean_bandpower, debiased_bandpowers):
        self.covariance = covariance
        self.mean_bandpower = mean_bandpower
        self.debiased_bandpowers = debiased_bandpowers


def _make_case(*, ell_max=120, delta_ell=10, n_sims=200, seed=0):
    """(signal model, instrument, fiducial dict and vector, synthetic MC, template ells, C_l)."""
    ells = jnp.arange(2, 260, dtype=float)
    template_cl = 5e-5 * (ells / 80.0) ** (-0.4)
    sm, inst = build_cutsky_signal_model(
        ells, template_cl, f_sky=0.6, ell_min=2, ell_max=ell_max, delta_ell=delta_ell
    )
    fid = {"r": R_FID, "A_lens": 1.0, "A_res": 1.0}
    fid_vec = flatten_params(fid, sm.parameter_names)
    layout = SpectrumLayout.from_freq_pairs(sm.freq_pairs, sm.n_bins)
    total = np.asarray(matrices_to_spectra(_build_M(sm, inst, fid_vec), layout))
    cov = np.asarray(bandpower_covariance_full(sm, inst, fid_vec))
    var = np.diag(cov)
    nu = 2.0 * total**2 / var
    rng = np.random.default_rng(seed)
    ens = np.stack(
        [(total[b] / nu[b]) * rng.chisquare(nu[b], size=n_sims) for b in range(sm.n_bins)],
        axis=1,
    )
    mc = _SyntheticMC(cov, total, ens)
    return sm, inst, fid, fid_vec, mc, ells, template_cl


# --- Fast: constructors -----------------------------------------------------


def test_gaussian_from_external_matches_from_forecast():
    sm, inst, _fid, fid_vec, mc, *_ = _make_case()
    g_ext = GaussianLikelihood.from_external(sm, fid_vec, mc.covariance)
    g_for = GaussianLikelihood.from_forecast(sm, inst, fid_vec)
    np.testing.assert_allclose(np.asarray(g_ext.cov_inv), np.asarray(g_for.cov_inv), rtol=0, atol=0)
    np.testing.assert_allclose(np.asarray(g_ext.data), np.asarray(g_for.data), rtol=0, atol=0)


def test_hl_from_external_matches_from_forecast():
    # Given the analytic S+N and Knox covariance: same fields, same log_prob off the fiducial.
    sm, inst, _fid, fid_vec, mc, *_ = _make_case()
    hl_ext = HLLikelihood.from_external(sm, fid_vec, mc.mean_bandpower, mc.covariance)
    hl_for = HLLikelihood.from_forecast(sm, inst, fid_vec)
    for nm in ("m_f_inv", "c_fl_12", "data_matrices"):
        np.testing.assert_allclose(
            np.asarray(getattr(hl_ext, nm)), np.asarray(getattr(hl_for, nm)), rtol=0, atol=0
        )
    np.testing.assert_allclose(
        np.asarray(hl_ext.noise_matrices), np.asarray(hl_for.noise_matrices), rtol=1e-10, atol=1e-18
    )
    model = SignalSpectrumModel(sm)
    for r in (0.0, 0.03, 0.08):
        pred = model.predict(
            flatten_params({"r": r, "A_lens": 1.0, "A_res": 1.2}, sm.parameter_names)
        )
        np.testing.assert_allclose(
            float(hl_ext.log_prob(pred)), float(hl_for.log_prob(pred)), rtol=1e-9, atol=1e-12
        )


def test_all_likelihoods_peak_at_fiducial():
    sm, _inst, _fid, fid_vec, mc, *_ = _make_case()
    model = SignalSpectrumModel(sm)
    pred_fid = model.predict(fid_vec)
    pred_off = model.predict(
        flatten_params({"r": 0.06, "A_lens": 1.0, "A_res": 1.0}, sm.parameter_names)
    )
    for kind in ("gaussian", "hl", "mc_calibrated"):
        lik = build_likelihood(kind, sm, fid_vec, mc)
        lp_fid = float(lik.log_prob(pred_fid))
        lp_off = float(lik.log_prob(pred_off))
        assert abs(lp_fid) < 1e-9, f"{kind} does not peak at fiducial: {lp_fid}"
        assert lp_off < lp_fid, f"{kind} not lower off-fiducial"


def test_non_gaussian_likelihoods_widen():
    # Above the fiducial r, the skewed HL and MC-calibrated forms penalize less than the
    # Gaussian, which widens sigma(r).
    sm, _inst, _fid, fid_vec, mc, *_ = _make_case(ell_max=50, delta_ell=8)
    model = SignalSpectrumModel(sm)
    pred = model.predict(
        flatten_params({"r": 0.05, "A_lens": 1.0, "A_res": 1.0}, sm.parameter_names)
    )
    lp = {
        k: float(build_likelihood(k, sm, fid_vec, mc).log_prob(pred))
        for k in ("gaussian", "hl", "mc_calibrated")
    }
    assert lp["hl"] > lp["gaussian"]
    assert lp["mc_calibrated"] > lp["gaussian"]


def test_mc_calibrated_rejects_multifield():
    sm, _inst, _fid, fid_vec, _mc, *_ = _make_case()

    class _MultiField:
        # Duck-typed signal model with n_field = 2.
        freq_pairs = ((0, 0), (0, 1), (1, 1))
        n_bins = sm.n_bins

        def data_vector(self, params):
            return jnp.zeros(3 * self.n_bins)

    with pytest.raises(ValueError, match="single-field"):
        MCCalibratedLikelihood.from_external(
            _MultiField(), fid_vec, jnp.ones(3 * sm.n_bins), jnp.eye(3 * sm.n_bins)
        )


def test_posterior_builds_and_finite_off_fiducial():
    sm, _inst, fid, _fid_vec, mc, *_ = _make_case()
    for kind in ("gaussian", "hl", "mc_calibrated"):
        post, transform, free_names, _lik = posterior_from_cutsky_mc(
            mc, sm, fid, likelihood_kind=kind
        )
        assert list(free_names) == ["r", "A_lens", "A_res"]
        u = post.fiducial_unconstrained(transform) + 0.2 * jnp.ones(len(free_names))
        assert np.isfinite(float(post.log_prob(u)))


# --- Fast: bandpower_ks -----------------------------------------------------


def test_bandpower_ks_recommends_hl_for_chi2_ensemble():
    nb = 8
    total = np.linspace(5e-3, 1e-1, nb)
    nu = np.linspace(3, 60, nb)
    var = 2.0 * total**2 / nu
    cov = np.diag(var)
    rng = np.random.default_rng(0)
    ens = np.stack([(total[b] / nu[b]) * rng.chisquare(nu[b], size=400) for b in range(nb)], axis=1)
    ks = bandpower_ks(ens, total, cov)
    assert ks["recommend"] == "hl"
    assert ks["gauss_rejected_bump"] is True
    assert ks["chi2_rejected_bump"] is False
    np.testing.assert_allclose(ks["nu_eff"], nu, rtol=0.2)


def test_bandpower_ks_recommends_gaussian_for_normal_ensemble():
    nb = 8
    total = np.linspace(5e-3, 1e-1, nb)
    var = (0.1 * total) ** 2
    cov = np.diag(var)
    rng = np.random.default_rng(1)
    ens = np.stack(
        [total[b] + np.sqrt(var[b]) * rng.standard_normal(400) for b in range(nb)], axis=1
    )
    ks = bandpower_ks(ens, total, cov)
    # At many effective modes the chi^2 and Gaussian shapes coincide, so chi^2 is not
    # materially better even if one bin happens to reject the Gaussian.
    assert ks["recommend"] == "gaussian"
    assert ks["hl_better_bump"] is False


def test_hl_is_rejected_where_undefined_and_starts_avoid_it():
    """Below the r where the model power turns negative, HL has log_prob -inf and the Gaussian
    likelihood stays finite; ``make_dithered_starts(log_prob=...)`` redraws only the starts
    that fall there."""
    from augr.likelihood.mle import make_dithered_starts

    sm, _inst, fid, _fid_vec, mc, _ells, _cl = _make_case(ell_max=50, delta_ell=8)
    r = list(sm.parameter_names).index("r")
    post = {}
    for kind in ("hl", "gaussian"):
        post[kind], *_ = posterior_from_cutsky_mc(mc, sm, fid, likelihood_kind=kind)
    u0 = post["hl"].fiducial_full[post["hl"].free_idx]
    assert list(post["hl"].free_names)[r] == "r"
    low = u0.at[r].add(-0.05)
    assert float(post["hl"].log_prob(low)) == -np.inf
    assert np.isfinite(float(post["gaussian"].log_prob(low)))
    assert np.isfinite(float(post["hl"].log_prob(u0.at[r].add(0.05))))

    dither = jnp.zeros_like(u0).at[r].set(0.022)
    key = jax.random.PRNGKey(0)
    plain = make_dithered_starts(u0, dither, 40, key)
    good = make_dithered_starts(u0, dither, 40, key, log_prob=post["hl"].log_prob)
    was_ok = np.array([np.isfinite(float(post["hl"].log_prob(x))) for x in plain])
    assert 0 < was_ok.sum() < 40
    assert all(np.isfinite(float(post["hl"].log_prob(x))) for x in good)
    assert np.array_equal(np.asarray(good)[was_ok], np.asarray(plain)[was_ok])
    with pytest.raises(ValueError, match="no start with a finite log_prob"):
        make_dithered_starts(low, 0.0 * dither, 1, key, log_prob=post["hl"].log_prob)


# --- Slow: hl_forecast_from_cutsky_mc with NUTS -----------------------------


@pytest.mark.slow
@pytest.mark.parametrize("seed", [0, 3, 4])
def test_hl_forecast_from_cutsky_mc_gates(seed):
    """Gaussian NUTS matches the Fisher sigma(r) (12%), HL is wider, HL NUTS matches the HL
    profile (20%), and the chains converge.

    R-hat(r) < 1.01 needs 4 x 2000 samples (2 x 500 fails for 5 of 16 seeds) and starts
    where HL is defined, whose boundary is ~1.1 sigma below the mode in r. Seeds 3 and 4
    fail to converge from unrestricted starts.
    """
    pytest.importorskip("blackjax")
    pytest.importorskip("optax")
    from augr.likelihood import hl_forecast_from_cutsky_mc

    # ell 2-50: few modes, so HL is non-Gaussian.
    _sm, _inst, _fid, _fid_vec, mc, ells, template_cl = _make_case(ell_max=50, delta_ell=8)
    res = hl_forecast_from_cutsky_mc(
        mc,
        template_ells=ells,
        template_cl=template_cl,
        f_sky=0.6,
        r_fid=R_FID,
        ell_min=2,
        ell_max=50,
        delta_ell=8,
        n_chains=4,
        num_warmup=500,
        num_samples=2000,
        n_starts_mle=4,
        profile=True,
        profile_n_grid=11,
        seed=seed,
    )
    np.testing.assert_allclose(res.sigma_r_gauss_nuts, res.sigma_r_gauss_fisher, rtol=0.12)
    assert res.sigma_r_hl_nuts > res.sigma_r_gauss_nuts
    assert res.sigma_r_hl_nuts > res.sigma_r_gauss_fisher
    np.testing.assert_allclose(res.sigma_r_hl_nuts, res.sigma_r_hl_profile, rtol=0.2)
    assert res.converged_gauss
    assert res.converged_hl
    assert res.ks["recommend"] == "hl"  # the synthetic ensemble is chi^2
