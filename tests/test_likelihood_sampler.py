"""NUTS tests of the HL and Gaussian bandpower posteriors (slow; ``[sampling]`` extra).

Sampling the Gaussian likelihood recovers the Fisher σ(r); sampling the Hamimeche-Lewis
likelihood gives a wider one at few modes. Measured at ell 2-50, f_sky 0.6, r_fid 0.01,
target acceptance 0.99: Gaussian within a few % of Fisher, HL 10-15% wider, < 1% divergences
(from the curved degeneracy of the foreground indices).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("blackjax")

from augr.config import DEFAULT_PRIORS, FIDUCIAL_BK15
from augr.fisher import FisherForecast
from augr.foregrounds import GaussianForegroundModel
from augr.instrument import Channel, Instrument, ScalarEfficiency
from augr.likelihood import (
    GaussianLikelihood,
    GaussianPrior,
    HLLikelihood,
    PositivityTransform,
    SignalSpectrumModel,
    chain_e_bfmi,
    chain_ess,
    chain_rhat,
    constrain,
    converged,
    diagnostics_summary,
    draw_fisher_init,
    draw_fisher_inits,
    make_log_posterior,
    marginal_sigma,
    run_nuts,
    run_nuts_chains,
)
from augr.signal import SignalModel, flatten_params
from augr.spectra import CMBSpectra

FIXED = ["T_dust"]
R_FID = 0.01
TARGET_ACCEPT = 0.99
NUM_WARMUP = 800
NUM_SAMPLES = 1500


@pytest.fixture(scope="module")
def forecast():
    eff = ScalarEfficiency(1.0, 1.0, 1.0, 1.0, 1.0)
    inst = Instrument(
        channels=(
            Channel(90.0, 500, 400.0, 30.0, efficiency=eff),
            Channel(150.0, 1000, 300.0, 20.0, efficiency=eff),
            Channel(220.0, 500, 500.0, 15.0, efficiency=eff),
        ),
        mission_duration_years=5.0,
        f_sky=0.6,
    )
    fid = {**FIDUCIAL_BK15, "r": R_FID}
    # Few modes (ell <= 50), so the HL likelihood widens σ(r) measurably.
    sm = SignalModel(
        inst, GaussianForegroundModel(), CMBSpectra(), ell_min=2, ell_max=50, delta_ell=8
    )
    return inst, sm, fid


def _sigma_r_nuts(likelihood, model, sm, inst, fid, key):
    """(σ(r), number of divergences, number of samples) from NUTS with unbounded parameters."""
    free_names = [n for n in sm.parameter_names if n not in FIXED]
    prior = GaussianPrior.from_priors(free_names, fid, DEFAULT_PRIORS)
    transform = PositivityTransform.from_names(free_names, positive_params=frozenset())
    post = make_log_posterior(model, likelihood, prior, transform, fiducial=fid, fixed=FIXED)

    ff = FisherForecast(sm, inst, fid, priors=DEFAULT_PRIORS, fixed_params=FIXED)
    fisher_cov = jnp.asarray(np.linalg.inv(np.asarray(ff.compute())))
    x_fid = post.fiducial_full[post.free_idx]

    k_init, k_run = jax.random.split(key)
    u0 = draw_fisher_init(x_fid, fisher_cov, transform, k_init, scale=1.0)
    positions, info = run_nuts(
        post.log_prob,
        u0,
        k_run,
        num_warmup=NUM_WARMUP,
        num_samples=NUM_SAMPLES,
        target_acceptance_rate=TARGET_ACCEPT,
    )
    constrained = constrain(positions, transform)
    return (
        marginal_sigma(constrained, post.free_names, "r"),
        int(jnp.sum(info.is_divergent)),
        positions.shape[0],
    )


@pytest.fixture(scope="module")
def sampled(forecast):
    inst, sm, fid = forecast
    model = SignalSpectrumModel(sm)
    fid_vec = flatten_params(fid, sm.parameter_names)

    ff = FisherForecast(sm, inst, fid, priors=DEFAULT_PRIORS, fixed_params=FIXED)
    sigma_fisher = float(ff.sigma("r"))

    gauss = GaussianLikelihood.from_forecast(sm, inst, fid_vec)
    hl = HLLikelihood.from_forecast(sm, inst, fid_vec)
    key_g, key_h = jax.random.split(jax.random.PRNGKey(0))
    sigma_g, div_g, n = _sigma_r_nuts(gauss, model, sm, inst, fid, key_g)
    sigma_h, div_h, _ = _sigma_r_nuts(hl, model, sm, inst, fid, key_h)
    return {
        "fisher": sigma_fisher,
        "gauss": sigma_g,
        "hl": sigma_h,
        "div_g": div_g,
        "div_h": div_h,
        "n": n,
    }


@pytest.mark.slow
def test_gaussian_nuts_recovers_fisher(sampled):
    np.testing.assert_allclose(sampled["gauss"], sampled["fisher"], rtol=0.12)


@pytest.mark.slow
def test_hl_nuts_wider_than_gaussian_and_fisher(sampled):
    # Measured ~14% wider than Gaussian NUTS and ~10% wider than Fisher; gate 5%.
    assert sampled["hl"] > sampled["gauss"] * 1.05
    assert sampled["hl"] > sampled["fisher"]


@pytest.mark.slow
def test_sampler_divergences_low(sampled):
    assert sampled["div_g"] < 0.05 * sampled["n"]
    assert sampled["div_h"] < 0.05 * sampled["n"]


# --- Multi-chain + convergence diagnostics ---------------------------------

NUM_CHAINS = 4
MC_WARMUP = 400
MC_SAMPLES = 600


@pytest.fixture(scope="module")
def multichain(forecast):
    """A 4-chain Gaussian-likelihood run for the convergence diagnostics.

    Chains start from independent Fisher-covariance draws (``draw_fisher_inits``, scale=1):
    spread over the posterior, as R-hat needs, but out of the foreground-index tails where
    NUTS freezes.
    """
    inst, sm, fid = forecast
    model = SignalSpectrumModel(sm)
    fid_vec = flatten_params(fid, sm.parameter_names)
    free_names = [n for n in sm.parameter_names if n not in FIXED]

    gauss = GaussianLikelihood.from_forecast(sm, inst, fid_vec)
    prior = GaussianPrior.from_priors(free_names, fid, DEFAULT_PRIORS)
    transform = PositivityTransform.from_names(free_names, positive_params=frozenset())
    post = make_log_posterior(model, gauss, prior, transform, fiducial=fid, fixed=FIXED)

    ff = FisherForecast(sm, inst, fid, priors=DEFAULT_PRIORS, fixed_params=FIXED)
    fisher_cov = jnp.asarray(np.linalg.inv(np.asarray(ff.compute())))
    x_fid = post.fiducial_full[post.free_idx]

    k_init, k_run = jax.random.split(jax.random.PRNGKey(1))
    u0 = draw_fisher_inits(x_fid, fisher_cov, transform, k_init, NUM_CHAINS)
    positions, info = run_nuts_chains(
        post.log_prob,
        u0,
        k_run,
        num_warmup=MC_WARMUP,
        num_samples=MC_SAMPLES,
        target_acceptance_rate=TARGET_ACCEPT,
    )
    diag = diagnostics_summary(positions, info, post.free_names)
    return positions, info, post.free_names, diag


@pytest.mark.slow
def test_multichain_shapes(multichain):
    positions, info, free_names, diag = multichain
    assert positions.shape == (NUM_CHAINS, MC_SAMPLES, len(free_names))
    assert info.energy.shape == (NUM_CHAINS, MC_SAMPLES)
    assert diag["n_chains"] == NUM_CHAINS
    assert diag["n_total"] == NUM_CHAINS * MC_SAMPLES


@pytest.mark.slow
def test_multichain_rhat_converged(multichain):
    # Looser limit on the weakly constrained foreground parameters, which mix slowly.
    _, _, _, diag = multichain
    assert diag["r_hat"]["r"] < 1.05
    assert diag["r_hat_max"] < 1.1


@pytest.mark.slow
def test_multichain_ess_healthy(multichain):
    _, _, _, diag = multichain
    assert diag["ess"]["r"] > 0.05 * diag["n_total"]


@pytest.mark.slow
def test_multichain_e_bfmi_healthy(multichain):
    # Betancourt's threshold is ~0.3; 0.2 allows for noise.
    _, _, _, diag = multichain
    assert len(diag["e_bfmi"]) == NUM_CHAINS
    assert diag["e_bfmi_min"] > 0.2


@pytest.mark.slow
def test_diagnostics_match_summary(multichain):
    positions, info, free_names, diag = multichain
    rhat = chain_rhat(positions)
    ess = chain_ess(positions)
    ebfmi = chain_e_bfmi(info.energy)
    assert rhat.shape == (len(free_names),)
    assert ess.shape == (len(free_names),)
    assert ebfmi.shape == (NUM_CHAINS,)
    np.testing.assert_allclose(float(jnp.max(rhat)), diag["r_hat_max"], rtol=1e-6)
    np.testing.assert_allclose(float(jnp.min(ebfmi)), diag["e_bfmi_min"], rtol=1e-6)


@pytest.mark.slow
def test_converged_gate(multichain):
    # The Gaussian run passes; a frozen chain, divergences and an unmixed r each fail.
    _, _, _, diag = multichain
    assert converged(diag) is True
    frozen = {**diag, "e_bfmi_min": float("nan")}
    assert converged(frozen) is False
    diverging = {**diag, "n_divergent": diag["n_total"]}
    assert converged(diverging) is False
    stuck_r = {**diag, "r_hat": {**diag["r_hat"], "r": 1.5}}
    assert converged(stuck_r) is False
