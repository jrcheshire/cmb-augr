"""Likelihoods and samplers over binned cross-spectra.

Three structural Protocols (``SpectrumModel``, ``Likelihood``, ``Prior``) and one carrier
(:class:`BinnedSpectra`) connect a forward model to a log-posterior. The package provides the
Hamimeche-Lewis, Gaussian/Knox and MC-calibrated likelihoods, a Gaussian prior with a positivity
bijector, the posterior assembler, an L-BFGS MLE, profile-likelihood widths and a NUTS sampler.

The MLE, profile and NUTS functions need the ``[sampling]`` extra (optax, blackjax), which they
import when called; everything else works without it. See ``docs/likelihoods.md``.
"""

from __future__ import annotations

from augr.likelihood.from_cutsky import (
    CutskyHLForecast,
    build_cutsky_signal_model,
    build_likelihood,
    hl_forecast_from_cutsky_mc,
    posterior_from_cutsky_mc,
)
from augr.likelihood.gaussian import GaussianLikelihood
from augr.likelihood.hl import HLLikelihood, hamimeche_lewis_likelihood
from augr.likelihood.mc_calibrated import MCCalibratedLikelihood, bandpower_ks
from augr.likelihood.mle import (
    MLEResult,
    MLESearchResult,
    make_dithered_starts,
    run_mle,
    run_mle_search,
)
from augr.likelihood.nuts import (
    chain_e_bfmi,
    chain_ess,
    chain_rhat,
    constrain,
    converged,
    diagnostics_summary,
    draw_fisher_init,
    draw_fisher_inits,
    marginal_sigma,
    run_nuts,
    run_nuts_chains,
)
from augr.likelihood.ordering import (
    SpectrumLayout,
    matrices_to_spectra,
    spectra_to_matrices,
)
from augr.likelihood.posterior import Posterior, make_log_posterior
from augr.likelihood.prior import (
    DEFAULT_POSITIVE_PARAMS,
    GaussianPrior,
    PositivityTransform,
)
from augr.likelihood.profile import (
    FisherAtMLE,
    compute_fisher_at_mle,
    compute_profile_sigma,
)
from augr.likelihood.protocols import (
    BinnedSpectra,
    Likelihood,
    Prior,
    SignalSpectrumModel,
    SpectrumModel,
)

__all__ = [
    "DEFAULT_POSITIVE_PARAMS",
    "BinnedSpectra",
    "CutskyHLForecast",
    "FisherAtMLE",
    "GaussianLikelihood",
    "GaussianPrior",
    "HLLikelihood",
    "Likelihood",
    "MCCalibratedLikelihood",
    "MLEResult",
    "MLESearchResult",
    "PositivityTransform",
    "Posterior",
    "Prior",
    "SignalSpectrumModel",
    "SpectrumLayout",
    "SpectrumModel",
    "bandpower_ks",
    "build_cutsky_signal_model",
    "build_likelihood",
    "chain_e_bfmi",
    "chain_ess",
    "chain_rhat",
    "compute_fisher_at_mle",
    "compute_profile_sigma",
    "constrain",
    "converged",
    "diagnostics_summary",
    "draw_fisher_init",
    "draw_fisher_inits",
    "hamimeche_lewis_likelihood",
    "hl_forecast_from_cutsky_mc",
    "make_dithered_starts",
    "make_log_posterior",
    "marginal_sigma",
    "matrices_to_spectra",
    "posterior_from_cutsky_mc",
    "run_mle",
    "run_mle_search",
    "run_nuts",
    "run_nuts_chains",
    "spectra_to_matrices",
]
