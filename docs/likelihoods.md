# Posteriors beyond Fisher

With few modes per bin, bandpowers follow a skewed distribution, and the Gaussian forecast does not
describe the posterior of r exactly. `augr.likelihood` evaluates the Gaussian and the Hamimeche-Lewis
likelihoods (arXiv:0801.0554) for the same forecast and samples them. Needs the `sampling` extra.

## From an analytic forecast

```python
import jax
import jax.numpy as jnp
import numpy as np
from augr.config import DEFAULT_PRIORS_POST_COMPSEP, FIDUCIAL_BK15, cleaned_map_instrument
from augr.fisher import FisherForecast
from augr.foregrounds import ResidualTemplateForegroundModel
from augr.likelihood import (
    GaussianPrior, HLLikelihood, PositivityTransform, SignalSpectrumModel, constrain, diagnostics_summary,
    converged, draw_fisher_inits, make_log_posterior, marginal_sigma, run_nuts_chains,
)
from augr.signal import SignalModel
from augr.spectra import CMBSpectra

ells = np.arange(2, 51)
inst = cleaned_map_instrument(f_sky=0.6)
residual = ResidualTemplateForegroundModel(2e-10 * (ells / 80.0) ** -2.4, ells)
signal = SignalModel(inst, residual, CMBSpectra(), ell_min=2, ell_max=50, delta_ell=10)
noise = jnp.full((1, signal.ells.size), 1e-6)

fiducial, priors = dict(FIDUCIAL_BK15), {"A_lens": 0.1, **DEFAULT_PRIORS_POST_COMPSEP}
ff = FisherForecast(signal, inst, fiducial, priors=priors, external_noise_bb=noise)
names = ff.free_parameter_names

full = jnp.array([fiducial[n] for n in signal.parameter_names])
total = signal.data_vector(full) + signal.bin_matrix @ noise[0]
counts = 0.6 * np.array([sum(2 * l + 1 for l in range(lo, hi + 1)) for lo, hi in signal.bin_edges])
likelihood = HLLikelihood.from_external(signal, full, total, jnp.diag(2 * total**2 / counts))

identity = PositivityTransform.from_names(names, positive_params=frozenset())
post = make_log_posterior(SignalSpectrumModel(signal), likelihood,
                          GaussianPrior.from_priors(names, fiducial, priors), identity, fiducial=fiducial)

key0, key1 = jax.random.split(jax.random.PRNGKey(0))
starts = draw_fisher_inits(post.fiducial_unconstrained(identity), ff.inverse, identity, key0, 4)
```

`HLLikelihood.from_forecast(signal, inst, params)` builds the likelihood of a multi-frequency forecast
directly from the instrument. Replace `HLLikelihood` by `GaussianLikelihood` for the Gaussian one; its
posterior width should match `FisherForecast`.

`examples/sample_sigma_r.py` is the complete version, with sampling and diagnostics, for a
multi-frequency forecast.

## From simulated maps

`hl_forecast_from_cutsky_mc(mc, template_ells=..., template_cl=..., f_sky=...)` takes the ensemble of a
[cut-sky forecast](cut_sky.md) and returns the Fisher, Gaussian and Hamimeche-Lewis errors, the profile
likelihood width, and convergence diagnostics. `examples/cutsky_posterior.py` runs it end to end.

It also tests, bin by bin, whether the simulated bandpowers follow the distribution each likelihood
assumes (`bandpower_ks`). `MCCalibratedLikelihood`, an offset-lognormal fitted to the ensemble, is the
alternative when neither does.

## Sampling and maximizing

- **Start away from the fiducial point.** The data are the model at the fiducial. With two or more bands the
  gradient of the Hamimeche-Lewis likelihood is undefined there, and its second derivative is wrong even for one. `draw_fisher_inits` draws starting points from the Fisher
  covariance. Keep `scale=1`: with wider starts, chains can freeze in the tails.
- **Starting points must have a finite posterior.** About 1σ below its mode in r, the Hamimeche-Lewis
  likelihood has a region where it is undefined, and a chain cannot leave it. Pass `log_prob=` to
  `make_dithered_starts`, which redraws such points.
- **Check `converged(diagnostics_summary(...))`** before quoting a width. It requires R-hat below 1.01 for r,
  an energy diagnostic (E-BFMI) above 0.3 in every chain, and few divergences.
- **Pass `scale=` to `run_mle` and `run_mle_search`**, the square roots of the Fisher variances. Parameter
  widths differ by a factor of a thousand, and without it the search stops short of the maximum.
- `compute_profile_sigma` gives the profile-likelihood width without sampling. It needs at least two free parameters. The curvature at the maximum
  (`compute_fisher_at_mle`) works for the Gaussian likelihood only.

## Coverage

`augr.sbc` measures how often the interval on r contains the true value, over many simulated data sets.
`scripts/validate_hl_coverage.py` does this with exact chi-squared bandpowers and
`scripts/validate_hl_coverage_mc.py` with simulated maps.
