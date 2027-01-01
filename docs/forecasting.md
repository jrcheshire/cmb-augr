# Fisher forecasts

From an instrument and a foreground model to σ(r), the bias on r from an incomplete model, and
forecasts that start from measured bandpower windows, external noise or a simulated covariance. A
complete first example is in [getting_started.md](getting_started.md#a-first-forecast).

## The signal model

`SignalModel(instrument, foreground_model, cmb_spectra, ...)` predicts every auto- and cross-spectrum
of the channels in bandpowers, and differentiates them with respect to the parameters.

| argument | default | |
|---|---|---|
| `ell_min`, `ell_max` | 2, 300 | the built-in spectra stop at ℓ = 500 |
| `delta_ell`, `ell_per_bin_below` | 35, 30 | bin width, and the multipole below which every ℓ is its own bin |
| `ell_bins` | | explicit bin edges, overriding the two above |
| `delensed_bb`, `delensed_bb_ells` | | a residual lensing spectrum, replacing `A_lens`; must cover `[ell_min, ell_max]` |
| `bandpower_window`, `bandpower_window_ells` | | measured windows, [below](#measured-bandpower-windows) |

## The forecast

`FisherForecast(signal, instrument, fiducial, priors=None, fixed_params=None)`:

| method | returns |
|---|---|
| `sigma("r")` | the marginalized 1σ error |
| `sigma_conditional("r")` | the error with every other parameter known |
| `marginalized_2d("r", "A_lens")` | the 2D covariance of two parameters |
| `fisher_matrix`, `inverse`, `free_parameter_names` | the matrices and their ordering |
| `summary(name)` | a text report |

The covariance is Gaussian (the Knox formula over all cross-spectra), evaluated at the fiducial. Two
warnings in `summary()` deserve attention:

- **Few modes per bin** (below 10). At the lowest multipoles the bandpowers are not Gaussian. See
  [likelihoods.md](likelihoods.md) for a posterior that accounts for it.
- **A negative eigenvalue of the normalized Fisher matrix**, which means the covariance solve failed.
  A large condition number alone only says that some parameters are nearly degenerate.

## Bias from an incomplete model

If the sky is more complicated than the fit, r is biased. To first order the bias is
`(F + Λ)⁻¹ Jᵀ C⁻¹ ΔD`, with Λ the priors and ΔD the difference between the true and the fitted spectra
(Stompor+ 2016, arXiv:1609.03807; Amara & Refregier 2008, arXiv:0710.5171).

```python
from augr.config import DEFAULT_FIXED, DEFAULT_PRIORS, FIDUCIAL_BK15, FIDUCIAL_MOMENT, simple_probe
from augr.fisher import FisherForecast
from augr.foregrounds import GaussianForegroundModel, MomentExpansionModel
from augr.signal import SignalModel
from augr.spectra import CMBSpectra

inst, cmb = simple_probe(), CMBSpectra()
fit = SignalModel(inst, GaussianForegroundModel(), cmb)
ff = FisherForecast(fit, inst, dict(FIDUCIAL_BK15), priors=DEFAULT_PRIORS, fixed_params=DEFAULT_FIXED)

truth = SignalModel(inst, MomentExpansionModel(), cmb)           # same channels and bins
bias = ff.bias_from_truth_model(truth, {**FIDUCIAL_MOMENT, "omega_d_beta": 0.01})
print(bias["r"] / ff.sigma("r"))
```

`parameter_bias(delta_d)` takes ΔD directly. The linear formula holds while the shifts are at most a few
σ. Beyond that use `bias_from_truth_model_iterative` or `parameter_bias_iterative`, which re-evaluate the
derivatives at each step and warn if they do not converge.

## After component separation

When foregrounds have been removed at the map level, the data are one cleaned map: its noise spectrum
and a template of the foreground residual. `augr.forecast.forecast_from_spectra` runs the forecast from
those spectra, wherever they come from:

```python
import numpy as np
from augr.forecast import forecast_from_spectra

ells = np.arange(2, 181)
noise = np.full(ells.size, 1e-7)                                  # μK², beam divided out
residual = 2e-10 * (ells / 80.0) ** -2.4                          # foreground residual, μK²

result = forecast_from_spectra(
    nl_ells=ells, nl_post=noise, template_ells=ells, template_cl=residual, f_sky=0.6,
)
print(result.sigma_r_baseline, result.delta_r)   # residual ignored in the fit: error and bias
print(result.sigma_r_flat)                       # residual amplitude free
print(result.sigma_r_gauss)                      # residual amplitude with a 0.3 prior (a_res_prior)
```

Both spectra must have the beam divided out. The same forecast can be assembled from its parts:
`config.cleaned_map_instrument(f_sky)`, `NullForegroundModel` or `ResidualTemplateForegroundModel`, and
`FisherForecast(..., external_noise_bb=noise)`, where the noise has shape `(n_channels, n_ells)` on
`signal.ells`. `cleaned_map_instrument` refuses to run without external noise.

To produce these spectra with augr, see [component_separation.md](component_separation.md).

## External covariance

`FisherForecast(..., external_covariance=C)` replaces the Gaussian covariance by any
`(n_data, n_data)` matrix in the order of the [data vector](conventions.md#binning-and-the-data-vector),
for example from `covariance.mc_bandpower_covariance(bandpowers)`. That function applies the Hartlap
factor, so the inverse is unbiased, and needs more than `n_data + 2` simulations.
It cannot be combined with `external_noise_bb`.

## Measured bandpower windows

Released bandpowers come with window functions: how each bin responds to each multipole after the mask,
filtering and beam. Passing them to `SignalModel` replaces augr's own binning.

- One window for all spectra: an array of shape `(n_bins, n_ells)`.
- One per cross-spectrum: a dictionary `{(i, j): window}` with every pair present.

```python
from augr.bandpower_windows import load_bandpower_window_set

ells_w, windows = load_bandpower_window_set("windows/")      # files named bpwf_<i>_<j>.npy
signal = SignalModel(inst, fg_model, cmb, bandpower_window=windows, bandpower_window_ells=ells_w)
```

`load_bandpower_window` reads a single window. Accepted files: `.npy`, `.csv`, `.dat` or `.txt` with ℓ
in the first column and one column per bin, or `.npz` with arrays `ells` and `window`. For a whole set,
either a directory as above or one `.npz` with `ells`, `window` of shape `(n_pairs, n_bins, n_ells)`, and
`freq_pairs`.

With measured windows:

- They are used as given, without normalization.
- Bins may overlap, so the covariance couples them and is solved as one matrix.
- The noise must be supplied (`external_noise_bb` or `external_covariance`), because the windows already
  contain the beam.
- `bin_edges` is `None`. Use `bin_centers`, and `bandpower_window_for(i, j)` for a pair's window.

Windows assume a statistically isotropic sky and an axisymmetric beam.
