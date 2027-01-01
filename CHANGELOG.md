# Changelog

## 0.3.0 (2027-01-01)

Results that change relative to 0.2.0 are marked **results**.

### Added
- `augr.pseudo_cl` (NaMaster) and `augr.pseudo_cl_jax` (JAX) MASTER estimators; the mask can be a differentiable design
  parameter.
- Exact bandpower window of the masked Wiener filter, a preconditioner, convergence checks on every solve, and a dense
  direct solver.
- Delensing inside the map-based design gradient, and the bias on r from foreground residuals as part of the objective
  (`bias_w`), split by sky component on request.
- Closed-form Wigner 3j tables and a sampled L grid for full-sky delensing, which is now the default inside the
  optimization functions. Delensing and simulation ensembles can be split over several devices.
- cMILC inside differentiated simulations; weights fitted on the analysis mask; random calibration errors per band.
- Localized cleaning with a minimum number of modes per patch (`localization_min_modes`).
- GNILC with a differentiable mode selection (`selection="smooth"`) and with the CMB removed (`deproject_cmb`).
- PySM skies with anomalous microwave emission and CO lines.
- Separate sky fractions for depth and mode count in `optimize` and `eig` (`depth_f_sky`).
- `bandpower_windows.unbin_bandpower_template` and `ResidualTemplateForegroundModel.from_bandpowers`.
- Documentation in `docs/`, and `examples/`.

### Changed
- JAX ≥ 0.12.1 and, for the `masking` extra, jaxht ≥ 0.8.2 with its compiled CPU kernels.
- Spherical harmonic transforms use jht on a CPU as well as on a GPU. The `compsep` extra installs it instead of ducc0, which
  remains selectable if installed.
- The CAMB spectra are part of the package (`augr/data/`), so an installed copy works without the repository.
- **Results:** the per-bin Fisher matrix is computed from the channel covariance. σ(r) moves by about 0.1% for a PICO-like
  instrument; errors on foreground moments and decorrelation were wrong by factors of 2 to 3.
- **Results:** `pico_like` uses PICO's published array NETs. It was 1.8 times too deep.
- The NILC ridge is relative to each channel's own variance.
- `ForecastConfig` refuses `f_sky < 1` on the full-sky path without a mask or hit map.

### Fixed
- **Results:** the delensing iteration lowered the lensing in its own filters only up to ℓ = 300, which left the residual
  1.3 to 1.8 times too high for sensitive instruments.
- **Results:** full-sky EE, EB and TB reconstruction used one of its two maps beyond `l_max_qe`. Their noise was too low, and
  the residual lensing of `pico_like` 12 to 13% too low at `l_max_qe` of 1000 to 1500. The effect is smaller at 3000.
- **Results:** the lensing B-mode template was 8 to 10% too low at ℓ ≤ 300.
- **Results:** flat-sky reconstruction noise used modes below its minimum multipole, and the TE estimator an approximate
  filter that could turn negative.
- Gradients through design-dependent delensing were NaN for bands with large beams.
- Maximum-likelihood and profile fits stopped before converging on foreground posteriors.
- Hamimeche-Lewis chains could start where the likelihood is undefined and never move.
- The Hamimeche-Lewis information gain raises when its grid or prior does not suit the covariance.
- **Results:** simulations with consecutive seeds shared random numbers: the E modes of one and the B modes of the next, and
  parts of random foregrounds. Every draw now has its own stream, so an ensemble at a given seed differs from earlier versions.
- **Results:** `so_like` used the Simons Observatory's temperature depths as polarization depths, and was √2 too deep. Its
  beams now follow the same table.
- **Results:** `MultiPatchFisher` counted priors on shared parameters once per patch.
- `CMBSpectra.generate_with_camb` gave a lensing spectrum 8 to 10% too low.
- A masked Wiener solve that ends in NaN is reported as unconverged, and a cut-sky forecast with too few simulations for its
  bins stops before running them.
- `compute_profile_sigma` works with a single free parameter.
- `FisherForecast.summary()` reports the right number of modes for measured bandpower windows.

### Removed
- The quickstart notebook; see `examples/quickstart.py`.

## 0.2.0 (2026-07-12)

- Map-based component separation: NILC, constrained moment ILC and GNILC residual templates, simulated skies with
  bandpasses and 1/f noise, and the `pipeline.run_forecast` driver.
- Masked Wiener B-mode estimator and simulated cut-sky covariances.
- `augr.likelihood`: Gaussian and Hamimeche-Lewis posteriors, NUTS, maximum-likelihood and profile fits; `augr.sbc`
  coverage tests.
- Differentiable quadratic-estimator delensing; map-based design gradients, information gain, a cost model, active
  subspaces, and a horn-packing design vector.
- Galactic optical loading, on by default in `probe_design` and `flagship_design`.
- `ResidualTemplateForegroundModel` and `CompositeForegroundModel`. `SignalModel(residual_template_cl=...)` is deprecated.
- Linear and iterative parameter bias; measured bandpower windows; `augr.parallel` and `augr.sweep`.
- Fixed: full-sky polarization reconstruction noise (sign error in a Wigner 3j recursion), and a bias of up to 20% in σ
  from discarding eigenvalues of the covariance.

## 0.1.0 (2026-05-04)

First public release: telescope and instrument models, parametric and moment-expansion foregrounds, Fisher forecasts over
sky patches, iterative delensing, differentiable σ(r), and L2 and South Pole scan strategy.
