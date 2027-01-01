# augr

![](./assets/logo.png)

augr forecasts how well a CMB polarization experiment can measure primordial B modes, as the error on the
tensor-to-scalar ratio *r*. It starts from a physical description of the instrument (aperture, focal plane,
detectors, temperatures), accounts for Galactic foregrounds and gravitational lensing, and is differentiable in JAX
from end to end, so instruments can be optimized by gradient.

- **Instruments:** telescope geometry and photon noise to per-band sensitivity, or presets for PICO, LiteBIRD,
  Simons Observatory and CMB-S4.
- **Foregrounds:** parametric dust and synchrotron, spatially varying spectra, sky patches, or your own model.
- **Delensing:** quadratic-estimator reconstruction from the instrument's own noise, flat-sky or full-sky.
- **Component separation:** simulated multi-frequency skies cleaned with NILC or constrained moment ILC, on the full
  sky or behind a mask.
- **Statistics:** Fisher errors, bias from foregrounds the fit does not describe, and non-Gaussian posteriors.
- **Optimization:** gradients of σ(r) in detector counts, band allocation, aperture and sky coverage.
- **Scan strategy:** hit maps and crosslinking for L2 and the South Pole.

## Install

```bash
pip install cmb-augr                        # import augr
pip install "cmb-augr[compsep,masking]"     # + simulated maps and component separation
```

Python ≥ 3.12 and JAX ≥ 0.12.1. For development use [pixi](https://pixi.sh): see
[getting started](docs/getting_started.md#install).

## A first forecast

```python
from augr.config import DEFAULT_FIXED, DEFAULT_PRIORS, FIDUCIAL_BK15
from augr.fisher import FisherForecast
from augr.foregrounds import GaussianForegroundModel
from augr.signal import SignalModel
from augr.spectra import CMBSpectra
from augr.telescope import probe_design, to_instrument

inst = to_instrument(probe_design(aperture_m=1.5))
signal = SignalModel(inst, GaussianForegroundModel(), CMBSpectra())
ff = FisherForecast(signal, inst, {**FIDUCIAL_BK15, "A_lens": 0.27},   # 73% delensing
                    priors=DEFAULT_PRIORS, fixed_params=DEFAULT_FIXED)
print(f"sigma(r) = {ff.sigma('r'):.1e}")
```

More in [examples/](examples), starting with `quickstart.py`.

## Documentation

- [Getting started](docs/getting_started.md): install, a first forecast, gradients, tests
- [Conventions](docs/conventions.md): units, parameters, binning, noise, sky fraction
- [Instruments](docs/instruments.md): presets, telescope designs, loading, bandpasses, cost
- [Foregrounds](docs/foregrounds.md): models, custom models, sky patches
- [Fisher forecasts](docs/forecasting.md): errors, bias, measured bandpower windows, external noise
- [Delensing](docs/delensing.md)
- [Component separation](docs/component_separation.md): simulations, cleaners, residual templates
- [The cut sky](docs/cut_sky.md): masked spectra and simulated covariances
- [Posteriors beyond Fisher](docs/likelihoods.md)
- [Instrument optimization](docs/optimization.md)
- [Scan strategy](docs/scan_strategy.md)
- [Performance](docs/performance.md): cost, parallelism, environment variables
- [Validation](docs/validation.md): what is checked against what
- [Architecture](docs/architecture.md): modules and numerical methods
- [References](docs/references.md) and [changelog](CHANGELOG.md)

## Scope

Forecasts are for B modes and *r*. Foreground models are Gaussian or PySM simulations, and the default designs are
deliberately conservative. Time-ordered data, beam systematics and scan-synchronous effects are not simulated.

## Citing and license

Cite augr with the metadata in [CITATION.cff](CITATION.cff). BSD 3-Clause license ([LICENSE](LICENSE)).
