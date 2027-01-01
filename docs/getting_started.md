# Getting started

Install, a first forecast, and running the tests. Parameter names, units and noise conventions
are in [conventions.md](conventions.md).

## Install

augr needs Python ≥ 3.12 and JAX ≥ 0.12.1. The distribution is `cmb-augr`, the import name `augr`.

```bash
pip install cmb-augr
```

The base install covers the analytic forecasts: instruments, parametric foregrounds, Fisher,
delensing, optimization and scan strategy. Optional features need extras:

| extra | installs | for |
|---|---|---|
| `compsep` | jaxht with its compiled CPU kernels, pysm3 | map-based component separation and simulated skies |
| `masking` | jaxht with its compiled CPU kernels | cut-sky estimators on maps of your own |
| `sampling` | blackjax, optax | NUTS, maximum-likelihood and profile fits, design descent |
| `broom` | cmbroom, pyyaml | the driver for the external BROOM pipeline |
| `camb` | camb | regenerating the CMB spectra |
| `dev` | pytest, pywigxjpf, ducc0 | tests |

jaxht has compiled kernels for Linux and for Apple silicon Macs. Elsewhere it runs as plain JAX, with the same results
but several times slower.

**PySM from pip on a Mac** can stop with `OMP: Error #15`, because healpy and numba each load their own OpenMP library. Set
`NUMBA_THREADING_LAYER=workqueue` before starting Python. The pixi environment does not have this problem.

NaMaster (`pymaster`), used by `augr.pseudo_cl`, is easiest to install from conda-forge.

From a checkout, [pixi](https://pixi.sh) installs everything above at locked versions:

```bash
git clone https://github.com/jrcheshire/cmb-augr && cd cmb-augr
pixi install
pixi run python examples/quickstart.py
```

`pixi run -e gpu ...` uses the CUDA environment (linux-aarch64 only). On linux-aarch64 the default
environment leaves out camb, NaMaster, BROOM and pywigxjpf, which have no builds there.

Importing `augr` turns on JAX's 64-bit mode for the whole process.

## A first forecast

```python
from augr.config import DEFAULT_FIXED, DEFAULT_PRIORS, FIDUCIAL_BK15
from augr.fisher import FisherForecast
from augr.foregrounds import GaussianForegroundModel
from augr.signal import SignalModel
from augr.spectra import CMBSpectra
from augr.telescope import probe_design, to_instrument

inst = to_instrument(probe_design())      # aperture, focal plane, temperatures -> channels
signal = SignalModel(inst, GaussianForegroundModel(), CMBSpectra(), ell_min=2, ell_max=300)

ff = FisherForecast(
    signal, inst,
    {**FIDUCIAL_BK15, "A_lens": 0.27},    # 73% of the lensing B-mode power removed
    priors=DEFAULT_PRIORS,                # 1 sigma Gaussian widths, by parameter name
    fixed_params=DEFAULT_FIXED,
)
print(ff.sigma("r"))                      # marginalized over foregrounds and lensing
print(ff.summary("probe"))                # channels, parameters, conditioning warnings
```

The three ingredients are independent and can be swapped:

- **The instrument**: a preset (`augr.config.pico_like()`, `litebird_like()`, ...), a telescope
  design as above, or your own list of `Channel`s. See [instruments.md](instruments.md).
- **The foregrounds**: dust and synchrotron with uniform or spatially varying spectra, or your own
  class. See [foregrounds.md](foregrounds.md).
- **The lensing**: an amplitude `A_lens`, as here, or the residual computed from the instrument's
  own noise. See [delensing.md](delensing.md).

`examples/quickstart.py` continues from here: presets, delensing, multipole range, sky patches and
gradients.

## Gradients

σ(r) is differentiable in the instrument, from detector counts to telescope geometry:

```python
import jax
from augr.optimize import make_optimization_context, sigma_r_from_channels

ctx = make_optimization_context(
    inst, GaussianForegroundModel(), CMBSpectra(), dict(FIDUCIAL_BK15),
    priors=DEFAULT_PRIORS, fixed_params=DEFAULT_FIXED,
)
d_sigma_d_ndet = jax.grad(sigma_r_from_channels)(ctx.n_det, ctx.net, ctx.beam, ctx.eta, ctx)
```

See [optimization.md](optimization.md).

## Tests

```bash
pixi run test                              # the fast tests, as in CI
pixi run test-slow                         # full-sky delensing, Monte Carlo and PySM tests
pixi run pytest tests/test_fisher.py -v    # one file
pixi run lint
```

`pixi run test` uses up to 8 processes, each with single-threaded linear algebra. The slow tests
download PySM sky templates on first use; `pixi run python scripts/fetch_pysm_templates.py` fetches
them ahead of time. What the tests compare against: [validation.md](validation.md).
