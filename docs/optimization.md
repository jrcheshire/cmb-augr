# Instrument optimization

σ(r) is a differentiable function of the instrument, so designs can be optimized by gradient. Two levels
of realism share the same tools: an analytic forecast that takes milliseconds to seconds, and a
forecast through simulated, cleaned maps.

## Channels and telescopes

```python
import jax
import jax.numpy as jnp
from augr.config import DEFAULT_FIXED, DEFAULT_PRIORS, FIDUCIAL_BK15
from augr.foregrounds import GaussianForegroundModel
from augr.optimize import make_optimization_context, sigma_r_from_channels, sigma_r_from_design
from augr.spectra import CMBSpectra
from augr.telescope import probe_design, to_instrument

inst = to_instrument(probe_design())
ctx = make_optimization_context(inst, GaussianForegroundModel(), CMBSpectra(), dict(FIDUCIAL_BK15),
                                priors=DEFAULT_PRIORS, fixed_params=DEFAULT_FIXED)

# detector counts, NETs, beams, efficiencies per channel
grad_ndet = jax.grad(sigma_r_from_channels)(ctx.n_det, ctx.net, ctx.beam, ctx.eta, ctx)

# aperture, focal ratio, focal-plane diameter, area fractions per pixel group
groups = ((30.0, 40.0), (85.0, 150.0), (220.0, 340.0))
area = jnp.full(3, 1 / 3)
grad_area = jax.grad(sigma_r_from_design, argnums=3)(1.5, 2.0, 0.4, area, ctx, groups, eta_total=0.6)
```

- The context fixes the band centres, bins and parameters. Detector counts are real numbers here; round
  them afterwards.
- `sigma_r_from_channels` agrees with `FisherForecast.sigma` for the same instrument, if given the same
  mission length, sky fraction and 1/f noise. Its defaults are 5 years and 0.7, **not** the instrument's.
- `sigma_r_from_design` derives counts, beams and NETs as in
  [instruments.md](instruments.md#telescope-designs). Pass `thermal` and `extra_loading` to match a design;
  by default there is no Galactic loading.
- `depth_f_sky=1.0` spreads the integration time over the full sky while `f_sky` counts the modes.

More detectors and larger apertures always help, so an unconstrained optimization runs away. Fix a budget,
with a softmax over area fractions or a cost penalty.

## Scans

`augr.sweep` evaluates one argument on a grid in a single call:

```python
from augr.sweep import vmap_design

f = vmap_design("aperture_m", eta_total=0.6)
sigmas = f(jnp.linspace(1.0, 3.0, 5), 2.0, 0.4, area, ctx, groups)
```

`sigma_r_over_aperture`, `sigma_r_over_net` and similar are ready-made. Arrays passed by keyword must be
bound in `vmap_design` / `vmap_channels`, as above, or they are scanned too.

## Delensing that follows the design

With `delens="recompute"` the residual lensing is computed from each design's own noise:

```python
from augr.delensing import load_lensing_spectra

fiducial = {k: v for k, v in FIDUCIAL_BK15.items() if k != "A_lens"}
ctx_d = make_optimization_context(
    inst, GaussianForegroundModel(), CMBSpectra(), fiducial,
    priors=DEFAULT_PRIORS, fixed_params=DEFAULT_FIXED,
    delens="recompute", lensing_spectra=load_lensing_spectra(), delens_l_max_qe=1000,
)
```

`delens="linearized"` computes the derivative of the residual once and is then nearly free, but accurate to
first order only. The reconstruction uses white noise; the channels' 1/f noise does not enter it. Settings:
[delensing.md](delensing.md); cost: [performance.md](performance.md).

## Sharing a focal plane between bands

`allocation.grouped_allocation(instrument, groups)` keeps the detector ratios inside each group of bands
and makes the groups' shares free, through a softmax. Total focal-plane area is conserved (or the detector
count, `constraint="detectors"`). `band_params(alloc, logits, aperture_m)` returns frequencies, beams and
noise powers for the map-based functions.

`design_packing.PackingDesignSpec` maps an unconstrained vector to aperture, focal ratio, area fractions and
mission length, for a fixed focal plane.

## Through simulated maps

`optimize_mapbased.sigma_r_from_noise_design` and `sigma_r_from_beam_design` differentiate the whole chain:
simulated skies, cleaning, masked spectra, covariance, σ(r). They need a simulation context from
`make_cutsky_mc_context` ([cut_sky.md](cut_sky.md#the-simulation-ensemble)) and an optimization context for the
cleaned map. `eig.design_objective` and `eig.physical_design_objective` add

- a budget (`cost_model`, `budget`);
- the bias on r from foreground residuals, in quadrature with its error (`bias_w=1.0` gives the total
  error). **Without it the optimizer accepts any bias.** With it, `objective` is ignored and the total error on r is
  used. `bias_residual` chooses which residual counts;
- design-dependent delensing (`delens=DelensCoupling.build(...)`, with the same residual in the optimization context);
- the sky coverage, through a differentiable `mask`.

Practical rules:

- The gradient comes from a finite set of simulations and is noisy. Check its scatter between seeds before
  using it. `scripts/mapbased_grad_characterization.py` measures it.
- On one fixed set of simulations an optimizer fits their noise.
  `design_opt.stochastic_design_descent` draws new ones as it goes and selects the design on a separate set.
- **Do not fit a residual template made from the same simulations that define the bias.** The fit then
  absorbs the residual exactly and every design appears unbiased.

`examples/eig_design_demo.py` is a small, complete optimization under a budget.

## Information gain

`augr.eig` also provides the expected information gain about r. For a Gaussian likelihood it is
`−log σ(r)` plus a constant, so the best design is the one with the smallest σ(r).
`gaussian_eig_from_external_cov` measures the information on all parameters together.
`hl_eig_from_external_cov` uses the Hamimeche-Lewis likelihood. It has no gradient, and raises when its
parameter grid is too coarse for the covariance or its prior on r reaches negative bandpowers.

`augr.active_subspace` finds the few combinations of design parameters that matter, from gradients at many
designs.
