# Architecture

How the modules fit together, and the numerical choices a contributor should know.

## Two routes to σ(r)

    telescope ─► instrument ─► signal + foregrounds + spectra ─► covariance ─► fisher          analytic
                     │                     ▲
                     └──► delensing ───────┘

    compsep_sims ─► nilc / cmilc ─► nilc_forecast ─► forecast ─► fisher                        map-based, full sky
                                └─► masking, pseudo_cl ─► spectrum_stages ─► fisher, likelihood     map-based, cut sky

`pipeline.run_forecast` drives the map-based route. `optimize`, `optimize_mapbased` and `eig` wrap each route as a
differentiable function of the instrument.

| module | contents |
|---|---|
| `config` | fiducial parameters, priors, instrument presets |
| `telescope`, `loading`, `cost` | optics, packing and photon noise; Galactic loading; cost model |
| `instrument`, `bandpass`, `units` | channels and noise spectra; bandpasses; SEDs and unit conversion |
| `foregrounds`, `multipatch`, `sky_patches` | foreground models; joint fits over patches |
| `spectra`, `signal` | CMB spectra; binned data vector and its derivatives |
| `covariance`, `fisher`, `forecast` | bandpower covariance; constraints and bias; cleaned-map forecasts |
| `bandpower_windows` | loading window functions, un-binning templates |
| `delensing`, `delensing_fullsky_jax` | reconstruction noise and residual lensing; the JAX full-sky version |
| `wigner`, `wigner_closed`, `wigner_jax` | Wigner 3j symbols: recursion, closed form, JAX |
| `_qe` | quadratic-estimator algebra, tested against plancklens; not used elsewhere |
| `sht` | differentiable HEALPix transforms on jht; ducc0 as an optional check |
| `compsep_sims`, `noise_sims` | simulated skies and noise |
| `cleaning`, `nilc`, `cmilc`, `gnilc`, `nilc_forecast` | the cleaner interface and its implementations; spectra after cleaning |
| `masking`, `pseudo_cl`, `pseudo_cl_jax` | Wiener filter and MASTER estimators |
| `spectrum_stages`, `pipeline` | cut-sky simulation ensembles; the one-call driver |
| `optimize`, `optimize_mapbased`, `design_opt`, `design_packing`, `allocation`, `sweep` | differentiable forecasts and optimization |
| `eig`, `active_subspace` | information gain; important design directions |
| `likelihood/`, `sbc` | posteriors, sampling, profiles; coverage |
| `hit_maps`, `crosslinks`, `crosslinks_southpole`, `_chi2alpha` | scan strategy |
| `parallel` | process pools |

## Solving the Fisher matrix

The covariance of one bin's cross-spectra is built from the channel covariance `M_b = S_b + N_b`, and its condition
number is the square of that of `M_b`: about 1e28 at ℓ = 2 for 21 channels, beyond double precision. augr
therefore never inverts it. It uses the identity

    J_bᵀ Σ_b⁻¹ J_b = (ν_b/2) Tr[ M_b⁻¹ ∂M_b M_b⁻¹ ∂M_b ]

through a Cholesky factor of `M_b` scaled to unit diagonal (`fisher._fisher_from_M_blocks`). The result is positive
by construction. `FisherForecast` and `augr.optimize` share this function; new code should use it too.

Overlapping bandpower windows and external covariances couple the bins. Those cases solve the full matrix, scaled to
unit diagonal (`fisher._fisher_from_full`).

Only the noise depends on the instrument, so the derivatives of the data vector are computed once per optimization
context. The residual lensing enters the covariance and not the derivatives.

## Delensing

`_delens_core` is the calculation; `iterate_delensing` adds packaging and `delens_residual_bb` is the differentiable
entry point. The filters need the B-mode residual at more multipoles than the caller asks for, so the iteration runs on
its own grid (`_filter_ls`) and the result does not depend on `ls`.

The full-sky sums run over L, one pair of Wigner 3j tables each. `(l₁ l₂ L; 0 0 0)` comes from a lookup table and
`(0, ∓2, ±2)` from two shifted symbols of that kind (Kiddier & Gratton 2026). The numpy version keeps the
Schulten-Gordon recursion for the second kind. The numpy and JAX versions of every estimator must change together;
a test compares them.

## JAX rules

- Large arrays go into compiled functions as arguments. An array captured from outside is compiled in as a constant,
  and a 40 GB one will not fit.
- Values computed from the noise are passed to the per-L map through `consts`, not captured.
- jht's Legendre tables must be opened inside the function that uses them (`sht.legendre_tables`).
- Loops over simulations compile the loop body once. A Python loop over simulations under `jit` compiles each.
- The dense Wiener factor is computed on the host and is solved in blocks, so it is never copied. It is not split over
  logical CPU devices, because concurrent threaded LAPACK calls are not safe with every OpenBLAS.
- On Apple silicon the environment uses Accelerate; conda-forge's OpenBLAS fails on large Cholesky factorizations
  there.
