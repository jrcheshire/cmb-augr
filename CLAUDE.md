# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What augr is

A JAX library that forecasts the error on the tensor-to-scalar ratio r from a physical instrument description,
differentiable end to end. Published on PyPI as `cmb-augr`; the import name is `augr`. It is public and
general-purpose: nothing in `augr/` may assume a particular study, cost tier or site, and no path outside the
repository belongs in code or docs.

## Documentation

`docs/`, one owner per topic, current state only (history goes in `CHANGELOG.md` and git):
`getting_started`, `conventions`, `instruments`, `foregrounds`, `forecasting`, `delensing`, `component_separation`,
`cut_sky`, `likelihoods`, `optimization`, `scan_strategy`, `performance` (costs, environment variables),
`validation` (every comparison and its tolerance), `architecture` (module table, numerical methods), `references`.
The module table is in `docs/architecture.md`. When renaming a page or section, `git grep` for citers.

## Invariants

- **Noise passed in from outside has the beam divided out** (`external_noise_bb`, `*_from_noise`). Use
  `instrument.deconvolve_noise_bb` to convert.
- **`w_inv` is a noise power** (μK² sr), not its inverse.
- **Depth and mode count are different sky fractions.** `depth_f_sky` separates them in `optimize` and `eig`.
- **Never invert the bandpower covariance of a bin.** Use `fisher._fisher_from_M_blocks`, which works with the channel
  covariance (`docs/architecture.md`). `FisherForecast` and `optimize` share it.
- **Use the public properties of `SignalModel`** (`bin_matrix`, `bin_edges`, `freq_pairs`, `frequencies`, ...), not its
  underscored attributes.
- **The numpy and JAX full-sky delensing change together**; `TestFullSkyJaxBackend` compares them.
- **The filters of the delensing iteration use their own multipole grid** (`_filter_ls`), so the residual does not
  depend on the requested `ls`.
- **Masked Wiener solves must converge.** Do not use a result whose residual is above `tol`, and keep `max_iter` well
  above the iterations of the forward solve: the backward pass needs more and reports nothing.
- **Modelling the masked Wiener spectrum needs its exact window** (`debiased_window`), not the top-hat bins.
- **Localized cleaning needs `localization_min_modes`**, or the large-scale CMB is removed by chance correlation.
- **Gradients through GNILC need `selection="smooth"`.**
- **Every random draw of a simulation has its own stream** (`compsep_sims._stream_seed`). Never seed one from `seed + 1`:
  consecutive simulations would share it.
- **A residual template must not be built from the simulations that define the bias** it is fitted to.
- **`MasterBB` holds a C handle**: not picklable, one per process.

## Code conventions

- Specifications are frozen dataclasses; modules with arrays that are differentiated are `equinox.Module`s.
- `jax_enable_x64` is set when `augr` is imported. Use `jnp` inside anything that is differentiated.
- Integer sizes and switches (`nside`, `lmax`, `fullsky`, `remat`) are compile-time constants.
- Pass large arrays to compiled functions as arguments; never capture them.
- Optional dependencies are imported inside the functions that need them.
- Process pools go through `augr.parallel`, design grids through `augr.sweep`.

## Tests and tools

```bash
pixi run test                              # fast tests (CI's gate)
pixi run test-slow
pixi run pytest tests/test_fisher.py -v
pixi run lint
```

- Mark a test `slow` if it builds PySM skies, runs a full-sky delensing iteration, or takes more than about 10 s.
  CI runs the slow tests weekly and on request
  (`gh workflow run test.yml --ref <branch> -f run_slow=true`).
- Do not loosen a tolerance to make a test pass. Find the cause. A new tolerance states the measured value.
- `docs/validation.md` records every external comparison; update it with the test.
- Dependencies are locked: commit `pixi.lock` with any change to the dependencies in `pyproject.toml`. CI pins the
  pixi version in `.github/workflows/test.yml`.
- Scripts and `ipython`; no notebooks.
- `examples/` shows how to use the library; `scripts/` holds validation, data preparation and benchmarks.

## Releases

Set the version in `pyproject.toml` and `CITATION.cff` (with the date), date the section in `CHANGELOG.md`, commit to
`main`, and push the tag `vX.Y.Z`. `release.yml` builds the package, installs the wheel in a clean environment, runs a
forecast, and publishes to PyPI.

## Writing style

Docstrings and docs say what the code does now: purpose, arguments with units and shapes, conventions, and the reason
for a choice that would otherwise look wrong. Development history, measurements from particular runs, and comparisons
with earlier versions belong in git and `CHANGELOG.md`.
