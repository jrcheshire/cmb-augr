# The cut sky

On a masked sky some E-mode power leaks into B, and its random part adds to the error on r by an amount
that depends on the mask. Multiplying errors by `1/f_sky` misses it. augr estimates masked B-mode
spectra in two ways and obtains their covariance from simulations. Needs the `masking` and `compsep`
extras.

| | MASTER | masked Wiener filter |
|---|---|---|
| modules | `augr.pseudo_cl` (NaMaster), `augr.pseudo_cl_jax` (JAX) | `augr.masking` |
| mask | apodized | sharp |
| method | inverts the mode coupling of the mask | filters with prior E and B spectra, then corrects with simulations |
| derivative in the mask | yes (JAX version) | no |
| cost | low | one linear solve per map |

## A forecast on a mask

```python
from augr.cleaning import nilc_cleaner
from augr.masking import galactic_mask
from augr.pipeline import ForecastConfig, SpectrumSource, run_forecast

config = ForecastConfig(
    freqs_ghz=(95.0, 150.0, 220.0), beam_fwhm_arcmin=(40.0, 30.0, 20.0),
    w_inv=(5.0e-7, 5.0e-7, 1.0e-6),
    cleaner=nilc_cleaner(clean_e=True),                 # E modes are needed for the leakage
    nside=16, lmax=24, ell_max=24, delta_ell=8, ell_per_bin_below=2,
    fg_model=None,
    spectrum_source=SpectrumSource.CUTSKY_MC,
    mask=galactic_mask(16, 0.6), n_sims_mc=20,
)
print(run_forecast(config).sigma_r_baseline)
```

This runs the masked Wiener filter on `n_sims_mc` simulations, each with its own cleaning, and uses the
covariance of the resulting bandpowers. It is small enough to run in a minute; a real forecast needs
foregrounds, `nside` ≥ 64, and more simulations than bins (at least `n_bins + 3`; several times that for a
stable covariance). The default of 50 is too few for the default bins. `examples/cutsky_covariance.py` compares it
with the `1/f_sky` scaling.

The residual template in this forecast still comes from the full sky, Galactic plane included, and its derivative in r
assumes ordinary bins ([below](#masked-wiener-filter)). For a number to quote, assemble the forecast from the parts that
follow.

Masks: `galactic_mask(nside, f_sky)` and `gal_cut_mask(nside, b_cut_deg)` cut in latitude, `load_mask`
reads a FITS file.

## The simulation ensemble

`augr.spectrum_stages` has the same calculation in two forms:

- `mc_cutsky_bandpowers(...)` runs the Wiener filter and can use several processes.
- `make_cutsky_mc_context(...)` prepares skies and random numbers once;
  `mc_cutsky_cov_traced(w_inv, ctx, cleaner)` then returns the covariance as a differentiable function
  of the noise, the beams and, with MASTER, the mask. This is the form used for
  [optimization](optimization.md#through-simulated-maps). It uses MASTER unless `estimator="wiener"`.

Points that matter for a correct result:

- **Foreground residual**: `fg_residual=True` also returns the foreground power left in the cleaned map,
  the input to a bias on r. `fg_comp_eb_alm` splits it by sky component (Wiener filter only).
- **Lensing**: the simulations contain the full lensing power unless the context is built with
  `split_lensing=True` and a residual spectrum is passed as `cl_bb_res`. Give the forecast the same one.
- **Cleaner weights**: `cleaner_cov="mask"` fits them on the analysed sky. By default they are fitted on
  the full sky, and the Galactic plane dominates them.
- **Calibration errors**: `gain_rms` draws a random gain per band and simulation (MASTER only).
- **Caches**: `save_sky_cache` / `load_sky_cache` move the sky simulations to a machine without PySM.

## Masked Wiener filter

The filter suppresses modes by their prior signal-to-noise, so the raw spectrum is corrected with the same
simulations: `C_b = (C_b^rec − leakage_b) / F_b`, the leakage measured with E modes only and the transfer
function `F_b` with B modes only. The prior spectra are fixed at r = 0.

- **The solve must converge.** An unconverged filter depends on the data, and the correction is then wrong.
  The simulation drivers raise when a solve stops above `tol`; the functions in `augr.masking` report it
  only with `return_info=True`. A preconditioner is built by default.
- **The transfer function is exact only for a spectrum of the shape it was measured with**, here lensing.
  The sharp mask couples multipoles, so the response to r differs: with ordinary bins σ(r) can be wrong by
  a factor of 1.5, and by far more at small sky fractions. For a quotable number compute the exact window:

  ```python
  A = wiener_normal_matrix(inv_noise, nside=nside, lmax=lmax)                # dense, 8 n² bytes
  K = wiener_bb_response(A, cl_ee_prior, cl_bb_prior, lmax=lmax)
  W, _ = debiased_window(K, bin_matrix, ell_min, common_fwhm_arcmin=fwhm, transfer=F_b)
  ```

  and pass `W` to `SignalModel` as a [measured window](forecasting.md#measured-bandpower-windows), together
  with the simulated covariance.
- **Dense solver.** `wiener_solver="dense"` with `wiener_normal=A` factors the filter once and then solves
  each map about 100 times faster. Memory is `8 n²` bytes for `n ≈ 2 lmax²`: 44 GB at `lmax=192`. Build `A`
  for unit noise, `inv_noise_map(hit_map, 1.0, mask=mask)`. augr checks it against the mask in use.
  Set `OPENBLAS_NUM_THREADS` before the factorization on Linux. Keep `wiener_factor_on_device=False`: the
  GPU factorization has given wrong results at this size.

## MASTER

`MasterBB.build` (NaMaster) and `MasterBBJax.build` give the same windows and bandpowers:

```python
import healpy as hp
import numpy as np
from augr.masking import galactic_mask
from augr.pseudo_cl import apodize_mask, master_bin_edges
from augr.pseudo_cl_jax import MasterBBJax

nside, lmax = 32, 48
mask = apodize_mask(np.asarray(galactic_mask(nside, 0.6)), aposize_deg=10.0)
est = MasterBBJax.build(mask, bin_edges=master_bin_edges(2, lmax, delta_ell=10, low_bin_hi=11),
                        nside=nside, lmax=lmax)
qu = np.random.default_rng(0).normal(size=(2, hp.nside2npix(nside)))
print(est.bb(qu), est.f_sky_eff)
```

- Pass MASTER the cleaned B modes (`bb_from_b_alm`) when the cleaner has separated them. Cleaned Q and U bring the
  E-mode leakage back.
- `window` and `window_ells` can go straight into `SignalModel` as a measured window.
- `f_sky_eff` is the effective mode fraction of the apodized mask.
- `MasterBB` holds a NaMaster object that cannot be sent to another process; build one per worker.
- `MasterBB.build(purify_b=True)` suppresses E leakage by the pure-B method. It needs a smooth mask, and is
  pointless for a map that contains only B modes. The JAX version has no equivalent.

Mask families for optimization: `smooth_gal_cut_mask(nside, b_cut, width)`, and
`level_set_mask(admission_rank(masks), t)`, which interpolates between nested masks such as the Planck
Galactic ones. A threshold of `k − 1/2` gives the sky that at least `k` of the masks admit.
